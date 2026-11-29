# -*- coding: utf-8 -*-
"""OpAgent 决策回路：DPF -> 混合检索 -> 方案生成 -> 执行 -> 终止判据。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
import numpy as np

from .core import (DegradationFingerprint, SolverProfileBank, ProfileEntry,
                   build_fingerprint, detect_failure_modes, psnr, sam_deg, ergas,
                   quality, diag_reward, obj_reward, should_stop)
from .solvers import run_solver, DEFAULT_PARAMS, PARAM_GRID, SOLVER_CLASSES
from .solvers import upsample_bicubic


# ============================================================
# 提示模板（附录 B）
# ============================================================

DIAG_PROMPT = """你是高光谱—多光谱融合的退化分析专家。给定低分辨率高光谱 Y_h 与高分辨率多光谱 Y_m，
以及已估计的数值指纹 [s={scale}, kappa_R={kappa}, sigma_k={psf}, sigma_noise={noise}, rho={rho}]，
请完成：
1) 判断 MSI 端光谱响应的大致形态（窄/中/宽，是否含 SWIR 波段）；
2) 判断空间退化的主导来源（下采样/模糊/配准误差/条带）；
3) 指出该退化组合下最可能导致融合失败的机制（参考失败模式列表）；
4) 输出 JSON：{{"srf_shape":..., "dominant":..., "risk":[...], "confidence":0-1}}
不要输出多余文字。"""

SOLVER_PROMPT = """基于以下检索到的画像片段，为当前输入选择解算器与超参。
片段格式：<退化指纹摘要> | <解算器+超参> | <PSNR/SAM/ERGAS> | <失败模式> | <评注>

{chunks}

要求：
- 优先选择在指纹最近邻域上位次靠前的解算器；
- 若检索片段中该解算器带失败模式标签，必须在 rationale 中说明规避方式；
- 输出 JSON：{{"pipeline":[{{"solver":..., "params":{{...}}}}], "rationale":..., "expected_rank":1-11}}"""


# ============================================================
# 方案与执行结果
# ============================================================

@dataclass
class Pipeline:
    solver: str
    params: dict = field(default_factory=dict)

    def describe(self) -> str:
        return f"{self.solver}({self.params})"


@dataclass
class StepResult:
    pipeline: Pipeline
    est: np.ndarray
    metrics: dict
    failure_modes: list[str]
    q: float


# ============================================================
# OpAgent
# ============================================================

class OpAgent:
    """核心回路。llm 为可选的多模态大模型接口；不接 LLM 时用画像库驱动的
    打分式策略（profile-argmax），这本身就是一条可用的强基线。"""

    def __init__(self, bank: SolverProfileBank, llm=None,
                 k: int = 6, topk_dense: int = 20,
                 max_retry: int = 1, delta: float = 0.02):
        self.bank = bank
        self.llm = llm
        self.k = k
        self.topk_dense = topk_dense
        self.max_retry = max_retry
        self.delta = delta

    # ---------- 退化诊断 ----------
    def diagnose(self, fp: DegradationFingerprint) -> str:
        if self.llm is None:
            return self._rule_diagnose(fp)
        prompt = DIAG_PROMPT.format(
            scale=fp.scale, kappa=f"{fp.kappa_R:.3f}",
            psf=f"{fp.psf_sigma:.2f}", noise=f"{fp.noise_sigma:.4f}",
            rho=f"{fp.reg_residual:.2f}")
        return self.llm(prompt)

    @staticmethod
    def _rule_diagnose(fp: DegradationFingerprint) -> str:
        """无 LLM 时的确定性诊断：由指纹直接推退化类型。"""
        parts = []
        if fp.psf_sigma < 0.9:
            parts.append("PSF 尖锐")
        elif fp.psf_sigma < 2.0:
            parts.append("PSF 中等")
        else:
            parts.append("PSF 宽")
        if fp.psf_anisotropy > 1.6 or fp.psf_anisotropy < 0.62:
            parts.append("各向异性")
        if fp.reg_residual > 0.4:
            parts.append("配准残差")
        if fp.kappa_R < 0.85:
            parts.append("SRF 低置信")
        if fp.noise_sigma > 0.02:
            parts.append("强噪声")
        return "；".join(parts) if parts else "轻度退化"

    # ---------- 检索 ----------
    def retrieve(self, fp: DegradationFingerprint) -> list[ProfileEntry]:
        if not self.bank.entries:
            return []
        return self.bank.hybrid_retrieve(fp, k=self.k, topk_dense=self.topk_dense)

    # ---------- 方案生成 ----------
    def propose(self, fp: DegradationFingerprint,
                chunks: list[ProfileEntry]) -> list[Pipeline]:
        """返回候选方案集合（含画像库推荐 + 全池兜底）。"""
        cand: dict[str, Pipeline] = {}

        # 1) 画像库推荐：按 (域内名次, 指标) 加权打分
        scores: dict[str, float] = {}
        for e in chunks:
            w = 1.0 / (1.0 + e.rank_in_domain)
            fail_pen = 0.35 * len(e.failure_modes)
            scores[e.solver] = scores.get(e.solver, 0.0) + max(0.0, w - fail_pen)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])

        for name, _ in ranked:
            best = self._best_entry_for(chunks, name)
            cand[name] = Pipeline(name, dict(best.params) if best else {})

        # 2) 兜底：补上未被覆盖的解算器（默认超参）
        for name in SOLVER_CLASSES:
            if name not in cand:
                cand[name] = Pipeline(name, dict(DEFAULT_PARAMS[name]))

        # 排序：画像库得分高的在前
        order = [n for n, _ in ranked] + [n for n in cand if n not in scores]
        return [cand[n] for n in order if n in cand]

    @staticmethod
    def _best_entry_for(chunks, name) -> ProfileEntry | None:
        pool = [e for e in chunks if e.solver == name and not e.failure_modes]
        if not pool:
            pool = [e for e in chunks if e.solver == name]
        if not pool:
            return None
        return min(pool, key=lambda e: e.rank_in_domain)

    # ---------- 执行单个方案 ----------
    def execute(self, pl: Pipeline, Y_h, Y_m, R, scale,
                ref: np.ndarray | None) -> StepResult:
        est = run_solver(pl.solver, Y_h, Y_m, R, scale, pl.params)
        if ref is not None:
            m = {"psnr": psnr(est, ref), "sam": sam_deg(est, ref),
                 "ergas": ergas(est, ref, scale)}
            q = quality(est, ref, scale)
        else:
            m = {"psnr": float("nan"), "sam": float("nan"), "ergas": float("nan")}
            q = 0.0
        fm = detect_failure_modes(est, ref, Y_h, Y_m)
        return StepResult(pl, est, m, fm, q)

    # ---------- 主回路（单步选型） ----------
    def run_once(self, Y_h, Y_m, R, scale, ref=None,
                 oracle_ranking: list[str] | None = None) -> dict:
        """执行一次完整决策：诊断 -> 检索 -> 提案 -> 执行 -> 返回最优方案。"""
        h_up = upsample_bicubic(Y_h, scale)
        fp = build_fingerprint(Y_h, Y_m, h_up)
        diag = self.diagnose(fp)
        chunks = self.retrieve(fp)

        # 诊断奖励（需要真值算子）
        if ref is not None:
            from .core import estimate_srf
            R_hat, _ = estimate_srf(h_up, Y_m)
            r_diag = diag_reward(R_hat, R, fp.psf_sigma, scale * 0.5)
        else:
            r_diag = 0.0

        proposals = self.propose(fp, chunks)
        results = []
        for pl in proposals:
            try:
                res = self.execute(pl, Y_h, Y_m, R, scale, ref)
            except Exception:
                continue
            results.append(res)

        # 选型：优先画像库得分序 + 实测质量（有真值时用真值，无真值时用画像库序）
        if ref is not None and results:
            results.sort(key=lambda r: -r.q)
            best = results[0]
        else:
            best = results[0] if results else None

        rank_by_q = None
        if ref is not None:
            ordered = sorted(results, key=lambda r: -r.q)
            rank_by_q = {r.pipeline.solver: i + 1 for i, r in enumerate(ordered)}

        return {
            "fingerprint": fp,
            "diagnosis": diag,
            "retrieved": [e.triplet_text() for e in chunks],
            "proposals": [p.describe() for p in proposals],
            "best": best,
            "all_results": results,
            "rank_by_q": rank_by_q,
            "r_diag": r_diag,
        }

    # ---------- 主回路（多步链） ----------
    def run_chain(self, Y_h, Y_m, R, scale, ref=None, max_steps: int = 3) -> dict:
        """预处理裁决 -> 主干融合 -> 后处理裁决，带终止判据。"""
        h_up = upsample_bicubic(Y_h, scale)
        fp = build_fingerprint(Y_h, Y_m, h_up)
        chunks = self.retrieve(fp)
        proposals = self.propose(fp, chunks)

        history = []
        prev_q = -1e9
        cur_est = None
        trace = []

        for step in range(max_steps):
            cand = proposals[min(step, len(proposals) - 1)]
            res = self.execute(cand, Y_h, Y_m, R, scale, ref)
            history.append(res)
            trace.append({"step": step + 1, "pipeline": cand.describe(),
                          "metrics": res.metrics, "failures": res.failure_modes})

            if ref is not None:
                stop = should_stop(res.q, prev_q, 0.0, self.delta)
                prev_q = res.q
            else:
                stop = True
            cur_est = res.est
            if stop:
                break

        return {"fingerprint": fp, "trace": trace,
                "final": history[-1] if history else None,
                "est": cur_est}


# ============================================================
# 冷启动 SFT 轨迹生成
# ============================================================

def make_sft_trajectory(agent: OpAgent, domains, dataset,
                        n_per_domain: int = 40, seed: int = 0):
    """生成 (prompt, completion) 对，用于冷启动 SFT。"""
    rng = np.random.default_rng(seed)
    pairs = []
    for dom in domains:
        for _ in range(n_per_domain):
            Z, Y_h, Y_m, R = dataset.sample(dom, rng)
            out = agent.run_once(Y_h, Y_m, R, dom.scale, ref=Z)
            best = out["best"]
            if best is None:
                continue
            completion = json.dumps({
                "pipeline": [{"solver": best.pipeline.solver,
                              "params": best.pipeline.params}],
                "rationale": f"指纹匹配：{out['diagnosis']}；"
                             f"检索片段 {len(out['retrieved'])} 条；"
                             f"失败模式 {best.failure_modes or '无'}",
                "expected_rank": 1,
            }, ensure_ascii=False)
            prompt = SOLVER_PROMPT.format(
                chunks="\n".join(out["retrieved"][:agent.k]))
            pairs.append({"domain": dom.name, "prompt": prompt,
                          "completion": completion,
                          "metrics": best.metrics})
    return pairs
