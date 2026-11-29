# -*- coding: utf-8 -*-
"""构建画像库：跑 12 域 × 11 解算器全交叉，写入 SPB（含失败模式与评注）。"""
from __future__ import annotations

import json, os, argparse
import numpy as np

from opagent.data import FusionDataset, oracle_table, quality_from
from opagent.core import (SolverProfileBank, build_fingerprint, detect_failure_modes,
                          psnr, sam_deg, ergas)
from opagent.solvers import (DOMAINS, PARAM_GRID, upsample_bicubic, run_solver)


def comment_for(dom, solver, agg, modes):
    """用规则模板生成语义评注（等价于 MLLM 摘要的可复现版本）。"""
    head = f"{dom.describe()} 下 {solver}"
    if agg["psnr"] >= 30:
        verdict = "空间重建充分"
    elif agg["psnr"] >= 22:
        verdict = "空间重建可接受"
    else:
        verdict = "空间重建不足"
    if agg["sam"] <= 3:
        spec = "光谱保真良好"
    elif agg["sam"] <= 8:
        spec = "光谱保真中等"
    else:
        spec = "光谱保真差"
    fm = ("，失败模式：" + "/".join(modes)) if modes else ""
    return f"{head}：{verdict}，{spec}{fm}。"


def build_bank(dataset: FusionDataset, out_path: str,
               n_sample: int = 6, seed: int = 7, verbose: bool = True):
    rng = np.random.default_rng(seed)
    bank = SolverProfileBank()
    full_table = {}

    for dom in DOMAINS:
        samples = [dataset.sample(dom, rng) for _ in range(n_sample)]
        # 每域先跑一遍，拿到每解算器最优超参
        dom_rows = []
        for name, grid in PARAM_GRID.items():
            best = None
            for params in grid:
                ms, fms = [], []
                for (Z, Y_h, Y_m, R) in samples:
                    try:
                        est = run_solver(name, Y_h, Y_m, R, dom.scale, params)
                    except Exception:
                        continue
                    ms.append({"psnr": psnr(est, Z), "sam": sam_deg(est, Z),
                               "ergas": ergas(est, Z, dom.scale)})
                    fms.extend(detect_failure_modes(est, Z, Y_h, Y_m))
                if not ms:
                    continue
                agg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
                agg["q"] = quality_from(agg)
                if best is None or agg["q"] > best["q"]:
                    best = dict(agg, params=params, modes=sorted(set(fms)))
            if best:
                dom_rows.append((name, best))
        if verbose:
            print(f"[{dom.name}] {dom.describe()} -> {len(dom_rows)} solvers")
        # 域内名次
        dom_rows.sort(key=lambda x: -x[1]["q"])
        full_table[dom.name] = {n: b for n, b in dom_rows}

        # 用该域第一条样本的指纹作该域的代表指纹入库
        Z, Y_h, Y_m, R = samples[0]
        h_up = upsample_bicubic(Y_h, dom.scale)
        fp = build_fingerprint(Y_h, Y_m, h_up)
        for rank, (name, b) in enumerate(dom_rows, start=1):
            bank.evolve(
                fp=fp, solver=name, params=b["params"],
                metrics={"psnr": b["psnr"], "sam": b["sam"], "ergas": b["ergas"]},
                rank_in_domain=rank, failure_modes=b["modes"],
                comment=comment_for(dom, name, b, b["modes"]))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"entries": bank.to_json()}, f, ensure_ascii=False, indent=1)
    if verbose:
        print(f"画像库已写入 {out_path}，共 {len(bank.entries)} 条")
    return bank, full_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi", default=None, help="HSI 文件路径；缺省用合成场景")
    ap.add_argument("--out", default="bank/solver_bank.json")
    ap.add_argument("--n-sample", type=int, default=4)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.hsi:
        ds = FusionDataset.from_file(args.hsi, patch=args.patch, seed=args.seed)
    else:
        ds = FusionDataset.synthetic(patch=args.patch, seed=args.seed)
    print(f"样本块数: {len(ds)}  波段: {ds.C}")
    build_bank(ds, args.out, n_sample=args.n_sample, seed=args.seed)


if __name__ == "__main__":
    main()
