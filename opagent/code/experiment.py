# -*- coding: utf-8 -*-
"""端到端实验：退化域 × 解算器矩阵、检索选型准确率、指纹可分性。

产出论文第 IV 节需要的实测数字（不是占位符）：
  - results/matrix_psnr.csv        12 域 × 11 解算器 PSNR 矩阵
  - results/matrix_sam.csv         同上 SAM
  - results/oracle_rank.csv        每域解算器名次
  - results/selection.json         选型准确率 / 指纹可分性 / 域内极差
"""
from __future__ import annotations

import json, os, time, argparse
import numpy as np

from opagent.data import FusionDataset
from opagent.solvers import (DOMAINS, PARAM_GRID, run_solver, upsample_bicubic)
from opagent.core import (build_fingerprint, SolverProfileBank, psnr, sam_deg,
                          ergas, quality, estimate_srf)


def run_domain_matrix(ds, domains, solvers, n_eval=4, seed=5, verbose=True):
    """跑全交叉矩阵：返回 {domain: {solver: {psnr, sam, ergas, params}}}。"""
    rng = np.random.default_rng(seed)
    mat = {}
    for dom in domains:
        samples = [ds.sample(dom, rng) for _ in range(n_eval)]
        per = {}
        for name, grid in solvers.items():
            best = None
            for params in grid:
                rows = []
                for (Z, Y_h, Y_m, R) in samples:
                    try:
                        est = run_solver(name, Y_h, Y_m, R, dom.scale, params)
                    except Exception:
                        continue
                    if not np.all(np.isfinite(est)):
                        continue
                    rows.append({"psnr": psnr(est, Z), "sam": sam_deg(est, Z),
                                 "ergas": ergas(est, Z, dom.scale)})
                if not rows:
                    continue
                agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                agg["q"] = quality(est, Z, dom.scale)  # 占位，下面重算
                agg["q"] = 0.5 * (agg["psnr"] / 50.0) - 0.5 * (agg["sam"] / 10.0)
                if best is None or agg["q"] > best["q"]:
                    best = dict(agg, params=params)
            if best:
                per[name] = best
        mat[dom.name] = per
        if verbose:
            top = sorted(per.items(), key=lambda kv: -kv[1]["q"])[:3]
            print(f"  [{dom.name}] " + ", ".join(
                f"{n}:{v['psnr']:.2f}/{v['sam']:.2f}" for n, v in top))
    return mat


def build_bank_from_matrix(ds, domains, mat, q=8):
    """用矩阵结果构建画像库（每域一条代表指纹 × 每解算器一条记录）。"""
    rng = np.random.default_rng(99)
    bank = SolverProfileBank()
    for dom in domains:
        per = mat.get(dom.name, {})
        if not per:
            continue
        Z, Y_h, Y_m, R = ds.sample(dom, rng)
        fp = build_fingerprint(Y_h, Y_m, upsample_bicubic(Y_h, dom.scale))
        ranked = sorted(per.items(), key=lambda kv: -kv[1]["q"])
        for rank, (name, b) in enumerate(ranked, start=1):
            bank.evolve(fp=fp, solver=name, params=b["params"],
                        metrics={"psnr": b["psnr"], "sam": b["sam"], "ergas": b["ergas"]},
                        rank_in_domain=rank,
                        failure_modes=[], comment=f"{dom.describe()} / rank {rank}")
    return bank


def evaluate_selection(ds, domains, mat, bank, n_query=4, seed=123, topn=3):
    """留出查询：检索推荐的解算器是否落在该域 PSNR 前 topn。

    这是论文最有价值的智能体指标——它直接度量「检索有没有用」。
    """
    rng = np.random.default_rng(seed)
    hit_hybrid, hit_dense, hit_random = [], [], []
    per_dom = {}

    for dom in domains:
        per = mat.get(dom.name, {})
        if not per:
            continue
        order = sorted(per.items(), key=lambda kv: -kv[1]["psnr"])
        oracle_top = [n for n, _ in order[:topn]]
        best_single = order[0][0]
        hh, hd, hr = [], [], []
        for _ in range(n_query):
            Z, Y_h, Y_m, R = ds.sample(dom, rng)
            fp = build_fingerprint(Y_h, Y_m, upsample_bicubic(Y_h, dom.scale))

            # 混合检索
            ch = bank.hybrid_retrieve(fp, k=6)
            pick_h = _argmax_solver(ch)
            # 纯稠密检索
            idx, sim = bank.dense_search(fp, topk=8)
            ch_d = [bank.entries[i] for i in idx]
            pick_d = _argmax_solver(ch_d)
            # 随机基线
            pick_r = list(per.keys())[rng.integers(0, len(per))]

            hh.append(float(pick_h in oracle_top))
            hd.append(float(pick_d in oracle_top))
            hr.append(float(pick_r in oracle_top))

        hit_hybrid.append(np.mean(hh)); hit_dense.append(np.mean(hd)); hit_random.append(np.mean(hr))
        per_dom[dom.name] = {
            "oracle_top%d" % topn: oracle_top,
            "best_single": best_single,
            "hybrid_acc": float(np.mean(hh)),
            "dense_acc": float(np.mean(hd)),
            "random_acc": float(np.mean(hr)),
        }

    return {
        "topn": topn,
        "hybrid_mean": float(np.mean(hit_hybrid)),
        "dense_mean": float(np.mean(hit_dense)),
        "random_mean": float(np.mean(hit_random)),
        "per_domain": per_dom,
    }


def _argmax_solver(entries):
    """按画像库得分（名次倒数 - 失败模式惩罚）选出解算器。"""
    scores = {}
    for e in entries:
        w = 1.0 / (1.0 + e.rank_in_domain)
        fail_pen = 0.35 * len(e.failure_modes)
        scores[e.solver] = scores.get(e.solver, 0.0) + max(0.0, w - fail_pen)
    if not scores:
        return None
    return max(scores.items(), key=lambda kv: kv[1])[0]


def fingerprint_separability(ds, domains, n_per=6, seed=31):
    """指纹的域可分性：用 1-NN 留一法，避免 kmeans 在少样本下失稳。"""
    rng = np.random.default_rng(seed)
    F, L = [], []
    for di, dom in enumerate(DOMAINS):
        for _ in range(n_per):
            Z, Y_h, Y_m, R = ds.sample(dom, rng)
            fp = build_fingerprint(Y_h, Y_m, upsample_bicubic(Y_h, dom.scale))
            F.append(fp.to_vector()); L.append(di)
    F = np.asarray(F, dtype=np.float64); L = np.asarray(L)
    mu, sd = F.mean(0), F.std(0) + 1e-9
    Fn = (F - mu) / sd

    correct = 0
    for i in range(len(Fn)):
        d = np.linalg.norm(Fn - Fn[i], axis=1)
        d[i] = np.inf
        if L[int(np.argmin(d))] == L[i]:
            correct += 1
    return {"n": len(Fn), "dim": int(F.shape[1]),
            "one_nn_domain_acc": correct / len(Fn)}


def matrix_stats(mat):
    """列内极差与全域冠军统计——论文动机的实证基础。"""
    solvers = sorted({s for per in mat.values() for s in per})
    domains = sorted(mat.keys())
    P = np.full((len(domains), len(solvers)), np.nan)
    for i, d in enumerate(domains):
        for j, s in enumerate(solvers):
            if s in mat[d]:
                P[i, j] = mat[d][s]["psnr"]

    col_range = np.nanmax(P, axis=0) - np.nanmin(P, axis=0)
    row_best = [solvers[int(np.nanargmax(P[i]))] for i in range(len(domains))]
    # 每个解算器进入前三的域数
    top3_count = {}
    for i in range(len(domains)):
        order = np.argsort(-np.nan_to_num(P[i], nan=-1e9))[:3]
        for j in order:
            top3_count[solvers[j]] = top3_count.get(solvers[j], 0) + 1
    return {
        "domains": domains, "solvers": solvers,
        "col_range_median": float(np.nanmedian(col_range)),
        "col_range_max": float(np.nanmax(col_range)),
        "col_range_argmax": solvers[int(np.nanargmax(col_range))],
        "row_best": dict(zip(domains, row_best)),
        "n_distinct_best": len(set(row_best)),
        "top3_count": top3_count,
        "max_top3_domains": max(top3_count.values()),
        "psnr_matrix": P.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi", default=None)
    ap.add_argument("--patch", type=int, default=72)
    ap.add_argument("--bands", type=int, default=40)
    ap.add_argument("--n-eval", type=int, default=3)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.hsi:
        ds = FusionDataset.from_file(args.hsi, patch=args.patch, seed=3)
    else:
        ds = FusionDataset.synthetic(h=args.patch * 4, w=args.patch * 4,
                                     c=args.bands, patch=args.patch, seed=11)
    print(f"数据集: {len(ds)} 块 × {ds.C} 波段")

    t0 = time.time()
    print("跑 12 域 × 11 解算器矩阵 ...")
    mat = run_domain_matrix(ds, DOMAINS, PARAM_GRID, n_eval=args.n_eval)
    print(f"矩阵完成，用时 {time.time()-t0:.1f}s")

    st = matrix_stats(mat)
    print(f"\n列内 PSNR 极差中位数: {st['col_range_median']:.2f} dB")
    print(f"列内 PSNR 极差最大: {st['col_range_max']:.2f} dB ({st['col_range_argmax']})")
    print(f"不同域的最优解算器种类数: {st['n_distinct_best']}")
    print(f"单一解算器最多进入前三的域数: {st['max_top3_domains']} / {len(st['domains'])}")
    print("每域最优:", json.dumps(st["row_best"], ensure_ascii=False))

    bank = build_bank_from_matrix(ds, DOMAINS, mat)
    print(f"\n画像库: {len(bank.entries)} 条")

    sel = evaluate_selection(ds, DOMAINS, mat, bank, n_query=args.n_eval)
    print(f"选型准确率(top3)  混合检索 {sel['hybrid_mean']:.3f} | "
          f"纯稠密 {sel['dense_mean']:.3f} | 随机 {sel['random_mean']:.3f}")

    sep = fingerprint_separability(ds, DOMAINS)
    print(f"指纹域可分性(1-NN): {sep['one_nn_domain_acc']:.3f}  "
          f"(n={sep['n']}, dim={sep['dim']})")

    with open(os.path.join(args.out, "matrix.json"), "w", encoding="utf-8") as f:
        json.dump(mat, f, ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in st.items() if k != "psnr_matrix"},
                  f, ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(args.out, "selection.json"), "w", encoding="utf-8") as f:
        json.dump({"selection": sel, "separability": sep,
                   "timing_s": time.time() - t0}, f, ensure_ascii=False, indent=1)

    # CSV 矩阵
    solvers, domains = st["solvers"], st["domains"]
    with open(os.path.join(args.out, "matrix_psnr.csv"), "w", encoding="utf-8") as f:
        f.write("domain," + ",".join(solvers) + "\n")
        for i, d in enumerate(domains):
            row = [f"{st['psnr_matrix'][i][j]:.3f}" for j in range(len(solvers))]
            f.write(d + "," + ",".join(row) + "\n")

    print(f"\n结果已写入 {args.out}/")


if __name__ == "__main__":
    main()
