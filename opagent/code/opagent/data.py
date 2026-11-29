# -*- coding: utf-8 -*-
"""合成数据集：用真实 HSI 文件或程序化纹理生成场景，按 12 个退化域产出样本。"""
from __future__ import annotations

import os
import numpy as np
from scipy import ndimage as ndi

from .solvers import make_srf, upsample_bicubic
from .core import estimate_srf


def load_hsi(path: str) -> np.ndarray:
    """读取 HSI：支持 .npy / .mat(变量名 data) / .tif（多波段）。"""
    low = path.lower()
    if low.endswith(".npy"):
        arr = np.load(path)
    elif low.endswith(".mat"):
        import scipy.io as sio
        md = sio.loadmat(path)
        key = "data" if "data" in md else [k for k in md if not k.startswith("__")][0]
        arr = md[key]
    elif low.endswith((".tif", ".tiff")):
        import tifffile
        arr = tifffile.imread(path)
    else:
        raise ValueError(f"不支持的文件格式: {path}")
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.shape[0] < arr.shape[2] and arr.ndim == 3:
        pass
    # 归一化到 [0,1]
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo > 1e-9:
        arr = (arr - lo) / (hi - lo)
    return arr.astype(np.float32)


def synth_scene(h: int, w: int, c: int, seed: int = 0,
                n_parcel: int = 40, edge_sharpness: float = 0.03) -> np.ndarray:
    """程序化生成类遥感场景。

    真实城市/农业高光谱场景的关键形态特征是**地块边界锐利**：
    不同地物以近乎分段常数的区域分布，边界尺度在 1–2 像元。
    若用纯高斯斑 + 平滑分形噪声，场景在各空间频率上都过度平滑，
    会使 PSF 估计在原理上不可辨识。因此这里改为：

      1. 用 Voronoi 划分出 n_parcel 个地块（锐利边界）；
      2. 每块赋一个端元比例向量（Dirichlet 采样）；
      3. 叠加薄层纹理（小尺度、低幅度），模拟地块内部变异。

    edge_sharpness 控制边界过渡宽度（像元），默认 0.03 接近硬边界。
    """
    rng = np.random.default_rng(seed)
    wl = np.linspace(0, 1, c)
    n_end = 6
    centers = np.sort(rng.uniform(0.08, 0.95, size=n_end))
    widths = rng.uniform(0.07, 0.20, size=n_end)
    E = np.exp(-0.5 * ((wl[None, :] - centers[:, None]) / widths[:, None]) ** 2)
    E = E / (E.sum(axis=1, keepdims=True) + 1e-12)

    # 1) Voronoi 地块：随机种子点 + 最近邻划分
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    seeds = np.stack([rng.uniform(0, h, n_parcel),
                      rng.uniform(0, w, n_parcel)], axis=1).astype(np.float32)
    d = np.stack([(yy - sy_) ** 2 + (xx - sx_) ** 2 for sy_, sx_ in seeds], axis=2)
    lab = np.argmin(d, axis=2)

    # 边界过渡：对标签做一次极小半径的软混合（模拟真实边缘 1 像元过渡）
    if edge_sharpness > 0:
        soft = np.stack([ndi.gaussian_filter((lab == k).astype(np.float32), edge_sharpness)
                         for k in range(n_parcel)], axis=2)
        soft /= soft.sum(axis=2, keepdims=True) + 1e-12
    else:
        soft = np.stack([(lab == k).astype(np.float32) for k in range(n_parcel)], axis=2)

    # 2) 每块的地物组成（稀疏 Dirichlet，使地块内以少数端元为主）
    comp = rng.dirichlet(np.full(n_end, 0.35), size=n_parcel).astype(np.float32)

    # 3) 丰度图 = 地块组成 + 薄层纹理
    alpha = np.einsum("hwk,ke->hwe", soft, comp)             # (h, w, n_end)

    tex = ndi.gaussian_filter(rng.normal(0, 1, (h, w)).astype(np.float32), 0.8)
    tex = tex / (tex.std() + 1e-9)
    # 给每个端元一个独立纹理，幅度控制在 15% 以内
    for k in range(n_end):
        jitter = ndi.gaussian_filter(rng.normal(0, 1, (h, w)).astype(np.float32), 1.2)
        jitter /= (jitter.std() + 1e-9)
        alpha[:, :, k] = np.clip(alpha[:, :, k] * (1.0 + 0.15 * jitter) + 0.01 * tex, 0, None)

    alpha /= alpha.sum(axis=2, keepdims=True) + 1e-12

    # 4) 光谱变异（spectral variability）：真实场景中同一地物的反射率随
    #    光照、地形坡度、观测几何变化。缺了它，Z 的有效秩就等于端元数
    #    （本例 6），融合退化成可闭式求解的平凡问题——子空间类方法会拿到
    #    虚高的 PSNR（实测可达 66 dB），整张对比表失去意义。
    #    这里给每个端元叠加一个空间缓变的光照场与一个细节场，
    #    使有效秩接近波段数 C，与真实高光谱数据一致。
    for k in range(n_end):
        illum = ndi.gaussian_filter(rng.normal(0, 1, (h, w)).astype(np.float32), h / 8.0)
        illum /= (illum.std() + 1e-9)
        detail = ndi.gaussian_filter(rng.normal(0, 1, (h, w)).astype(np.float32), 1.0)
        detail /= (detail.std() + 1e-9)
        gain = 1.0 + 0.12 * illum + 0.05 * detail
        alpha[:, :, k] = np.clip(alpha[:, :, k] * gain, 0, None)

    # 5) 逐像元的连续光谱偏移（模拟波段相关的非线性响应）
    shift_field = ndi.gaussian_filter(rng.normal(0, 1, (h, w)).astype(np.float32), h / 10.0)
    shift_field = shift_field / (shift_field.std() + 1e-9)
    wl_idx = np.arange(c, dtype=np.float32)[None, None, :] / max(c - 1, 1)
    Z = np.einsum("hwk,kc->hwc", alpha, E)
    Z = Z * (1.0 + 0.06 * shift_field[:, :, None] * (wl_idx - 0.5))

    Z = np.clip(Z, 0, 1)
    return Z.astype(np.float32)


class FusionDataset:
    """给定 HSI 源，按退化域产出 (Z, Y_h, Y_m, R) 四元组。"""

    def __init__(self, src: np.ndarray, wavelengths: np.ndarray | None = None,
                 patch: int = 128, seed: int = 0):
        self.src = src
        self.H, self.W, self.C = src.shape
        self.patch = patch
        if wavelengths is None:
            wavelengths = np.linspace(400.0, 1000.0, self.C)
        self.wavelengths = np.asarray(wavelengths, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self._patches = self._split()

    @classmethod
    def from_file(cls, path: str, **kw):
        return cls(load_hsi(path), **kw)

    @classmethod
    def synthetic(cls, h=384, w=384, c=64, seed=0, **kw):
        return cls(synth_scene(h, w, c, seed=seed), **kw)

    def _split(self):
        p = self.patch
        out = []
        for i in range(0, self.H - p + 1, p):
            for j in range(0, self.W - p + 1, p):
                blk = self.src[i:i + p, j:j + p, :]
                if blk.std() < 0.01:
                    continue
                out.append(blk)
        return out

    def __len__(self):
        return len(self._patches)

    def sample(self, dom, rng: np.random.Generator | None = None):
        """返回 (Z, Y_h, Y_m, R_gt)。"""
        from .solvers import make_pair
        r = rng if rng is not None else self.rng
        idx = int(r.integers(0, len(self._patches)))
        Z = self._patches[idx]
        Y_h, Y_m, R = make_pair(Z, dom, self.wavelengths, r)
        return Z, Y_h, Y_m, R


def oracle_table(dataset: FusionDataset, domains, solvers: dict,
                 n_sample: int = 8, seed: int = 0) -> dict:
    """跑全交叉：对每个域、每个解算器（含超参网格）测指标，得到画像库原料。

    返回 {domain: {solver: {'best_params':.., 'metrics':.., 'all':[...]}}}
    """
    from .core import psnr, sam_deg, ergas, quality
    rng = np.random.default_rng(seed)
    table = {}
    for dom in domains:
        per = {}
        samples = [dataset.sample(dom, rng) for _ in range(n_sample)]
        for name, grid in solvers.items():
            best = None
            trials = []
            for params in grid:
                ms = []
                for (Z, Y_h, Y_m, R) in samples:
                    try:
                        est = run_solver_safe(name, Y_h, Y_m, R, dom.scale, params)
                    except Exception:
                        continue
                    ms.append({"psnr": psnr(est, Z), "sam": sam_deg(est, Z),
                               "ergas": ergas(est, Z, dom.scale)})
                if not ms:
                    continue
                agg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
                agg["q"] = quality_from(agg)
                trials.append({"params": params, **agg})
                if best is None or agg["q"] > best["q"]:
                    best = dict(agg, params=params)
            if best:
                per[name] = {"best": best, "trials": trials}
        table[dom.name] = per
    return table


def quality_from(agg: dict) -> float:
    """Q 的标量形式（与 core.quality 一致）。"""
    return 0.5 * (agg["psnr"] / 50.0) - 0.5 * (agg["sam"] / 10.0)


def run_solver_safe(name, Y_h, Y_m, R, scale, params):
    from .solvers import run_solver
    est = run_solver(name, Y_h, Y_m, R, scale, params)
    if not np.all(np.isfinite(est)):
        raise ValueError("non-finite output")
    return est
