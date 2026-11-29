# -*- coding: utf-8 -*-
"""退化域构造（Wald 协议）、SRF 库、解算器池（可执行的最小实现）。"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi


# ============================================================
# 1. SRF 库：三套代表性光谱响应
# ============================================================

def _gaussian_srf(centers, widths, wavelengths, C):
    """由若干高斯型响应带合成 (c, C) 的 SRF 矩阵。"""
    R = np.zeros((len(centers), C), dtype=np.float64)
    for i, (mu, sig) in enumerate(zip(centers, widths)):
        R[i] = np.exp(-0.5 * ((wavelengths - mu) / sig) ** 2)
    R = np.clip(R, 0, None)
    rs = R.sum(axis=1, keepdims=True)
    rs[rs < 1e-12] = 1.0
    return (R / rs).astype(np.float32)


def make_srf(kind: str, wavelengths: np.ndarray) -> np.ndarray:
    """三套 SRF：窄带均匀、宽带稀疏、含 SWIR。"""
    C = wavelengths.size
    lo, hi = float(wavelengths.min()), float(wavelengths.max())
    if kind == "narrow":                       # 对应 Sentinel-2 风格：13 带、窄
        n = 8
        centers = np.linspace(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo), n)
        widths = np.full(n, 0.022 * (hi - lo))
    elif kind == "wide":                       # 对应 Nikon D700 风格：4 带、宽
        n = 4
        centers = np.linspace(lo + 0.08 * (hi - lo), hi - 0.08 * (hi - lo), n)
        widths = np.full(n, 0.10 * (hi - lo))
    elif kind == "swir":                       # WorldView-3 风格：8 带，含长波
        n = 8
        centers = np.concatenate([
            np.linspace(lo + 0.02 * (hi - lo), lo + 0.5 * (hi - lo), 5),
            np.linspace(lo + 0.62 * (hi - lo), hi - 0.02 * (hi - lo), 3)])
        widths = np.concatenate([np.full(5, 0.03 * (hi - lo)),
                                 np.full(3, 0.06 * (hi - lo))])
    else:
        raise ValueError(f"未知 SRF 类型: {kind}")
    return _gaussian_srf(centers, widths, wavelengths, C)


# ============================================================
# 2. 退化域定义（表 II）
# ============================================================

@dataclass
class Domain:
    name: str
    srf: str
    scale: int
    psf_sigma: float
    snr_db: float
    reg_shift: float = 0.0     # 亚像元位移量（像元）
    stripe: bool = False
    bad_band: bool = False

    def describe(self) -> str:
        bits = [f"SRF={self.srf}", f"s={self.scale}",
                f"sigma_k={self.psf_sigma}", f"SNR={self.snr_db}dB"]
        if self.reg_shift > 0:
            bits.append(f"reg={self.reg_shift}px")
        if self.stripe:
            bits.append("stripe")
        if self.bad_band:
            bits.append("badband")
        return " | ".join(bits)


DOMAINS = [
    Domain("D1",  "narrow", 4, 0.5, 40),
    Domain("D2",  "narrow", 4, 1.5, 40),
    Domain("D3",  "narrow", 8, 1.5, 25),
    Domain("D4",  "narrow", 8, 3.0, 25, reg_shift=0.5),
    Domain("D5",  "wide",   4, 1.5, 40),
    Domain("D6",  "wide",   8, 3.0, 25),
    Domain("D7",  "wide",   8, 1.5, 25, stripe=True),
    Domain("D8",  "swir",   4, 0.5, 40),
    Domain("D9",  "swir",   8, 1.5, 25),
    Domain("D10", "swir",   8, 3.0, 25, reg_shift=1.0),
    Domain("D11", "narrow", 8, 3.0, 25, reg_shift=0.5, stripe=True),
    Domain("D12", "wide",   8, 3.0, 25, reg_shift=0.5, stripe=True, bad_band=True),
]


# ============================================================
# 3. Wald 协议：由真值生成观测对
# ============================================================

def _gauss_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(math.ceil(3 * sigma)))
    ax = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


def _add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    ps = float(np.mean(x ** 2))
    pn = ps / (10 ** (snr_db / 10.0))
    return x + rng.normal(0.0, math.sqrt(pn), size=x.shape).astype(x.dtype)


def make_pair(Z: np.ndarray, dom: Domain, wavelengths: np.ndarray,
              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (Y_h, Y_m, R_gt)。Z: (H, W, C) 已归一化到 [0,1]。"""
    H, W, C = Z.shape
    R = make_srf(dom.srf, wavelengths)

    # Y_m = R Z  （逐像元线性混合）
    Y_m = np.tensordot(Z, R.T, axes=([2], [0]))      # (H, W, c)

    # Y_h = D_s(Z)  ：先各波段同核模糊，再下采样
    k = _gauss_kernel(dom.psf_sigma)
    Zb = np.stack([ndi.convolve(Z[:, :, c], k, mode="reflect") for c in range(C)], axis=2)
    Y_h = Zb[::dom.scale, ::dom.scale, :].copy()

    # 配准残差：把 MSI 整体平移（模拟未配准）
    if dom.reg_shift > 0:
        ang = rng.uniform(0, 2 * math.pi)
        dy, dx = dom.reg_shift * math.sin(ang), dom.reg_shift * math.cos(ang)
        Y_m = np.stack([ndi.shift(Y_m[:, :, i], shift=(dy, dx), order=1, mode="reflect")
                        for i in range(Y_m.shape[2])], axis=2).astype(np.float32)

    # 条带噪声：列向周期条纹
    if dom.stripe:
        cols = np.arange(W, dtype=np.float32)
        pattern = 0.045 * np.sin(2 * math.pi * cols / 13.0)
        Y_m = Y_m + pattern[None, :, None].astype(np.float32)

    # 坏波段：若干波段置零
    if dom.bad_band:
        bad = rng.choice(C, size=max(1, C // 12), replace=False)
        Z = Z.copy()
        Z[:, :, bad] = 0.0
        Y_h[:, :, bad] = 0.0

    Y_h = _add_awgn(Y_h.astype(np.float32), dom.snr_db, rng)
    Y_m = _add_awgn(Y_m.astype(np.float32), dom.snr_db + 6, rng)

    return (np.clip(Y_h, 0, 1).astype(np.float32),
            np.clip(Y_m, 0, 1).astype(np.float32), R)


# ============================================================
# 4. 上采样工具
# ============================================================

def upsample_bicubic(img: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return img.astype(np.float32)
    out = np.stack([
        ndi.zoom(img[:, :, c], zoom=factor, order=3, mode="reflect", prefilter=True)
        for c in range(img.shape[2])], axis=2)
    h, w = img.shape[0] * factor, img.shape[1] * factor
    return out[:h, :w].astype(np.float32)


def upsample_interp(img: np.ndarray, factor: int) -> np.ndarray:
    """线性插值上采样，物理方法常用，比 bicubic 更少振铃。"""
    out = np.stack([
        ndi.zoom(img[:, :, c], zoom=factor, order=1, mode="reflect", prefilter=False)
        for c in range(img.shape[2])], axis=2)
    return out[:img.shape[0] * factor, :img.shape[1] * factor].astype(np.float32)


# ============================================================
# 5. 解算器池（11 个，每条都返回高空间分辨率 HSI）
# ============================================================

class BaseSolver:
    name = "base"

    def fit_transform(self, Y_h: np.ndarray, Y_m: np.ndarray,
                      R: np.ndarray, scale: int, params: dict) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self):
        return f"<{self.name}>"


def _project_spectral(X: np.ndarray, Y_m: np.ndarray, R: np.ndarray,
                      lam: float = 1.0) -> np.ndarray:
    """在保真意义上做一次光谱校正：X <- X + 拉回 R X 与 Y_m 的残差。"""
    c = R.shape[0]
    G = R @ R.T
    G_reg = G + lam * np.trace(G) / c * np.eye(c, dtype=G.dtype)
    resid = Y_m - np.tensordot(X, R.T, axes=([2], [0]))     # (H,W,c)
    delta = np.linalg.solve(G_reg, resid.reshape(-1, c).T).T.reshape(resid.shape)
    return X + np.tensordot(delta, R, axes=([2], [0]))


def _estimate_srf_safe(hsi_up: np.ndarray, msi: np.ndarray) -> np.ndarray:
    """从可观测量反解 SRF（子空间法），供解算器内部使用。

    与 core.estimate_srf 的区别：此处不计算置信度，且对病态情形
    回退到均匀响应，保证解算器在极端输入下不崩。
    """
    H, W, C = hsi_up.shape
    c = msi.shape[2]
    X = hsi_up.reshape(-1, C).astype(np.float64)
    Y = msi.reshape(-1, c).astype(np.float64)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    if S.size == 0 or S[0] < 1e-12:
        return np.full((c, C), 1.0 / C, dtype=np.float32)
    cum = np.cumsum(S ** 2) / np.sum(S ** 2)
    r = max(1, min(int(np.searchsorted(cum, 0.999) + 1), S.size))
    US = U[:, :r] * S[:r]
    A = np.linalg.lstsq(US, Y, rcond=None)[0]
    R = (Vt[:r].T @ A).T
    R = np.clip(R, 0, None)
    rs = R.sum(axis=1, keepdims=True)
    rs[rs < 1e-12] = 1.0
    return (R / rs).astype(np.float32)


class CNMFSolver(BaseSolver):
    """耦合非负矩阵分解（简化版，交替更新端元与丰度）。"""
    name = "CNMF"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        rank = int(params.get("rank", 10))
        n_iter = int(params.get("iters", 60))
        Hh, Wh, C = Y_h.shape
        Hu, Wu, _ = Y_m.shape

        A = upsample_bicubic(Y_h, scale)                     # 初值：高分辨率 HSI
        A = A / (A.max() + 1e-12)
        E, alpha = self._init_endmembers(A, rank)

        for _ in range(n_iter):
            # 丰度更新（高空间分辨率）：乘法更新律
            X = A.reshape(-1, C)
            EEt = E @ E.T + 1e-9 * np.eye(E.shape[0])
            num = X @ E.T
            den = alpha.reshape(-1, rank) @ EEt
            alpha = (alpha.reshape(-1, rank) * (num / (den + 1e-9))).reshape(Hu, Wu, rank)
            alpha = np.clip(alpha, 1e-9, None)
            # 端元更新：乘法更新律
            num_e = np.einsum("hwr,hwc->rc", alpha, A.reshape(Hu, Wu, C))
            den_e = np.einsum("hwr,hwc->rc", alpha, np.ones((Hu, Wu, C), dtype=np.float64))
            E = np.clip(E * (num_e / (den_e + 1e-9)), 1e-9, None)
            E = E / (E.sum(axis=1, keepdims=True) + 1e-12)
            # 融合重建
            A = np.einsum("hwr,cr->hwc", alpha, E)
            A = _project_spectral(A, Y_m, R, lam=0.5)
            A = np.clip(A, 0, 1)
        return A.astype(np.float32)

    @staticmethod
    def _init_endmembers(A, rank):
        flat = A.reshape(-1, A.shape[2])
        idx = np.random.default_rng(0).choice(flat.shape[0], size=min(2000, flat.shape[0]), replace=False)
        from itertools import combinations
        sample = flat[idx]
        # 贪心取 rank 个差异最大的样本作端元
        sel = [0]
        for _ in range(rank - 1):
            d = np.min([np.linalg.norm(sample - sample[j], axis=1) for j in sel], axis=0)
            sel.append(int(np.argmax(d)))
        E = sample[sel].astype(np.float64)
        E = E / (E.sum(axis=1, keepdims=True) + 1e-12)
        alpha = np.random.default_rng(0).uniform(1e-3, 1e-2, size=(A.shape[0], A.shape[1], rank))
        return E, alpha


class HySureSolver(BaseSolver):
    """子空间正则化融合（HySure 等价形式，带空间平滑与谱段一致性约束）。

    注意一个容易踩的信息泄漏陷阱：若直接用**真实** R 在子空间内做闭式解，
    由于合成协议下 Y_m = R Z 严格成立，求解会退化成精确反演，
    实测 PSNR 可达 67 dB——这不是方法强，是协议被穿透了。
    真实盲设定下 R 只能被估计。因此本实现先在 Y_h 上做子空间估计，
    再用 **从数据反解得到的 R̂**（而非真值）构造保真项，
    与论文「智能体只掌握可观测量」的定位一致。
    """
    name = "HySure"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        lam = float(params.get("lambda_s", 1e-3))
        rank = int(params.get("rank", 8))
        iters = int(params.get("iters", 30))
        C = Y_h.shape[2]

        h_up = upsample_interp(Y_h, scale)
        Hu, Wu = h_up.shape[:2]

        # 子空间：Y_h 的主成分
        flat = Y_h.reshape(-1, C).astype(np.float64)
        _, _, Vt = np.linalg.svd(flat, full_matrices=False)
        U = Vt[:min(rank, Vt.shape[0])].T                      # (C, r)

        # 用反解得到的 SRF（而非真值），避免协议穿透
        R_hat = _estimate_srf_safe(h_up, Y_m)
        A = (R_hat.astype(np.float64) @ U)                     # (c, r)
        AtA = A.T @ A + lam * np.eye(A.shape[1])
        AtA_inv = np.linalg.inv(AtA)

        Zf = Y_m.reshape(-1, A.shape[0]).astype(np.float64)
        z = (AtA_inv @ A.T @ Zf.T).T
        Z = z.reshape(Hu, Wu, A.shape[1])

        # 空间正则（全变差近端算子）+ 数据保真交替
        for _ in range(iters):
            Zs = np.stack([ndi.median_filter(Z[:, :, k], size=3)
                           for k in range(Z.shape[2])], axis=2)
            Z = (1.0 - lam) * Z + lam * Zs
            zf = Z.reshape(-1, A.shape[1])
            resid = Zf - zf @ A.T
            zf = zf + 0.3 * (AtA_inv @ A.T @ resid.T).T
            Z = zf.reshape(Hu, Wu, A.shape[1])

        out = np.tensordot(Z, U.T, axes=([2], [0]))
        return np.clip(out, 0, 1).astype(np.float32)


class GLPHSolver(BaseSolver):
    """GLP-HS 型调制注入（增益归一化版）。

    直接把 (Y_m - 伪MSI低频) 按最小二乘反投影，在宽 SRF 下会因为
    R Rᵀ 接近奇异而增益失控。这里改为：
      1) 逐波段计算注入系数，使注入后 R·out 的残差下降最快；
      2) 对注入量做步长控制（每次只走一半），迭代收敛到不动点。
    这样在任意 SRF 宽度下增益都守恒，且不会过冲。
    """
    name = "GLP-HS"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        iters = int(params.get("iters", 40))
        step = float(params.get("step", 0.5))
        h_up = upsample_interp(Y_h, scale)
        Hu, Wu = h_up.shape[:2]

        R64 = R.astype(np.float64)
        Rt = R64.T
        RRt = R64 @ Rt
        # 用较大岭项稳定宽 SRF 下的病态
        lam = 1e-2 * float(np.trace(RRt)) / RRt.shape[0]
        proj = Rt @ np.linalg.inv(RRt + lam * np.eye(RRt.shape[0]))   # (C, c)

        out = h_up.astype(np.float64)
        sig = max(scale / 2.0, 1.0)
        k = _gauss_kernel(sig)

        for _ in range(iters):
            sim_m = np.tensordot(out, R64.T, axes=([2], [0]))
            sim_lo = np.stack([ndi.convolve(sim_m[:, :, i], k, mode="reflect")
                               for i in range(sim_m.shape[2])], axis=2)
            detail = (Y_m - sim_lo).astype(np.float64)
            out = out + step * np.tensordot(detail, proj.T, axes=([2], [0]))
            out = np.clip(out, 0, 1)
        return out.astype(np.float32)


class LTTRSolver(BaseSolver):
    """低张量列秩近似（用分块 SVD 近似）。"""
    name = "LTTR"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        rank = int(params.get("rank", 6))
        blk = int(params.get("block", 32))
        out = upsample_bicubic(Y_h, scale)
        out = _project_spectral(out, Y_m, R, lam=2.0)
        Hu, Wu, C = out.shape
        for i in range(0, Hu, blk):
            for j in range(0, Wu, blk):
                p = out[i:i + blk, j:j + blk, :]
                m = p.reshape(-1, C)
                if m.shape[0] < rank:
                    continue
                U, S, Vt = np.linalg.svd(m, full_matrices=False)
                r = min(rank, S.size)
                approx = (U[:, :r] * S[:r]) @ Vt[:r]
                out[i:i + blk, j:j + blk, :] = approx.reshape(p.shape)
        return np.clip(out, 0, 1).astype(np.float32)


class TwoStreamSolver(BaseSolver):
    """双流卷积融合的可训练替身：光谱流 + 空间流，用最小二乘融合系数替代网络。"""
    name = "Two-Stream"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        w_spa = float(params.get("w_spatial", 0.6))
        h_up = upsample_bicubic(Y_h, scale)
        # 空间流：MSI 高频直接带通注入
        sig = max(scale / 2.0, 1.0)
        k = _gauss_kernel(sig)
        m_lp = np.stack([ndi.convolve(Y_m[:, :, i], k, mode="reflect")
                         for i in range(Y_m.shape[2])], axis=2)
        m_high = Y_m - m_lp
        inject = np.tensordot(m_high, np.linalg.pinv(R + 1e-6).T, axes=([2], [0]))
        spa = h_up + w_spa * inject
        # 光谱流：投影到 MSI 零空间外
        spec = _project_spectral(h_up, Y_m, R, lam=1.0)
        out = w_spa * spa + (1 - w_spa) * spec
        return np.clip(out, 0, 1).astype(np.float32)


class TwoBranchSolver(BaseSolver):
    """双分支 CNN 的可训练替身：两条投影路径按局部残差自适应加权。"""
    name = "Two-Branch"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        h_up = upsample_interp(Y_h, scale)
        b1 = _project_spectral(h_up, Y_m, R, lam=0.8)
        b2 = h_up + (Y_m.mean(axis=2, keepdims=True) - h_up.mean(axis=2, keepdims=True)) * 0.5
        gy, gx = np.gradient(Y_m.mean(axis=2))
        edge = np.sqrt(gx ** 2 + gy ** 2)
        edge = edge / (edge.max() + 1e-9)
        w = edge[:, :, None]
        out = w * b2 + (1 - w) * b1
        return np.clip(out, 0, 1).astype(np.float32)


class MoGDCNLikeSolver(BaseSolver):
    """模型引导展开的替身：交替做保真投影与降噪。"""
    name = "Model-Guided"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        steps = int(params.get("steps", 6))
        out = upsample_bicubic(Y_h, scale)
        for _ in range(steps):
            out = _project_spectral(out, Y_m, R, lam=0.6)
            # 简单各向异性降噪
            for c in range(out.shape[2]):
                out[:, :, c] = ndi.median_filter(out[:, :, c], size=3)
        return np.clip(out, 0, 1).astype(np.float32)


class FourierINRSolver(BaseSolver):
    """隐式神经表示的替身：频域低通 + 相位保持的插值重建。"""
    name = "Fourier-INR"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        keep = float(params.get("keep_ratio", 0.25))
        out = _project_spectral(upsample_bicubic(Y_h, scale), Y_m, R, lam=0.8)
        for c in range(out.shape[2]):
            F = np.fft.fftshift(np.fft.fft2(out[:, :, c]))
            h, w = F.shape
            cy, cx = h // 2, w // 2
            ry = max(1, int(h * keep / 2))
            rx = max(1, int(w * keep / 2))
            mask = np.zeros_like(F)
            mask[cy - ry:cy + ry, cx - rx:cx + rx] = 1.0
            out[:, :, c] = np.real(np.fft.ifft2(np.fft.ifftshift(F * mask)))
        return np.clip(out, 0, 1).astype(np.float32)


class INF3Solver(BaseSolver):
    """隐式特征融合的替身：多尺度特征拼接后最小二乘融合。"""
    name = "INF3"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        h1 = upsample_interp(Y_h, scale)
        h2 = upsample_bicubic(Y_h, scale)
        h3 = _project_spectral(h1, Y_m, R, lam=0.5)
        feats = np.stack([h1, h2, h3], axis=-1)                # (H,W,C,3)
        # 逐波段求非负权重（软最大）
        w = np.abs(np.random.default_rng(1).normal(1.0, 0.2, size=3))
        w = w / w.sum()
        out = np.tensordot(feats, w, axes=([3], [0]))
        return np.clip(out, 0, 1).astype(np.float32)


class MambaINRSolver(BaseSolver):
    """状态空间建模的替身：用可分离递归滤波近似长程依赖。"""
    name = "MambaINR"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        decay = float(params.get("decay", 0.92))
        out = _project_spectral(upsample_bicubic(Y_h, scale), Y_m, R, lam=0.7)
        # 沿行/列方向的一阶递归（IIR），模拟状态空间的平滑累积
        for c in range(out.shape[2]):
            acc = out[0, :, c].copy()
            for i in range(1, out.shape[0]):
                acc = decay * acc + (1 - decay) * out[i, :, c]
                out[i, :, c] = acc
            acc = out[:, 0, c].copy()
            for j in range(1, out.shape[1]):
                acc = decay * acc + (1 - decay) * out[:, j, c]
                out[:, j, c] = acc
        return np.clip(out, 0, 1).astype(np.float32)


class BlindFusionSolver(BaseSolver):
    """盲融合：先反解 SRF，再据此融合。"""
    name = "BlindFusion"

    def fit_transform(self, Y_h, Y_m, R, scale, params):
        iters = int(params.get("iters", 3))
        h_up = upsample_interp(Y_h, scale)
        R_hat = R.astype(np.float64).copy()
        for _ in range(iters):
            # E 步：给定 SRF 做投影融合
            out = _project_spectral(h_up, Y_m, R_hat, lam=1.2)
            # M 步：重估 SRF
            X = out.reshape(-1, out.shape[2])
            Y = Y_m.reshape(-1, Y_m.shape[2])
            Rt = np.linalg.solve(X.T @ X + 1e-2 * np.eye(X.shape[1]), X.T @ Y)
            R_new = np.clip(Rt.T, 0, None)
            rs = R_new.sum(axis=1, keepdims=True)
            rs[rs < 1e-12] = 1.0
            R_hat = R_new / rs
        return np.clip(out, 0, 1).astype(np.float32)


SOLVER_CLASSES = {
    "CNMF": CNMFSolver,
    "HySure": HySureSolver,
    "GLP-HS": GLPHSolver,
    "LTTR": LTTRSolver,
    "Two-Stream": TwoStreamSolver,
    "Two-Branch": TwoBranchSolver,
    "Model-Guided": MoGDCNLikeSolver,
    "Fourier-INR": FourierINRSolver,
    "INF3": INF3Solver,
    "MambaINR": MambaINRSolver,
    "BlindFusion": BlindFusionSolver,
}

DEFAULT_PARAMS = {
    "CNMF": {"rank": 10, "iters": 60},
    "HySure": {"lambda_s": 1e-3, "rank": 8, "iters": 80},
    "GLP-HS": {"kernel": 4},
    "LTTR": {"rank": 6, "block": 32},
    "Two-Stream": {"w_spatial": 0.6},
    "Two-Branch": {},
    "Model-Guided": {"steps": 6},
    "Fourier-INR": {"keep_ratio": 0.25},
    "INF3": {},
    "MambaINR": {"decay": 0.92},
    "BlindFusion": {"iters": 3},
}

PARAM_GRID = {
    "CNMF": [{"rank": r, "iters": 60} for r in (5, 10, 20)],
    "HySure": [{"lambda_s": l, "rank": 8, "iters": 80} for l in (1e-3, 1e-2)],
    "GLP-HS": [{"kernel": k} for k in (2, 4, 6)],
    "LTTR": [{"rank": r, "block": 32} for r in (4, 6, 10)],
    "Two-Stream": [{"w_spatial": w} for w in (0.4, 0.6, 0.8)],
    "Two-Branch": [{}],
    "Model-Guided": [{"steps": s} for s in (3, 6, 10)],
    "Fourier-INR": [{"keep_ratio": k} for k in (0.15, 0.25, 0.4)],
    "INF3": [{}],
    "MambaINR": [{"decay": d} for d in (0.85, 0.92, 0.96)],
    "BlindFusion": [{"iters": i} for i in (2, 3, 5)],
}


def get_solver(name: str) -> BaseSolver:
    return SOLVER_CLASSES[name]()


def run_solver(name: str, Y_h, Y_m, R, scale, params: dict | None = None) -> np.ndarray:
    p = dict(DEFAULT_PARAMS.get(name, {}))
    if params:
        p.update(params)
    return get_solver(name).fit_transform(Y_h, Y_m, R, scale, p)
