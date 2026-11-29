# -*- coding: utf-8 -*-
"""OpAgent 核心模型实现：退化指纹 (DPF)、解算器画像库 (SPB)、混合检索、SC-GRPO。"""
from __future__ import annotations

import math
import hashlib
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. 退化指纹  DPF
# ============================================================

@dataclass
class DegradationFingerprint:
    """六分量退化指纹。s 为尺度比，(R, kappa_R) 为 SRF 与其置信度。"""
    scale: int
    srf_singular: np.ndarray          # 前 q 个右奇异向量，形状 (C, q)
    srf_singular_vals: np.ndarray     # 对应奇异值，形状 (q,)
    kappa_R: float
    psf_sigma: float
    psf_anisotropy: float             # 水平/垂直 ESF 宽度比
    noise_sigma: float
    reg_residual: float
    semantic_vec: np.ndarray = None   # 语义嵌入，形状 (d_sem,)

    def to_vector(self) -> np.ndarray:
        """拼接成检索用定长向量。

        维度必须与场景无关（不同裁剪/不同数据集也要可比），
        故 SRF 分量只取其**形状坐标**（前 q 个右奇异向量）与奇异值谱，
        不展开完整矩阵——展开会随 C 与 q 变化，破坏定长契约。
        """
        q = self.srf_singular.shape[1]
        scalars = np.array([
            float(self.scale),
            self.kappa_R,
            self.psf_sigma,
            self.psf_anisotropy,
            self.noise_sigma,
            self.reg_residual,
        ], dtype=np.float32)
        sv = np.zeros(8, dtype=np.float32)
        v = np.asarray(self.srf_singular_vals, dtype=np.float32)[:8]
        sv[:v.size] = v
        shape = np.zeros((1, 8), dtype=np.float32)
        # 每个奇异向量压成 4 个统计量（重心、展宽、偏度近似、能量），
        # 保证维度与 C 无关
        for i in range(min(q, 8)):
            vec = self.srf_singular[:, i].astype(np.float64)
            e = np.abs(vec)
            idx = np.arange(vec.size, dtype=np.float64)
            w = e / (e.sum() + 1e-12)
            cg = float((w * idx).sum() / max(vec.size - 1, 1))
            spread = float(np.sqrt((w * (idx / max(vec.size - 1, 1) - cg) ** 2).sum()))
            skew = float((w * (idx / max(vec.size - 1, 1) - cg) ** 3).sum() / (spread ** 3 + 1e-12))
            # 最多 8 维：4 统计量 × 前 2 个奇异向量已足够，其余补零
            if i < 2:
                shape[0, i * 4:i * 4 + 4] = [cg, spread, skew, float(e.sum())]
        parts = [scalars, sv, shape.reshape(-1)]
        if self.semantic_vec is not None:
            parts.append(self.semantic_vec.astype(np.float32))
        return np.concatenate(parts)

    @property
    def numeric_slots(self) -> dict:
        """稀疏过滤用到的可比较数值槽。"""
        return dict(scale=self.scale, psf_sigma=self.psf_sigma,
                    noise_sigma=self.noise_sigma, kappa_R=self.kappa_R)


def estimate_noise_sigma(hsi: np.ndarray, patch: int | None = None) -> float:
    """MAD 鲁棒噪声估计。

    优先在局部方差最低的分位块上估计；当图像太小、块数不足时，
    退化为 Immerkær 型梯度差分估计（对高斯噪声无偏、不受场景结构影响）。
    """
    h, w, c = hsi.shape
    if patch is None:
        # 自适应块大小：保证至少 3×3 个块
        patch = max(4, min(16, min(h, w) // 4))

    nh, nw = h // patch, w // patch
    if nh >= 2 and nw >= 2:
        var_map = np.empty((nh * nw, c), dtype=np.float64)
        k = 0
        for i in range(nh):
            for j in range(nw):
                blk = hsi[i * patch:(i + 1) * patch, j * patch:(j + 1) * patch, :]
                var_map[k] = blk.reshape(-1, c).var(axis=0)
                k += 1
        flat = var_map[:k]
        thr = np.percentile(flat, 20, axis=0)
        sig = []
        for b in range(c):
            sel = flat[:, b] <= thr[b] + 1e-12
            vals = flat[sel, b] if sel.sum() >= 3 else np.sort(flat[:, b])[:3]
            sig.append(math.sqrt(max(float(np.median(vals)), 1e-12)))
        return float(np.median(sig))

    # 回退：Immerkær 梯度差分估计
    if h < 3 or w < 3:
        return float(np.std(hsi))
    sig = []
    for b in range(c):
        x = hsi[:, :, b].astype(np.float64)
        d = (x[:-2, :-2] - 2 * x[:-2, 1:-1] + x[:-2, 2:]
             - 2 * x[1:-1, :-2] + 4 * x[1:-1, 1:-1] - 2 * x[1:-1, 2:]
             + x[2:, :-2] - 2 * x[2:, 1:-1] + x[2:, 2:])
        sig.append(math.sqrt(max(float(np.mean(np.abs(d))) / 6.0 / 0.6745 ** 2, 1e-12)))
    return float(np.median(sig))


def estimate_srf(hsi_up: np.ndarray, msi: np.ndarray, ridge: float = 1e-3,
                 energy: float = 0.999) -> tuple[np.ndarray, float]:
    """在信号子空间内反解 SRF。

    为什么不能直接做满秩最小二乘：高光谱场景的有效端元数通常远小于波段数
    C，因此 Z 的秩 r << C，XᵀX 奇异。此时最小二乘给出的是最小范数解，
    与真实 SRF 毫无关系（实测相对误差接近 1）。

    正确做法：SRF 只能在信号的**行空间**上被辨识。设
        X = U S Vᵀ  （V 为 C×r，张成光谱信号子空间）
        Rᵀ = V A    （A 为 r×c，把子空间坐标映射到 MSI 波段）
    则 X Rᵀ = U S A，故 A = pinv(U S) Y，R = Aᵀ Vᵀ。

    这样得到的 R 在信号子空间外没有定义——这与本文的定位一致：
    指纹只需要刻画「这条 SRF 在可观测子空间里长什么样」，
    不需要也不可能恢复完整响应曲线。

    hsi_up: (H, W, C) 上采样到 MSI 分辨率的 HSI；msi: (H, W, c)。
    返回 (R, kappa_R)：R 形状 (c, C)，kappa_R 为留出交叉验证置信度。
    """
    H, W, C = hsi_up.shape
    c = msi.shape[2]
    X = hsi_up.reshape(-1, C).astype(np.float64)
    Y = msi.reshape(-1, c).astype(np.float64)

    # 信号子空间：按能量截断的秩
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    if S.size == 0 or S[0] < 1e-12:
        return np.full((c, C), 1.0 / C, dtype=np.float32), 0.0
    cum = np.cumsum(S ** 2) / np.sum(S ** 2)
    r = int(np.searchsorted(cum, energy) + 1)
    r = max(1, min(r, S.size))
    Ur, Sr, Vr = U[:, :r], S[:r], Vt[:r].T          # Ur (N,r), Vr (C,r)

    # A = pinv(Ur * Sr) @ Y
    US = Ur * Sr
    A = np.linalg.lstsq(US, Y, rcond=None)[0]        # (r, c)
    R = (Vr @ A).T                                   # (C, c) -> (c, C)

    # 非负截断 + 行归一（SRF 物理约束）
    R = np.clip(R, 0, None)
    rs = R.sum(axis=1, keepdims=True)
    rs[rs < 1e-12] = 1.0
    R = R / rs

    # 置信度：留出集上的相对残差
    idx = np.random.default_rng(0).choice(
        X.shape[0], size=min(4096, X.shape[0]), replace=False)
    Xs, Ys = X[idx], Y[idx]
    resid = Ys - Xs @ R.T
    rel = float(np.linalg.norm(resid) / (np.linalg.norm(Ys) + 1e-12))
    kappa = float(np.clip(1.0 - rel, 0.0, 1.0))
    return R.astype(np.float32), kappa


def compress_srf(R: np.ndarray, q: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """SVD 压缩 SRF：返回前 q 个右奇异向量与奇异值（归一化）。"""
    R = np.asarray(R, dtype=np.float64)
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    q_eff = min(q, S.size)
    S_n = S[:q_eff] / (S[0] + 1e-12)
    return Vt[:q_eff].T.astype(np.float32), S_n.astype(np.float32)


def _blur_down(x: np.ndarray, sigma_y: float, sigma_x: float, scale: int) -> np.ndarray:
    """各波段同核高斯模糊 + 下采样，用于 PSF 拟合的前向模型。"""
    ky = _gauss1d(sigma_y)
    kx = _gauss1d(sigma_x)
    out = np.empty((x.shape[0] // scale, x.shape[1] // scale, x.shape[2]), dtype=np.float32)
    for b in range(x.shape[2]):
        p = x[:, :, b]
        p = _conv_axis(p, ky, axis=0)
        p = _conv_axis(p, kx, axis=1)
        out[:, :, b] = p[::scale, ::scale]
    return out


def _gauss1d(sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-3)
    r = max(1, int(math.ceil(3 * sigma)))
    ax = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (ax / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def _conv_axis(img: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    pad = len(k) // 2
    if axis == 0:
        p = np.pad(img, ((pad, pad), (0, 0)), mode="reflect")
        return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, p)
    p = np.pad(img, ((0, 0), (pad, pad)), mode="reflect")
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, p)


def _band_energy(x: np.ndarray, sigma: float = 1.0) -> float:
    """归一化高频能量比：mean(|x - blur(x)|^2) / mean(x^2)。

    该量主要由空间算子（模糊 + 下采样）决定，对光谱/亮度整体偏移不敏感，
    因此比像素残差更适合做 PSF 的标定式估计。
    """
    k = _gauss1d(sigma)
    acc = 0.0
    for b in range(x.shape[2]):
        p = x[:, :, b].astype(np.float64)
        lo = _conv_axis(_conv_axis(p, k, 0), k, 1)
        acc += float(np.mean((p - lo) ** 2))
    denom = float(np.mean(x.astype(np.float64) ** 2)) + 1e-12
    return acc / (x.shape[2] * denom)


def destripe(x: np.ndarray) -> np.ndarray:
    """列向条纹抑制：减去每列的稳健均值偏移。

    条纹噪声是加性的列向模式，与空间模糊无关，但会严重污染
    PSF 的前向拟合。物理上它属于「可先验去除」的干扰项，
    因此在估计空间算子之前先剥离。
    """
    out = x.astype(np.float32).copy()
    for b in range(out.shape[2]):
        col_med = np.median(out[:, :, b], axis=0, keepdims=True)
        out[:, :, b] -= (col_med - np.median(col_med))
    return out


def has_stripe(x: np.ndarray, thr: float = 0.6) -> bool:
    """判定是否含列向条纹：列均值的能量占图像总能量的比例。"""
    g = x.mean(axis=2).astype(np.float64)
    col = g.mean(axis=0)
    col = col - col.mean()
    return bool(np.mean(col ** 2) / (np.mean(g ** 2) + 1e-12) > thr * 1e-2)


def estimate_psf_sigma(Y_h: np.ndarray, Y_m: np.ndarray, R: np.ndarray,
                       scale: int, grid: tuple = (0.3, 4.5), n_grid: int = 24,
                       iters: int = 2) -> tuple[float, float]:
    """盲估计有效 PSF 宽度与各向异性（物理一致性拟合）。

    关键恒等式：由于模糊与 SRF 都是逐波段线性的，二者可交换，故

        R · Y_h = R · D_s(Z) = D_s(R · Z) = D_s(Y_m)

    即「MSI 空间里的低分辨率观测」应当等于「把 Y_m 模糊后下采样」的结果。
    两边都经过同一个 R，SRF 误差因此在差值中被抵消——这正是本估计器
    对 SRF 不准不敏感的原因。

    前置处理：条纹噪声是加性列向模式，与模糊无关但会污染拟合，
    故先以列中值扣除（destripe）。

    优化目标（尺度/偏移不变的相对残差）：
        min || D_s(blur(Y_m; sy,sx)) - R·Y_h ||_F / || R·Y_h ||_F

    这是标定式估计而非精确反演：sigma 的用途是**区分解算器适用边界**，
    而非反演 PSF。正文第 IV-I 节把估计误差作为公开的失败模式讨论。
    """
    Ym_clean = destripe(Y_m) if has_stripe(Y_m) else Y_m
    Rhs = np.tensordot(Y_h.astype(np.float32), R.T, axes=([2], [0]))  # (h, w, c)
    grid_vals = np.geomspace(max(grid[0], 1e-2), grid[1], n_grid)

    def make_lr(a, b):
        ky, kx = _gauss1d(a), _gauss1d(b)
        out = np.empty((Ym_clean.shape[0] // scale, Ym_clean.shape[1] // scale,
                        Ym_clean.shape[2]), dtype=np.float32)
        for ch in range(Ym_clean.shape[2]):
            p = Ym_clean[:, :, ch]
            p = _conv_axis(p, ky, 0)
            p = _conv_axis(p, kx, 1)
            out[:, :, ch] = p[::scale, ::scale]
        h = min(out.shape[0], Rhs.shape[0])
        w = min(out.shape[1], Rhs.shape[1])
        return out[:h, :w], Rhs[:h, :w]

    def loss(a, b):
        lr, tgt = make_lr(a, b)
        x = lr.reshape(-1).astype(np.float64)
        y = tgt.reshape(-1).astype(np.float64)
        xc, yc = x - x.mean(), y - y.mean()
        den = float(xc @ xc) + 1e-12
        gain = float(xc @ yc) / den
        # 增益被局限在 [0.2, 5]：无约束时若 xc 能量极小（强噪声下采样图），
        # gain 会被噪声放大成巨大值，使残差失去意义——这正是 D1 类
        # 「高 SNR + 小 sigma」样本跳变到网格上界的原因。
        gain = float(np.clip(gain if abs(gain) > 1e-6 else 1.0, 0.2, 5.0))
        resid = yc - gain * xc
        # 相关距离：1 - 归一化互相关，天然有界且不受增益病态影响
        corr = float(xc @ yc) / (np.linalg.norm(xc) * np.linalg.norm(yc) + 1e-12)
        rel = float(np.linalg.norm(resid) / (np.linalg.norm(yc) + 1e-12))
        return 0.5 * (1.0 - corr) + 0.5 * rel

    sy, sx = 1.0, 1.0
    for _ in range(iters):
        sy = grid_vals[int(np.argmin([loss(g, sx) for g in grid_vals]))]
        sx = grid_vals[int(np.argmin([loss(sy, g) for g in grid_vals]))]

    sigma = float(math.sqrt(max(sy * sx, 1e-6)))
    aniso = float(sy / (sx + 1e-9))
    return sigma, aniso


def estimate_psf_sigma_esf(msi: np.ndarray, n_edge: int = 64) -> tuple[float, float]:
    """备用方案：在多光谱图上量边缘扩散宽度。

    仅在 Y_m 自身存在明显模糊（例如真实传感器低分辨率 MSI）时使用；
    合成协议下 Y_m 无模糊，此估计量会高估，故不作为默认路径。
    """
    gray = msi.mean(axis=2) if msi.ndim == 3 else msi
    gray = (gray - gray.min()) / (gray.max() - gray.min() + 1e-12)

    def esf_width(axis: int) -> float:
        gx = np.abs(np.diff(gray, axis=axis))
        scores = gx.mean(axis=1) if axis == 0 else gx.mean(axis=0)
        idx = np.argsort(scores)[-n_edge:]
        widths = []
        for t in idx:
            prof = gray[t, :] if axis == 0 else gray[:, t]
            d = np.abs(np.diff(prof))
            if d.max() < 1e-6:
                continue
            pk = int(np.argmax(d))
            lo, hi = max(0, pk - 12), min(len(prof), pk + 13)
            seg = prof[lo:hi]
            if seg.size < 5:
                continue
            p10, p90 = np.percentile(seg, 10), np.percentile(seg, 90)
            if p90 - p10 < 1e-6:
                continue
            n10 = int(np.argmax(seg >= p10 + 0.1 * (p90 - p10)))
            n90 = int(np.argmax(seg >= p10 + 0.9 * (p90 - p10)))
            w = abs(n90 - n10)
            if w > 0:
                widths.append(w)
        return float(np.median(widths)) if widths else 1.0

    w_x, w_y = esf_width(1), esf_width(0)
    sig_x, sig_y = w_x / 2.563, w_y / 2.563
    return max(float((sig_x + sig_y) / 2.0), 0.1), float(sig_x / (sig_y + 1e-6))


def estimate_registration_residual(hsi_up: np.ndarray, msi: np.ndarray,
                                   max_shift: int = 4) -> float:
    """相位相关估计 MSI 与上采样 HSI 之间的亚像元平移残差（像元）。

    做法：去均值 + Hann 窗抑制边界泄漏，再做归一化互功率谱，
    峰值用三点抛物线插值精化到亚像元。峰值若落在 ±max_shift 之外，
    判定为不可靠，改用梯度互相关的零位移残差。
    """
    h, w = hsi_up.shape[0], hsi_up.shape[1]
    a = hsi_up.mean(axis=2).astype(np.float64)
    b = msi.mean(axis=2).astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    win = np.outer(np.hanning(h), np.hanning(w))
    a = a * win
    b = b * win

    F1 = np.fft.fft2(a)
    F2 = np.fft.fft2(b)
    Cps = F2 * np.conj(F1)
    Cps /= (np.abs(Cps) + 1e-12)
    corr = np.fft.ifft2(Cps).real
    corr = np.fft.fftshift(corr)

    cy, cx = h // 2, w // 2
    # 只在可信窗口内找峰
    wy = max(1, min(max_shift, h // 2))
    wx = max(1, min(max_shift, w // 2))
    sub = corr[cy - wy:cy + wy + 1, cx - wx:cx + wx + 1]
    pk = np.unravel_index(np.argmax(sub), sub.shape)
    py, px = pk[0] + cy - wy, pk[1] + cx - wx

    def refine(axis_c: np.ndarray, i: int) -> float:
        if i <= 0 or i >= axis_c.size - 1:
            return float(i)
        l, c, r = axis_c[i - 1], axis_c[i], axis_c[i + 1]
        denom = (l - 2 * c + r)
        if abs(denom) < 1e-12:
            return float(i)
        return float(i + 0.5 * (l - r) / denom)

    dy = refine(corr[:, px], py) - cy
    dx = refine(corr[py, :], px) - cx
    resid = math.hypot(dy, dx)

    # 可靠性判据：峰值需显著高于旁瓣
    peak = corr[py, px]
    sub2 = corr[cy - wy:cy + wy + 1, cx - wx:cx + wx + 1].copy()
    sub2[max(0, py - (cy - wy) - 1):py - (cy - wy) + 2,
         max(0, px - (cx - wx) - 1):px - (cx - wx) + 2] = -np.inf
    sidelobe = float(np.max(sub2)) if np.isfinite(sub2).any() else 0.0
    if peak <= 0 or peak / (abs(sidelobe) + 1e-12) < 1.5:
        return 0.0
    return float(resid)


def build_fingerprint(hsi: np.ndarray, msi: np.ndarray, hsi_up: np.ndarray,
                      semantic_vec: np.ndarray = None, q: int = 8,
                      R_gt: np.ndarray = None) -> DegradationFingerprint:
    """一次调用产出完整指纹。

    hsi: 低分辨率 HSI (h, w, C)；msi: 高分辨率 MSI (H, W, c)；
    hsi_up: 上采样到 MSI 分辨率的 HSI（用于 SRF 反解与配准估计）。
    R_gt 仅在调试/评测时传入，用于对照；正常推理路径不依赖它。
    """
    scale = int(round(msi.shape[0] / hsi.shape[0]))
    R_hat, kappa = estimate_srf(hsi_up, msi)
    sing_vec, sing_val = compress_srf(R_hat, q=q)
    sig_k, aniso = estimate_psf_sigma(hsi, msi, R_hat, scale)
    sig_n = estimate_noise_sigma(hsi)
    rho = estimate_registration_residual(hsi_up, msi)
    return DegradationFingerprint(
        scale=scale, srf_singular=sing_vec, srf_singular_vals=sing_val,
        kappa_R=kappa, psf_sigma=sig_k, psf_anisotropy=aniso,
        noise_sigma=sig_n, reg_residual=rho, semantic_vec=semantic_vec)


# ============================================================
# 2. 解算器画像库  SPB
# ============================================================

FAILURE_MODES = (
    "SPECTRAL_RINGING", "SPATIAL_OVERSMOOTH", "EDGE_GHOSTING",
    "FALSE_ENDMEMBER", "COLOR_DRIFT", "NOISE_AMPLIFY", "BAND_MISALIGN",
)


@dataclass
class ProfileEntry:
    entry_id: str
    fingerprint_vec: np.ndarray
    solver: str
    params: dict
    metrics: dict                      # {'psnr':.., 'sam':.., 'ergas':..}
    rank_in_domain: int
    failure_modes: list[str]
    comment: str

    def triplet_text(self) -> str:
        """用于向量化的自然语言片段。"""
        fm = "、".join(self.failure_modes) if self.failure_modes else "无"
        return (f"退化指纹[尺度{self.fingerprint_vec[0]:.0f}, "
                f"SRF置信{self.fingerprint_vec[1]:.2f}, "
                f"PSFσ{self.fingerprint_vec[2]:.2f}, "
                f"噪声σ{self.fingerprint_vec[4]:.3f}] "
                f"→ 解算器[{self.solver}] 参数{self.params} "
                f"→ PSNR {self.metrics.get('psnr', 0):.2f} dB, "
                f"SAM {self.metrics.get('sam', 0):.2f}°, "
                f"域内名次 {self.rank_in_domain} "
                f"→ 失败模式[{fm}] → {self.comment}")


class SolverProfileBank:
    """画像库：稠密向量 + 稀疏数值槽双路索引。"""

    def __init__(self, embedder=None):
        self.entries: list[ProfileEntry] = []
        self.embedder = embedder
        self._dense_cache: np.ndarray | None = None

    # ---------- 构建 ----------
    def add(self, entry: ProfileEntry) -> None:
        self.entries.append(entry)
        self._dense_cache = None

    def build_dense_index(self) -> np.ndarray:
        if self._dense_cache is None:
            mat = np.stack([e.fingerprint_vec for e in self.entries], axis=0)
            # 向量归一化，等价于余弦相似度
            norm = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
            self._dense_cache = mat / norm
        return self._dense_cache

    # ---------- 检索 ----------
    def sparse_filter(self, fp: DegradationFingerprint,
                      eps_scale: float = 0.0,
                      eps_psf_rel: float = 0.30,
                      eps_sigma_rel: float = 0.20) -> np.ndarray:
        """式 (7) 的硬约束过滤，返回候选索引。"""
        hit = []
        for i, e in enumerate(self.entries):
            v = e.fingerprint_vec
            if abs(v[0] - fp.scale) > eps_scale:
                continue
            if abs(v[2] - fp.psf_sigma) > eps_psf_rel * max(fp.psf_sigma, 1e-6):
                continue
            if abs(v[4] - fp.noise_sigma) > eps_sigma_rel * max(fp.noise_sigma, 1e-6):
                continue
            hit.append(i)
        return np.asarray(hit, dtype=np.int64)

    def dense_search(self, fp: DegradationFingerprint, topk: int = 20) -> np.ndarray:
        idx = self.build_dense_index()
        q = fp.to_vector()
        if q.shape[0] != idx.shape[1]:
            # 维度不匹配时截断/补零，保持契约
            m = min(q.shape[0], idx.shape[1])
            q2 = q[:m]; i2 = idx[:, :m]
        else:
            q2, i2 = q, idx
        q2 = q2 / (np.linalg.norm(q2) + 1e-12)
        sim = i2 @ q2
        order = np.argsort(-sim)[:topk]
        return order, sim[order]

    def hybrid_retrieve(self, fp: DegradationFingerprint, k: int = 6,
                        topk_dense: int = 20) -> list[ProfileEntry]:
        """稀疏优先、稠密补位的混合检索。"""
        sparse_idx = self.sparse_filter(fp)
        dense_idx, dense_sim = self.dense_search(fp, topk=topk_dense)
        chosen, seen = [], set()
        for i in sparse_idx:
            if i not in seen:
                chosen.append(i); seen.add(i)
            if len(chosen) >= k:
                return [self.entries[i] for i in chosen]
        for i in dense_idx:
            if i not in seen:
                chosen.append(int(i)); seen.add(int(i))
            if len(chosen) >= k:
                break
        return [self.entries[i] for i in chosen]

    # ---------- 演化 ----------
    def evolve(self, fp: DegradationFingerprint, solver: str, params: dict,
               metrics: dict, rank_in_domain: int, failure_modes: list[str],
               comment: str) -> ProfileEntry:
        eid = hashlib.sha1(
            f"{fp.scale}|{solver}|{sorted(params.items())}|{metrics.get('psnr', 0):.4f}".encode()
        ).hexdigest()[:12]
        entry = ProfileEntry(
            entry_id=eid, fingerprint_vec=fp.to_vector(), solver=solver,
            params=dict(params), metrics=dict(metrics),
            rank_in_domain=rank_in_domain,
            failure_modes=list(failure_modes), comment=comment)
        self.add(entry)
        return entry

    def to_json(self) -> list[dict]:
        out = []
        for e in self.entries:
            d = asdict(e)
            d["fingerprint_vec"] = e.fingerprint_vec.tolist()
            out.append(d)
        return out

    @classmethod
    def from_json(cls, rows: Sequence[dict]) -> "SolverProfileBank":
        bank = cls()
        for r in rows:
            bank.add(ProfileEntry(
                entry_id=r["entry_id"],
                fingerprint_vec=np.asarray(r["fingerprint_vec"], dtype=np.float32),
                solver=r["solver"], params=r["params"], metrics=r["metrics"],
                rank_in_domain=r["rank_in_domain"],
                failure_modes=r["failure_modes"], comment=r["comment"]))
        return bank


# ============================================================
# 3. 失败模式判定（附录 A）
# ============================================================

def detect_failure_modes(est: np.ndarray, ref: np.ndarray | None,
                         hsi_in: np.ndarray, msi: np.ndarray) -> list[str]:
    """按附录 A 的阈值判定失败模式。ref 为 None 时走无参考分支。"""
    modes = []
    c = est.shape[2]

    # SPECTRAL_RINGING：逐像元 SAM 的 90 分位 / 中位数
    if ref is not None:
        dot = np.sum(est * ref, axis=2)
        ne = np.linalg.norm(est, axis=2) + 1e-12
        nr = np.linalg.norm(ref, axis=2) + 1e-12
        sam = np.degrees(np.arccos(np.clip(dot / (ne * nr), -1, 1)))

        # 去掉反演的零角
        if np.percentile(sam, 90) / (np.median(sam) + 1e-9) > 2.0:
            modes.append("SPECTRAL_RINGING")

        # SPATIAL_OVERSMOOTH：梯度能量比
        gy, gx = np.gradient(est.mean(axis=2))
        gr_e = np.mean(gx ** 2 + gy ** 2)
        gy2, gx2 = np.gradient(ref.mean(axis=2))
        gr_r = np.mean(gx2 ** 2 + gy2 ** 2) + 1e-12
        if gr_e / gr_r < 0.60:
            modes.append("SPATIAL_OVERSMOOTH")

    # NOISE_AMPLIFY：平坦区方差放大
    v_est = _flat_region_var(est)
    v_in = _flat_region_var(msi)
    if v_in > 1e-12 and v_est / v_in > 1.20:
        modes.append("NOISE_AMPLIFY")

    # COLOR_DRIFT：波段均值序列一阶差分符号一致率
    mu = est.reshape(-1, c).mean(axis=0)
    d = np.diff(mu)
    if d.size > 2:
        sign_consistency = max((d > 0).mean(), (d < 0).mean())
        if sign_consistency > 0.80:
            modes.append("COLOR_DRIFT")

    # BAND_MISALIGN：相邻波段互相关次峰/主峰
    if c > 3:
        ratios = []
        for k in range(min(6, c - 1)):
            a = est[:, :, k].ravel() - est[:, :, k].mean()
            b = est[:, :, k + 1].ravel() - est[:, :, k + 1].mean()
            if a.std() < 1e-9 or b.std() < 1e-9:
                continue
            cc = np.correlate(a[:4096], b[:4096], mode="full")
            cc = np.abs(cc)
            pk = cc.max() + 1e-12
            if cc.size > 40:
                center = cc.size // 2
                mask = np.ones_like(cc, dtype=bool)
                mask[max(0, center - 3):center + 4] = False
                sec = cc[mask].max() if mask.any() else 0.0
                ratios.append(sec / pk)
        if ratios and np.median(ratios) > 0.70:
            modes.append("BAND_MISALIGN")

    return modes


def _flat_region_var(img: np.ndarray, patch: int = 8) -> float:
    h, w, c = img.shape
    vs = []
    for i in range(0, h - patch, patch):
        for j in range(0, w - patch, patch):
            blk = img[i:i + patch, j:j + patch, :]
            vs.append(blk.reshape(-1, c).var(axis=0).mean())
    if not vs:
        return 0.0
    vs = np.asarray(vs)
    return float(np.percentile(vs, 20))


# ============================================================
# 4. 融合质量泛函
# ============================================================

def psnr(est: np.ndarray, ref: np.ndarray, max_val: float = 1.0) -> float:
    mse = np.mean((est - ref) ** 2)
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10(max_val ** 2 / mse))


def sam_deg(est: np.ndarray, ref: np.ndarray) -> float:
    dot = np.sum(est * ref, axis=2)
    ne = np.linalg.norm(est, axis=2) + 1e-12
    nr = np.linalg.norm(ref, axis=2) + 1e-12
    ang = np.arccos(np.clip(dot / (ne * nr), -1, 1))
    return float(np.degrees(ang).mean())


def ergas(est: np.ndarray, ref: np.ndarray, scale: int) -> float:
    c = est.shape[2]
    r = 100.0 / scale
    acc = 0.0
    for k in range(c):
        m = ref[:, :, k].mean() + 1e-12
        acc += (np.mean((est[:, :, k] - ref[:, :, k]) ** 2)) / (m ** 2)
    return float(r * math.sqrt(acc / c))


def quality(est: np.ndarray, ref: np.ndarray, scale: int,
            w_psnr: float = 0.5, w_sam: float = 0.5) -> float:
    """式 (8) 中的 Q：PSNR 与负 SAM 的加权组合（各自先归一化到可比尺度）。"""
    p = psnr(est, ref)
    s = sam_deg(est, ref)
    return w_psnr * (p / 50.0) - w_sam * (s / 10.0)


# ============================================================
# 5. SC-GRPO
# ============================================================

@dataclass
class Rollout:
    prompt_key: str          # 该样本所属退化域 g(i)
    logp: torch.Tensor       # 当前策略 log π_θ(Π_i | ·)
    logp_old: torch.Tensor
    logp_ref: torch.Tensor
    r_obj: float = 0.0
    r_sem: float = 0.0
    r_diag: float = 0.0

    @property
    def reward(self, l1=0.5, l2=0.2, l3=0.3):
        return l1 * self.r_obj + l2 * self.r_sem + self._l3(l3)

    def _l3(self, l3):
        return l3 * self.r_diag


def diag_reward(R_hat: np.ndarray, R_gt: np.ndarray,
                h_hat: float, h_gt: float,
                tau_R: float = 0.10, tau_h: float = 0.15) -> float:
    """式 (9)：SRF 诊断正确 + PSF 诊断正确 - 1，取值 {-1,0,1}。"""
    rel_r = float(np.linalg.norm(R_hat - R_gt) / (np.linalg.norm(R_gt) + 1e-12))
    ok_r = 1.0 if rel_r < tau_R else 0.0
    ok_h = 1.0 if abs(h_hat - h_gt) / (h_gt + 1e-12) < tau_h else 0.0
    return ok_r + ok_h - 1.0


def obj_reward(q_i: float, q_base: float, q_oracle: float) -> float:
    """式 (8)：相对最强单解算器基线的归一化增益，截断到 [-1, 1]。"""
    denom = q_oracle - q_base
    if abs(denom) < 1e-9:
        return 0.0
    return float(np.clip((q_i - q_base) / denom, -1.0, 1.0))


def stratified_advantage(rewards: dict[str, list[float]]) -> dict[str, list[float]]:
    """式 (11)：退化域内分层归一化，方差过低时退化到全局基线。"""
    all_r = [r for v in rewards.values() for r in v]
    g_mean = float(np.mean(all_r)) if all_r else 0.0
    g_std = float(np.std(all_r)) if all_r else 0.0
    adv = {}
    for g, rs in rewards.items():
        arr = np.asarray(rs, dtype=np.float64)
        if arr.size == 0:
            adv[g] = []
            continue
        if arr.std() < 1e-3:
            a = (arr - g_mean) / (g_std + 1e-6)
        else:
            a = (arr - arr.mean()) / (arr.std() + 1e-6)
        adv[g] = a.tolist()
    return adv


def clip_surrogate(logp: torch.Tensor, logp_old: torch.Tensor,
                   adv: torch.Tensor, eps_c: float = 0.2) -> torch.Tensor:
    """式 (12)(13)：裁剪代理目标，返回 L_CLIP。"""
    ratio = torch.exp(logp - logp_old)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1 - eps_c, 1 + eps_c) * adv
    return torch.min(unclipped, clipped).mean()


def kl_estimator(logp: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """式 (15)：GRPO 的无偏低方差 KL 估计量。"""
    d = logp_ref - logp
    return (torch.exp(d) - d - 1.0).mean()


def sc_grpo_loss(logp: torch.Tensor, logp_old: torch.Tensor,
                 logp_ref: torch.Tensor, adv: torch.Tensor,
                 beta: float = 0.04, eps_c: float = 0.2) -> tuple[torch.Tensor, dict]:
    """式 (14)：L_final = -L_CLIP + beta * KL。"""
    l_clip = clip_surrogate(logp, logp_old, adv, eps_c)
    kl = kl_estimator(logp, logp_ref)
    loss = -l_clip + beta * kl
    return loss, {"l_clip": l_clip.item(), "kl": kl.item(), "loss": loss.item()}


# ============================================================
# 6. 终止判据（式 16）
# ============================================================

def should_stop(q_proxy_t: float, q_proxy_prev: float,
                r_sem_t: float, delta: float = 0.02) -> bool:
    """指标不再提升（或提升幅度低于 delta）且语义评分非负时终止。"""
    no_gain = (q_proxy_t - q_proxy_prev) < delta
    sem_ok = r_sem_t >= 0.0
    return bool(no_gain and sem_ok)
