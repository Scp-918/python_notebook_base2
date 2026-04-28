"""Random Fourier Feature LMS adaptive filter."""

from __future__ import annotations

import numpy as np

__all__ = ["noncausal_rff_lms_filter"]


def noncausal_rff_lms_filter(
    u: np.ndarray,
    d: np.ndarray,
    M: int,
    K: int,
    mu: float,
    D: int,
    sigma: float,
    rff_seed: int,
    mu_min: float = 1e-5,
) -> np.ndarray:
    """Apply deterministic RFF-LMS using a non-causal tap vector.

    中文注释：
    输入 u/d 分别为参考信号和待滤波信号；M/K 组成与 LMS 相同的非因果 tap。
    随机特征 W、b 由 rff_seed 固定生成，因此同一 trial 参数可完全复现。
    输出为在线更新后的误差信号，长度与输入窗口一致。
    """

    u_arr = _zscore(np.asarray(u, dtype=float).ravel())
    d_arr = _zscore(np.asarray(d, dtype=float).ravel())
    n = min(u_arr.size, d_arr.size)
    if n == 0:
        return np.asarray([], dtype=float)
    u_arr = u_arr[:n]
    d_arr = d_arr[:n]

    M = max(1, int(M))
    K = max(0, int(K))
    P = M + K
    out = d_arr.copy()
    if n - K < M:
        return out

    D = max(1, int(D))
    sigma = max(float(sigma), 1e-6)
    rng = np.random.default_rng(int(rff_seed) % (2**32))
    W = rng.normal(0.0, 1.0 / sigma, size=(D, P))
    b = rng.uniform(0.0, 2.0 * np.pi, size=D)
    theta = np.zeros(D, dtype=float)
    scale = float(np.sqrt(2.0 / D))
    mu = max(float(mu_min), float(mu))

    for idx in range(M - 1, n - K):
        # 中文注释：固定随机特征把非线性核近似转成普通线性 LMS 更新。
        x = u_arr[idx - M + 1 : idx + K + 1][::-1]
        z = scale * np.cos(W @ x + b)
        y = float(theta @ z)
        err = float(d_arr[idx] - y)
        out[idx] = err
        theta += mu * err * z
    out[~np.isfinite(out)] = 0.0
    return out


def _zscore(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float).copy()
    arr[~np.isfinite(arr)] = 0.0
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if not np.isfinite(sd) or sd <= 1e-12:
        return arr - float(np.mean(arr))
    return (arr - float(np.mean(arr))) / sd
