"""Second-order non-causal Volterra adaptive filter for motion artefact removal."""

from __future__ import annotations

import numpy as np

__all__ = ["noncausal_volterra_filter"]


def noncausal_volterra_filter(
    u: np.ndarray,
    d: np.ndarray,
    M: int,
    K: int,
    mu1: float,
    alpha_u: float,
    M2: int,
    mu_min: float = 1e-5,
) -> np.ndarray:
    """Apply a length-preserving second-order Volterra adaptive filter.

    中文注释：
    输入 u 是运动/补偿参考信号，d 是当前待去伪影 PPG；M/K 定义过去项和
    未来项组成的非因果一阶 tap。输出为与 d 等长的误差信号。二阶项只取
    距离当前样本最近的 M2 个 tap 生成上三角组合，避免完整二阶 Volterra
    维度爆炸。mu2 使用 alpha_u * mu1，并统一使用 mu_min 下限保护。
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
    span = M + K
    out = d_arr.copy()
    if n - K < M:
        return out

    near_idx = _nearest_tap_indices(M, K, M2)
    quad_size = len(near_idx) * (len(near_idx) + 1) // 2
    w1 = np.zeros(span, dtype=float)
    w2 = np.zeros(quad_size, dtype=float)
    mu1 = max(float(mu_min), float(mu1))
    mu2 = max(float(mu_min), float(alpha_u) * mu1)
    eps = 1e-9

    for idx in range(M - 1, n - K):
        # 中文注释：tap 顺序与 noncausal_lms_filter 一致，从未来 K 点到过去 M-1 点。
        x = u_arr[idx - M + 1 : idx + K + 1][::-1]
        q = _quadratic_features(x[near_idx])
        y = float(np.dot(w1, x) + np.dot(w2, q))
        err = float(d_arr[idx] - y)
        out[idx] = err
        w1 += (mu1 / (float(np.dot(x, x)) + eps)) * x * err
        w2 += (mu2 / (float(np.dot(q, q)) + eps)) * q * err
    out[~np.isfinite(out)] = 0.0
    return out


def _nearest_tap_indices(M: int, K: int, M2: int) -> np.ndarray:
    """Select nearest tap indices, preferring current/past before future ties."""

    offsets = list(range(K, -M, -1))

    def key(item: tuple[int, int]) -> tuple[int, int]:
        idx, offset = item
        future_penalty = 1 if offset > 0 else 0
        return (abs(offset), future_penalty, idx)

    chosen = sorted(enumerate(offsets), key=key)[: max(1, min(int(M2), len(offsets)))]
    return np.asarray([idx for idx, _ in sorted(chosen)], dtype=int)


def _quadratic_features(x: np.ndarray) -> np.ndarray:
    vals: list[float] = []
    for i in range(len(x)):
        for j in range(i, len(x)):
            vals.append(float(x[i] * x[j]))
    return np.asarray(vals, dtype=float)


def _zscore(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float).copy()
    arr[~np.isfinite(arr)] = 0.0
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if not np.isfinite(sd) or sd <= 1e-12:
        return arr - float(np.mean(arr))
    return (arr - float(np.mean(arr))) / sd
