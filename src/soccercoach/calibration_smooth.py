"""球场关键点标定的时序平滑（压制逐帧 homography 抖动）。

对逐帧求得的 H 序列：先剔除高重投影 RMSE 的离群帧，再对归一化 H（除以 H[2,2]）
按帧序做 EMA 平滑。输出关键帧序列，交给 ManualCalibration 做缺帧插值。
"""

from __future__ import annotations

import numpy as np


def smooth_homographies(
    keyframes: list[tuple[int, np.ndarray, float]],
    max_rmse_m: float = 3.0,
    ema_alpha: float = 0.4,
) -> tuple[list[tuple[int, np.ndarray, float]], int]:
    """时序平滑逐帧 H。

    Args:
        keyframes: [(frame, H(3x3), rmse_m), ...]，未必有序。
        max_rmse_m: 超过此重投影 RMSE 的帧视为离群并剔除。
        ema_alpha: EMA 系数（越大越贴近当前帧，越小越平滑）。

    Returns:
        (平滑后的 keyframes, 被剔除的离群帧数)。
    """
    ordered = sorted(keyframes, key=lambda k: k[0])
    kept = [(f, H, r) for (f, H, r) in ordered if r <= max_rmse_m]
    dropped = len(ordered) - len(kept)
    if not kept:
        return [], dropped

    out: list[tuple[int, np.ndarray, float]] = []
    ema: np.ndarray | None = None
    for f, H, r in kept:
        Hn = H / H[2, 2]  # 归一化尺度后再平滑，避免尺度自由度干扰
        ema = Hn if ema is None else ema_alpha * Hn + (1 - ema_alpha) * ema
        out.append((f, ema.copy(), r))
    return out, dropped
