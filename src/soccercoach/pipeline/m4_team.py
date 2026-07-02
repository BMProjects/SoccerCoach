"""M4 队伍归属：球衣区域颜色 KMeans 聚 2 类，整段投票稳定归属。

仅依赖 OpenCV + sklearn 风格的 KMeans（用 scipy/numpy 实现，避免额外依赖）。
"""

from __future__ import annotations

import numpy as np


def jersey_color(frame: np.ndarray, xyxy: np.ndarray, top: float, bottom: float) -> np.ndarray:
    """裁剪球衣区域并返回平均 HSV 颜色 (3,)。"""
    import cv2

    x1, y1, x2, y2 = xyxy.astype(int)
    h = y2 - y1
    cy1, cy2 = y1 + int(h * top), y1 + int(h * bottom)
    crop = frame[max(cy1, 0):max(cy2, 1), max(x1, 0):max(x2, 1)]
    if crop.size == 0:
        return np.zeros(3)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return hsv.reshape(-1, 3).mean(axis=0)


def _kmeans2(x: np.ndarray, iters: int = 25, seed: int = 0) -> np.ndarray:
    """极简 2-均值聚类，返回每样本的簇标签 (N,) in {0,1}。"""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=2, replace=False)
    centers = x[idx].astype(np.float64)
    labels = np.zeros(len(x), dtype=int)
    for _ in range(iters):
        d0 = np.linalg.norm(x - centers[0], axis=1)
        d1 = np.linalg.norm(x - centers[1], axis=1)
        new = (d1 < d0).astype(int)
        if np.array_equal(new, labels):
            break
        labels = new
        for k in (0, 1):
            if np.any(labels == k):
                centers[k] = x[labels == k].mean(axis=0)
    return labels


def assign_teams(colors_by_track: dict[int, list[np.ndarray]]) -> dict[int, str]:
    """按每 track 的球衣颜色样本，聚 2 队并投票，返回 {track_id: 'A'|'B'}。"""
    track_ids = list(colors_by_track.keys())
    means = np.array([np.mean(colors_by_track[t], axis=0) for t in track_ids])
    labels = _kmeans2(means)
    return {t: ("A" if lab == 0 else "B") for t, lab in zip(track_ids, labels, strict=True)}
