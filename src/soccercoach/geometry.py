"""像素坐标 <-> 球场坐标（米）的 homography 几何。

坐标约定：
- 图像点 (x_img, y_img) 单位像素，原点左上。
- 球场点 (x_pitch, y_pitch) 单位米，原点球场中心。
- homography H 满足 [x_p, y_p, 1]^T ~ H @ [x_i, y_i, 1]^T（图像->球场）。
"""

from __future__ import annotations

import cv2
import numpy as np


def compute_homography(
    image_pts: np.ndarray, pitch_pts: np.ndarray, ransac_thresh_m: float = 3.0
) -> tuple[np.ndarray, float]:
    """由对应点求图像->球场 homography（>=5 点用 RANSAC 剔除误检关键点）。

    Args:
        image_pts: (N, 2) 像素坐标，N >= 4。
        pitch_pts: (N, 2) 球场坐标（米），与 image_pts 一一对应。
        ransac_thresh_m: RANSAC 重投影阈值（球场坐标，米）。

    Returns:
        (H, reproj_rmse_m): 3x3 homography 与内点上的重投影 RMSE（米）。
    """
    image_pts = np.asarray(image_pts, dtype=np.float64)
    pitch_pts = np.asarray(pitch_pts, dtype=np.float64)
    if image_pts.shape[0] < 4:
        raise ValueError(f"标定至少需要 4 个对应点，收到 {image_pts.shape[0]} 个")
    if image_pts.shape != pitch_pts.shape:
        raise ValueError("image_pts 与 pitch_pts 形状必须一致")

    if image_pts.shape[0] >= 5:
        H, mask = cv2.findHomography(image_pts, pitch_pts, cv2.RANSAC, ransac_thresh_m)
    else:
        H, mask = cv2.findHomography(image_pts, pitch_pts, method=0)
    if H is None:
        raise ValueError("homography 求解失败（点可能共线或退化）")

    inliers = mask.ravel().astype(bool) if mask is not None else np.ones(len(image_pts), bool)
    if inliers.sum() < 4:
        inliers = np.ones(len(image_pts), bool)
    projected = apply_homography(H, image_pts[inliers])
    rmse = float(np.sqrt(np.mean(np.sum((projected - pitch_pts[inliers]) ** 2, axis=1))))
    return H, rmse


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """对 (N, 2) 点批量应用 homography，返回 (N, 2)。"""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64))
    return out.reshape(-1, 2)


def reproj_confidence(rmse_m: float, tol_m: float = 2.0) -> float:
    """把重投影 RMSE（米）映射到 [0,1] 的 homography 置信度。

    rmse=0 -> 1.0；rmse=tol_m -> ~0.37；单调下降。
    """
    rmse_m = max(0.0, float(rmse_m))
    return float(np.exp(-rmse_m / max(tol_m, 1e-6)))
