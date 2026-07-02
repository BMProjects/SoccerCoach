"""M5 球场标定与小地图映射：脚点像素 -> 球场坐标（米）。

标定用 ManualCalibration（人工标定兜底，审核补强 #2），逐帧应用 homography。
"""

from __future__ import annotations

import numpy as np

from ..calibration import ManualCalibration


def foot_point(xyxy: np.ndarray) -> tuple[float, float]:
    """bbox 底边中点作为球员落地点。"""
    x1, y1, x2, y2 = xyxy
    return (float((x1 + x2) / 2), float(y2))


def map_frame_points(
    frame: int, image_xy: np.ndarray, calibration: ManualCalibration
) -> tuple[np.ndarray, float]:
    """把某帧一批像素脚点映射到球场坐标，返回 (pitch_xy (N,2), homography_conf)。"""
    pitch_xy, conf = calibration.pixel_to_pitch(frame, image_xy)
    return pitch_xy, conf
