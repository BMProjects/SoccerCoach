"""人工标定兜底（审核补强 #2）。

manual_calibration.json 结构：
{
  "match_id": "demo_001",
  "image_size": [1920, 1080],
  "keyframes": [
    {"frame": 0,   "correspondences": [
        {"image": [x_px, y_px], "pitch_keypoint": "center_mark"}, ...  // >=4 个
    ]},
    {"frame": 500, "correspondences": [...]}   // 关键帧重标定
  ]
}

支持：多关键帧 + 帧间 homography 元素线性插值。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geometry import apply_homography, compute_homography, reproj_confidence
from .pitch import Pitch


class ManualCalibration:
    """按帧提供 homography 与像素->球场映射。"""

    def __init__(self, keyframes: list[tuple[int, np.ndarray, float]]):
        # keyframes: 已按 frame 升序的 (frame, H(3x3), reproj_rmse_m)
        if not keyframes:
            raise ValueError("至少需要 1 个标定关键帧")
        self._frames = [kf[0] for kf in keyframes]
        self._Hs = [kf[1] for kf in keyframes]
        self._rmse = [kf[2] for kf in keyframes]

    @classmethod
    def from_file(cls, path: str | Path, pitch: Pitch) -> ManualCalibration:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        keyframes = []
        for kf in sorted(data["keyframes"], key=lambda k: k["frame"]):
            image_pts, pitch_pts = [], []
            for corr in kf["correspondences"]:
                image_pts.append(corr["image"])
                pitch_pts.append(pitch.keypoint(corr["pitch_keypoint"]))
            H, rmse = compute_homography(np.array(image_pts), np.array(pitch_pts))
            keyframes.append((int(kf["frame"]), H, rmse))
        return cls(keyframes)

    def homography_at(self, frame: int) -> tuple[np.ndarray, float]:
        """返回该帧的 (H, reproj_rmse_m)，关键帧之间线性插值。"""
        frames = self._frames
        if frame <= frames[0]:
            return self._Hs[0], self._rmse[0]
        if frame >= frames[-1]:
            return self._Hs[-1], self._rmse[-1]
        # 定位区间 [i, i+1]
        i = np.searchsorted(frames, frame) - 1
        f0, f1 = frames[i], frames[i + 1]
        t = (frame - f0) / (f1 - f0)
        H = (1 - t) * self._Hs[i] + t * self._Hs[i + 1]
        rmse = (1 - t) * self._rmse[i] + t * self._rmse[i + 1]
        return H, rmse

    def pixel_to_pitch(
        self, frame: int, image_xy: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """把像素坐标映射到球场坐标（米），并返回该帧 homography 置信度。"""
        H, rmse = self.homography_at(frame)
        pitch_xy = apply_homography(H, image_xy)
        return pitch_xy, reproj_confidence(rmse)
