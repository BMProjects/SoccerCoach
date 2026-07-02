"""M3 多目标追踪：supervision.ByteTrack 封装。

产出每帧 (track_id, xyxy, det_conf)；ID switch 等连续性统计留待聚合层。
"""

from __future__ import annotations

import numpy as np


class ByteTracker:
    def __init__(self, cfg: dict):
        import supervision as sv  # 延迟导入

        self._sv = sv
        self.tracker = sv.ByteTrack(
            track_activation_threshold=float(cfg.get("track_activation_threshold", 0.25)),
            lost_track_buffer=int(cfg.get("lost_track_buffer", 30)),
            minimum_matching_threshold=float(cfg.get("minimum_matching_threshold", 0.8)),
        )

    def update(self, xyxy: np.ndarray, confidence: np.ndarray, class_id: np.ndarray):
        """返回带 tracker_id 的 supervision Detections。"""
        sv = self._sv
        dets = sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)
        return self.tracker.update_with_detections(dets)
