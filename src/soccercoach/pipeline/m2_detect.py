"""M2 检测：Ultralytics YOLO 检测球员与足球。

重依赖（torch/ultralytics）在类内部导入，未安装 [cv] 时不影响核心库导入。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detections:
    """单帧检测结果。"""

    xyxy: np.ndarray      # (N, 4)
    confidence: np.ndarray  # (N,)
    class_id: np.ndarray  # (N,)


class YoloDetector:
    def __init__(self, cfg: dict):
        from ultralytics import YOLO  # 延迟导入

        self.person_class_id = int(cfg.get("person_class_id", 0))
        self.ball_class_id = int(cfg.get("ball_class_id", 32))
        self.conf = float(cfg.get("conf_threshold", 0.25))
        self.iou = float(cfg.get("iou_threshold", 0.5))
        self.imgsz = int(cfg.get("imgsz", 1280))
        self.device = cfg.get("device")  # None -> ultralytics 自动选择
        self.model = YOLO(cfg.get("weights", "yolov8n.pt"))

    def detect(self, frame: np.ndarray) -> Detections:
        res = self.model.predict(
            frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            device=self.device, verbose=False,
        )[0]
        boxes = res.boxes
        return Detections(
            xyxy=boxes.xyxy.cpu().numpy(),
            confidence=boxes.conf.cpu().numpy(),
            class_id=boxes.cls.cpu().numpy().astype(int),
        )

    def track(
        self, frame: np.ndarray, tracker_cfg: str, classes: list[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """检测+追踪（ultralytics 原生，BoT-SORT GMC+ReID）。

        持续调用需保持同一实例（内部用 persist 维护轨迹状态）。
        Returns: (xyxy(N,4), conf(N,), class_id(N,), track_id(N,))。
        """
        res = self.model.track(
            frame, persist=True, tracker=tracker_cfg, classes=classes,
            conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            device=self.device, verbose=False,
        )[0]
        b = res.boxes
        if b is None or b.id is None:
            e = np.empty((0, 4))
            return e, np.empty(0), np.empty(0, int), np.empty(0, int)
        return (
            b.xyxy.cpu().numpy(),
            b.conf.cpu().numpy(),
            b.cls.cpu().numpy().astype(int),
            b.id.cpu().numpy().astype(int),
        )
