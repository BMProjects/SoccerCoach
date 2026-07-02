"""M5 自动标定：YOLOv8-pose 球场关键点 -> 逐帧 homography。

用 roboflow 兼容的 32 关键点球场模型（HF: yolov8x-pose-pitch-keypoint-detector），
把置信关键点匹配到 FIFA 模板求 homography，无需人工点选、无需 Roboflow API key。
重依赖（ultralytics）在类内部导入。
"""

from __future__ import annotations

import numpy as np

from ..geometry import compute_homography
from ..pitch_template import roboflow_template_fifa


class PitchKeypointCalibrator:
    def __init__(
        self,
        weights: str,
        min_kpt_conf: float = 0.5,
        min_points: int = 4,
        length_m: float = 105.0,
        width_m: float = 68.0,
        device=None,
        min_spread_x: float = 0.30,
        min_spread_y: float = 0.18,
        refine_lines: bool = False,
        refine_search_px: float = 25.0,
        refine_iters: int = 3,
    ):
        from ultralytics import YOLO  # 延迟导入

        self.model = YOLO(weights)
        self.template = roboflow_template_fifa(length_m, width_m)  # (32, 2)
        self.min_kpt_conf = float(min_kpt_conf)
        self.min_points = int(min_points)
        self.device = device
        self.refine_lines = bool(refine_lines)
        self.refine_search_px = float(refine_search_px)
        self.refine_iters = int(refine_iters)
        if self.refine_lines:
            from ..pitch_template import dense_line_points
            self._dense = dense_line_points(1.0, length_m, width_m)
        # 关键点在图像中至少张成的横/纵跨度占比；不足则判定"只看到局部球场"，
        # 用聚集点硬拟合会外推出错，故返回失败（交由光流传递沿用宽视角标定）。
        self.min_spread_x = float(min_spread_x)
        self.min_spread_y = float(min_spread_y)

    def homography_for_frame(
        self, image: np.ndarray
    ) -> tuple[np.ndarray | None, float, int]:
        """检测球场关键点并求 homography。

        Returns:
            (H | None, reproj_rmse_m, n_points_used)；关键点不足 min_points 时返回 (None, inf, n)。
        """
        res = self.model.predict(image, verbose=False, device=self.device)[0]
        kp = res.keypoints
        if kp is None or kp.xy is None or len(kp.xy) == 0:
            return None, float("inf"), 0

        xy = kp.xy.cpu().numpy()      # (instances, 32, 2)
        conf = (
            kp.conf.cpu().numpy() if kp.conf is not None
            else np.ones(xy.shape[:2])
        )
        # 取最"完整"的一个实例（置信关键点最多）
        best = int(np.argmax((conf > self.min_kpt_conf).sum(axis=1)))
        pts = xy[best]                # (32, 2)
        c = conf[best]                # (32,)

        mask = (c > self.min_kpt_conf) & np.all(pts > 0, axis=1)
        if mask.sum() < self.min_points:
            return None, float("inf"), int(mask.sum())

        image_pts = pts[mask]
        pitch_pts = self.template[mask]

        # 空间分布检查：关键点只集中在局部（如仅拍到一侧禁区）→ 拒绝硬拟合
        h, w = image.shape[:2]
        spread_x = (image_pts[:, 0].max() - image_pts[:, 0].min()) / max(w, 1)
        spread_y = (image_pts[:, 1].max() - image_pts[:, 1].min()) / max(h, 1)
        if spread_x < self.min_spread_x or spread_y < self.min_spread_y:
            return None, float("inf"), int(mask.sum())
        try:
            H, rmse = compute_homography(image_pts, pitch_pts)
        except ValueError:
            return None, float("inf"), int(mask.sum())
        if self.refine_lines:  # 用真实白线把 homography 吸附精修
            from ..pitch_lines import refine_homography
            H, _ = refine_homography(H, image, self._dense,
                                     iters=self.refine_iters,
                                     search_px=self.refine_search_px)
        return H, rmse, int(mask.sum())
