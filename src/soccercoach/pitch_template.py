"""roboflow SoccerPitchConfiguration 的 32 关键点模板。

来源：github.com/roboflow/sports soccer.py（角原点，单位 cm，length(x)=12000, width(y)=7000）。
下方顶点顺序与 YOLOv8-pose 球场关键点模型的输出索引一一对应（index 0..31 = 顶点 1..32）。
`roboflow_template_fifa` 把它按比例映射到 FIFA 105x68、中心原点、米。
"""

from __future__ import annotations

import numpy as np

_ROBOFLOW_LEN_CM = 12000.0
_ROBOFLOW_WID_CM = 7000.0

# 32 顶点（cm），顺序即模型关键点索引顺序
_ROBOFLOW_VERTICES_CM: list[tuple[float, float]] = [
    (0, 0), (0, 1450), (0, 2584), (0, 4416), (0, 5550), (0, 7000),
    (550, 2584), (550, 4416), (1100, 3500),
    (2015, 1450), (2015, 2584), (2015, 4416), (2015, 5550),
    (6000, 0), (6000, 2585), (6000, 4415), (6000, 7000),
    (9985, 1450), (9985, 2584), (9985, 4416), (9985, 5550),
    (10900, 3500), (11450, 2584), (11450, 4416),
    (12000, 0), (12000, 1450), (12000, 2584), (12000, 4416),
    (12000, 5550), (12000, 7000),
    (5085, 3500), (6915, 3500),
]

NUM_KEYPOINTS = len(_ROBOFLOW_VERTICES_CM)  # 32

# 球场线（顶点对，0-indexed，源自 roboflow SoccerPitchConfiguration.edges）：
# 边界、两侧禁区/球门区、半场线、连接线等。中心圆另按半径采样绘制。
EDGES: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (6, 7),
    (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20), (22, 23),
    (24, 25), (25, 26), (26, 27), (27, 28), (28, 29),
    (0, 13), (1, 9), (2, 6), (3, 7), (4, 12), (5, 16),
    (13, 24), (17, 25), (22, 26), (23, 27), (20, 28), (16, 29),
]
CENTER_CIRCLE_RADIUS_M = 9.15
PENALTY_SPOT_FROM_GOAL_M = 11.0   # 罚球点距球门线
PENALTY_BOX_FROM_GOAL_M = 16.5    # 罚球区(大禁区)线距球门线


def penalty_arc_points(length_m: float = 105.0, n: int = 41) -> list[np.ndarray]:
    """两侧罚球弧("D")采样点，中心原点、米。roboflow 32 点模板不含此弧，需单独构造。

    弧是以罚球点为心、半径 = 中圈半径(9.15m)的圆，只取罚球区线之外（朝场中）的那段。
    返回 [左弧(n,2), 右弧(n,2)]。
    """
    half = length_m / 2.0
    r = CENTER_CIRCLE_RADIUS_M
    arcs: list[np.ndarray] = []
    for sign in (-1.0, 1.0):                       # -1=左, +1=右
        spot_x = sign * (half - PENALTY_SPOT_FROM_GOAL_M)
        box_x = sign * (half - PENALTY_BOX_FROM_GOAL_M)
        a = float(np.arccos(np.clip((box_x - spot_x) / r, -1.0, 1.0)))
        th = np.linspace(-a, a, n) if sign < 0 else np.linspace(a, 2 * np.pi - a, n)
        arcs.append(np.column_stack([spot_x + r * np.cos(th), r * np.sin(th)]))
    return arcs


def roboflow_template_fifa(length_m: float = 105.0, width_m: float = 68.0) -> np.ndarray:
    """返回 (32, 2) 关键点模板，中心原点、米，按比例缩放到给定 FIFA 尺寸。"""
    v = np.array(_ROBOFLOW_VERTICES_CM, dtype=np.float64)
    fx = v[:, 0] / _ROBOFLOW_LEN_CM
    fy = v[:, 1] / _ROBOFLOW_WID_CM
    x = (fx - 0.5) * length_m
    y = (fy - 0.5) * width_m
    return np.column_stack([x, y])


def dense_line_points(spacing_m: float = 1.0, length_m: float = 105.0,
                      width_m: float = 68.0) -> np.ndarray:
    """沿球场线（模板边 + 中心圆）密采样点，中心原点、米。用于线对齐（ICP）精修。"""
    tpl = roboflow_template_fifa(length_m, width_m)
    pts: list[np.ndarray] = []
    for a, b in EDGES:
        p0, p1 = tpl[a], tpl[b]
        n = max(2, int(np.hypot(*(p1 - p0)) / spacing_m))
        t = np.linspace(0, 1, n)[:, None]
        pts.append(p0 * (1 - t) + p1 * t)
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    pts.append(np.column_stack([CENTER_CIRCLE_RADIUS_M * np.cos(t),
                                CENTER_CIRCLE_RADIUS_M * np.sin(t)]))
    pts.extend(penalty_arc_points(length_m))       # 补上两侧罚球弧
    return np.unique(np.round(np.concatenate(pts), 2), axis=0)
