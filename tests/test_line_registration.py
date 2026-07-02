"""线对齐 homography 精修的合成测试。

构造已知 homography → 渲染球场白线图 → 用带偏移的 H 作初值 → 精修应把残差显著拉低。
"""

from __future__ import annotations

import cv2
import numpy as np

from soccercoach.line_registration import refine_homography_lines
from soccercoach.pitch_template import CENTER_CIRCLE_RADIUS_M, EDGES, roboflow_template_fifa

W, H = 960, 540
TPL = roboflow_template_fifa()


def _true_g() -> np.ndarray:
    """一个把 105x68 中心原点球场投到画面内的 pitch->image 单应（俯仰透视）。"""
    src = np.array([[-52.5, -34], [52.5, -34], [52.5, 34], [-52.5, 34]], np.float32)
    dst = np.array([[120, 380], [840, 380], [700, 150], [260, 150]], np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def _render_white(g: np.ndarray) -> np.ndarray:
    """按 g 把模板线 + 中圈画成白线图（uint8 0/255），供检测/精修使用。"""
    img = np.zeros((H, W), np.uint8)

    def px(p):
        q = g @ np.array([p[0], p[1], 1.0])
        return int(q[0] / q[2]), int(q[1] / q[2])

    for a, b in EDGES:
        cv2.line(img, px(TPL[a]), px(TPL[b]), 255, 3, cv2.LINE_AA)
    t = np.linspace(0, 2 * np.pi, 90)
    circ = np.column_stack([CENTER_CIRCLE_RADIUS_M * np.cos(t),
                            CENTER_CIRCLE_RADIUS_M * np.sin(t)])
    for p, q in zip(circ[:-1], circ[1:], strict=False):
        cv2.line(img, px(p), px(q), 255, 3, cv2.LINE_AA)
    return img


def _to_bgr_on_green(white: np.ndarray) -> np.ndarray:
    """把白线放到绿底 BGR 上，使 green_field_mask/white_line_mask 能正常工作。"""
    bgr = np.zeros((H, W, 3), np.uint8)
    bgr[:] = (40, 140, 40)                 # 绿场 (BGR)
    bgr[white > 0] = (250, 250, 250)       # 白线
    return bgr


def _center_disp(g_a: np.ndarray, g_b: np.ndarray) -> float:
    """两单应把球场中心投到图像的像素位移。"""
    def px(g):
        q = g @ np.array([0.0, 0.0, 1.0])
        return q[:2] / q[2]
    return float(np.hypot(*(px(g_a) - px(g_b))))


def test_line_refine_reduces_offset_when_init_shifted():
    g_true = _true_g()
    bgr = _to_bgr_on_green(_render_white(g_true))

    shift = np.array([[1, 0, 18.0], [0, 1, 10.0], [0, 0, 1]])  # 图像平移 ~一个线间距
    g_init = shift @ g_true
    h_init = np.linalg.inv(g_init)

    h_ref, resid, ok = refine_homography_lines(h_init, bgr)
    assert ok, "精修应被接受"

    g_ref = np.linalg.inv(h_ref)
    d_before = _center_disp(g_init, g_true)
    d_after = _center_disp(g_ref, g_true)
    assert d_after < 0.5 * d_before, f"应把偏移拉近: {d_before:.1f} -> {d_after:.1f}px"


def test_line_refine_rejects_when_no_lines():
    bgr = np.zeros((H, W, 3), np.uint8)
    bgr[:] = (40, 140, 40)  # 纯绿无白线
    h = np.linalg.inv(_true_g())
    h_out, _, ok = refine_homography_lines(h, bgr)
    assert not ok
    assert np.allclose(h_out, h)
