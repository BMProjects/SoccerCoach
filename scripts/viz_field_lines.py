"""诊断可视化：绿茵场区域+直线边界、场内白线检测，并与标准球场标线匹配后叠加。

不做球员分析，只展示：
  - 绿色球场区域（淡绿半透明）
  - 球场边界（凸包直线拟合，青色）
  - 场内白色长线/曲线检测（红色）
  - 关键点模型给出的标准标线（橙色，含定位偏差）
  - 线对齐精修后的标准标线（品红）——把橙色拉到检测白线上

    uv run --extra cv python scripts/viz_field_lines.py \
        --video data/raw/sample_bra_jpn_pano.mp4 --start-s 0 --end-s 15 --target-fps 15
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from soccercoach.config import load_config
from soccercoach.geometry import apply_homography
from soccercoach.line_registration import refine_homography_icp
from soccercoach.pipeline.m1_preprocess import effective_fps, iter_frames, probe_video
from soccercoach.pipeline.m5_auto import PitchKeypointCalibrator
from soccercoach.pitch_lines import (
    field_boundary,
    green_field_mask,
    white_line_mask,
)
from soccercoach.pitch_template import (
    CENTER_CIRCLE_RADIUS_M,
    EDGES,
    penalty_arc_points,
    roboflow_template_fifa,
)
from soccercoach.render import _h264_writer, _text, _write_bgr

_TPL = roboflow_template_fifa()
_CIRCLE = np.column_stack([
    CENTER_CIRCLE_RADIUS_M * np.cos(np.linspace(0, 2 * np.pi, 60)),
    CENTER_CIRCLE_RADIUS_M * np.sin(np.linspace(0, 2 * np.pi, 60))])
_ARCS = penalty_arc_points()


def draw_template(img, h_img2pitch, color) -> None:
    """把标准球场模板（边 + 中心圆）经 H^-1 投影到图像并画出（clipLine 只画画面内）。"""
    try:
        g = np.linalg.inv(h_img2pitch)
    except np.linalg.LinAlgError:
        return
    h, w = img.shape[:2]
    rect = (0, 0, w, h)

    def seg(p1, p2):
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
            return
        if max(abs(p1[0]), abs(p1[1]), abs(p2[0]), abs(p2[1])) > 1e5:
            return
        ok, a, b = cv2.clipLine(rect, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])))
        if ok:
            cv2.line(img, a, b, color, 2, cv2.LINE_AA)

    def polyline(curve):
        cp = apply_homography(g, curve)
        for a, b in zip(cp[:-1], cp[1:], strict=False):
            seg(a, b)

    pts = apply_homography(g, _TPL)
    for a, b in EDGES:
        seg(pts[a], pts[b])
    polyline(_CIRCLE)
    for arc in _ARCS:
        polyline(arc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/raw/sample_bra_jpn_pano.mp4")
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--end-s", type=float, default=15.0)
    ap.add_argument("--target-fps", type=float, default=15.0)
    ap.add_argument("--out", default="data/outputs/field_lines_viz.mp4")
    ap.add_argument("--no-match", action="store_true", help="跳过标准标线匹配（仅检测）")
    ap.add_argument("--no-refine", action="store_true", help="不做线对齐精修（只画关键点模板）")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    eff = effective_fps(probe_video(args.video).fps, args.target_fps)
    writer = _h264_writer(args.out, eff)

    cal = None
    if not args.no_match:
        cc = load_config("model")["calibration"]
        cal = PitchKeypointCalibrator(cc["keypoint_weights"], min_kpt_conf=cc["min_kpt_conf"],
                                      min_points=cc["min_points"])

    for _, frame in iter_frames(args.video, args.start_s, args.end_s, args.target_fps):
        green = green_field_mask(frame)
        white = white_line_mask(frame)
        viz = frame.copy()
        tint = viz.copy()
        tint[green > 0] = (0, 200, 0)
        viz = cv2.addWeighted(viz, 0.75, tint, 0.25, 0)
        c = field_boundary(green)
        if c is not None:
            cv2.drawContours(viz, [c], -1, (255, 255, 0), 3)     # cyan boundary
        viz[white > 0] = (0, 0, 255)                              # red detected white lines
        if cal is not None:
            H, _, _ = cal.homography_for_frame(frame)
            if H is not None:
                draw_template(viz, H, (0, 165, 255))              # orange = keypoint model
                if not args.no_refine:
                    H2, _, ok = refine_homography_icp(H, frame)
                    if ok:
                        draw_template(viz, H2, (255, 0, 255))     # magenta = ICP-aligned
        _text(viz, "green=field  cyan=boundary  red=detected  orange=keypoint  magenta=aligned",
              (14, 28), (255, 255, 255), 0.6, 2)
        _write_bgr(writer, viz)

    writer.close()
    print(f"[done] {args.out}")


if __name__ == "__main__":
    main()
