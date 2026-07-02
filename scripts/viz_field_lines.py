"""诊断可视化：仅用「绿茵场区域 + 边界」与「场内白线」检测，输出叠加视频。

不做 homography / 追踪 / 球员分析，只展示颜色分割看到的东西：
  - 绿色球场区域（淡绿半透明叠加）
  - 球场边界（最大绿色轮廓，青色粗线）
  - 场内白线（细长线状结构，红色）
用于直观评估白线检测是否可用。

    uv run --extra cv python scripts/viz_field_lines.py \
        --video data/raw/sample_bra_jpn_pano.mp4 --start-s 0 --end-s 15 --target-fps 15
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from soccercoach.pipeline.m1_preprocess import effective_fps, iter_frames, probe_video
from soccercoach.pitch_lines import field_boundary, green_field_mask, white_line_mask
from soccercoach.render import _h264_writer, _text, _write_bgr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/raw/sample_bra_jpn_pano.mp4")
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--end-s", type=float, default=15.0)
    ap.add_argument("--target-fps", type=float, default=15.0)
    ap.add_argument("--out", default="data/outputs/field_lines_viz.mp4")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    eff = effective_fps(probe_video(args.video).fps, args.target_fps)
    writer = _h264_writer(args.out, eff)

    for _, frame in iter_frames(args.video, args.start_s, args.end_s, args.target_fps):
        green = green_field_mask(frame)
        white = white_line_mask(frame)
        viz = frame.copy()
        # 绿场区域：淡绿半透明
        tint = viz.copy()
        tint[green > 0] = (0, 200, 0)
        viz = cv2.addWeighted(viz, 0.75, tint, 0.25, 0)
        # 球场边界：青色粗线
        c = field_boundary(green)
        if c is not None:
            cv2.drawContours(viz, [c], -1, (255, 255, 0), 3)
        # 场内白线：红色
        viz[white > 0] = (0, 0, 255)
        _text(viz, "green=field  cyan=boundary  red=white lines (in field)",
              (14, 28), (255, 255, 255), 0.6, 2)
        _write_bgr(writer, viz)

    writer.close()
    print(f"[done] {args.out}")


if __name__ == "__main__":
    main()
