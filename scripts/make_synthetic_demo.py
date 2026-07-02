"""生成合成 demo 输出（无需真实视频/权重），供看板与端到端验证。

产出 data/outputs/demo_001/{tracks.parquet, match.json, players.json,
events.json, run_manifest.json, annotated.mp4, heatmaps/}。

用法：
    uv run python scripts/make_synthetic_demo.py --match-id demo_001 --duration 60
"""

from __future__ import annotations

import argparse
from pathlib import Path

from soccercoach.config import load_config
from soccercoach.contracts import EventsDoc, VideoMeta
from soccercoach.manifest import ManifestBuilder
from soccercoach.metrics import MetricsConfig
from soccercoach.pipeline.build_json import (
    build_match_meta,
    build_players_doc,
    write_outputs,
)
from soccercoach.render import render_annotated_video
from soccercoach.synth import generate_match_tracks

ATTACK_MAP = {"A": "+x", "B": "-x"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-id", default="demo_001")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-video", action="store_true", help="跳过合成标注视频渲染")
    args = ap.parse_args()

    demo_cfg = load_config("demo")
    metrics_cfg = MetricsConfig.from_dict(demo_cfg.get("metrics", {}))
    out_dir = Path(demo_cfg["output"]["root"]) / args.match_id

    mb = ManifestBuilder(args.match_id, input_video="<synthetic>")
    mb.set_video_info(sha256=None, fps=args.fps, resolution=f"{args.width}x{args.height}")
    mb.set_config(demo_cfg)

    with mb.stage("synth_tracks"):
        tracks = generate_match_tracks(
            duration_s=args.duration, fps=args.fps,
            img_w=args.width, img_h=args.height, seed=args.seed,
        )

    with mb.stage("build_players"):
        players, heatmaps = build_players_doc(
            args.match_id, tracks, args.fps, metrics_cfg, ATTACK_MAP
        )

    video_meta = VideoMeta(
        path="<synthetic>", fps=args.fps, analysis_fps=args.fps,
        width=args.width, height=args.height,
        duration_s=args.duration, segment_start_s=0.0, segment_end_s=args.duration,
    )
    match = build_match_meta(args.match_id, video_meta, ATTACK_MAP,
                             pipeline_version=demo_cfg["pipeline_version"])
    events = EventsDoc(match_id=args.match_id)

    with mb.stage("write_outputs"):
        write_outputs(out_dir, match, players, events, tracks, heatmaps,
                      write_heatmaps=demo_cfg["output"]["write_heatmaps"])

    if not args.no_video and demo_cfg["output"]["write_annotated_video"]:
        with mb.stage("render_video"):
            render_annotated_video(
                tracks, out_dir / "annotated.mp4",
                img_w=args.width, img_h=args.height, fps=args.fps,
            )

    manifest = mb.build()
    (out_dir / "run_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    print(f"[done] 合成 demo 已写入 {out_dir}")
    print(f"       球员数={len(players.players)}  片段时长={args.duration}s")


if __name__ == "__main__":
    main()
