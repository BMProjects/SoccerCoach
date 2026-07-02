"""真实视频离线批处理 CLI（需 [cv] 依赖）。核心逻辑见 soccercoach.pipeline.runner。

进度/结果写入 data/outputs/.jobs/<match_id>.json，供看板后台任务轮询（切页不中断）。

    uv run --extra cv python scripts/run_pipeline.py \
        --video data/raw/sample_bra_jpn_pano.mp4 --match-id sample_bra_jpn
    # 可选：--start-s 30 --end-s 50 --target-fps 15 --calibration <manual.json>
"""

from __future__ import annotations

import argparse

from soccercoach import jobs
from soccercoach.pipeline.runner import run_video_pipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--match-id", default="demo_001")
    ap.add_argument("--start-s", type=float, default=None)
    ap.add_argument("--end-s", type=float, default=None)
    ap.add_argument("--target-fps", type=float, default=None)
    ap.add_argument("--calibration", help="manual_calibration.json（仅 manual 模式需要）")
    args = ap.parse_args()

    def show(label: str, frac: float) -> None:
        print(f"[{frac*100:5.1f}%] {label}", flush=True)
        jobs.write_status(args.match_id, state="running", label=label, frac=frac)

    jobs.write_status(args.match_id, state="running", label="启动中", frac=0.0)
    try:
        summary = run_video_pipeline(
            args.video, args.match_id, start_s=args.start_s, end_s=args.end_s,
            target_fps=args.target_fps, calibration_file=args.calibration, progress=show)
        jobs.write_status(args.match_id, state="done", label="完成", frac=1.0,
                          n_players=summary["n_players"], n_tracks=summary["n_tracks"],
                          calib_rmse=summary["calib_rmse"])
        print(f"[done] {summary['match_id']} -> {summary['out_dir']}  "
              f"球员={summary['n_players']} track={summary['n_tracks']}")
    except Exception as e:  # noqa: BLE001
        jobs.write_status(args.match_id, state="error", label=str(e), frac=0.0)
        raise


if __name__ == "__main__":
    main()
