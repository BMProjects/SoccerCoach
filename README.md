# ⚽ SoccerCoach

**Turn a standard match video into scout-ready player analytics.** SoccerCoach runs an
offline computer-vision pipeline over broadcast/tactical footage and produces per-player
motion metrics, top-down tactical positions, and explainable player profiles — every number
traceable back to the video. It is a **decision-support tool for scouts and coaches, not an
automated judgement system.**

![SoccerCoach demo](docs/images/demo.webp)

*Annotated output: each player's team (red = A / blue = B), tracking ID, live speed &
movement state, pitch-anchored last-second trail, the ball, and the system's recognized
pitch lines (yellow) — so localization can be visually verified.*

> Design language note: the code comments and the web UI are in Chinese; this README and the
> data contracts/APIs are in English. Full design notes (Chinese): [`docs/项目规划与架构设计.md`](docs/项目规划与架构设计.md).

---

## Highlights

- **Video → structured data → web dashboard**, fully offline and reproducible.
- **Detection & tracking**: YOLO26 football detector (player / goalkeeper / referee / ball)
  + BoT-SORT with camera-motion compensation (GMC) and ReID.
- **Pitch calibration**: YOLOv8-pose 32-keypoint model → per-frame homography, robustified
  with RANSAC + spatial-spread rejection + **sparse-optical-flow propagation** for big camera
  moves + **white-line detection & ICP refinement** (snaps model lines onto the real pitch
  lines, guarded against over-fit); on-screen pitch lines are drawn to verify it.
- **Temporal trajectory optimization**: constant-velocity **Kalman + RTS bidirectional
  smoother** for players and ball (uses past *and* future frames offline) → stable positions
  and realistic speeds.
- **Metrics & profiles**: distance, top/avg speed, sprints, high-intensity runs, heatmaps;
  transparent, per-role, explainable ratings (no black-box score).
- **Honesty first**: split confidence fields, a `metric_reliability` per player, and clear
  disclaimers — broadcast single-camera estimates are ~10–15% off at the far side.
- **Human-in-the-loop**: merge fragmented tracks, fix team, drop false detections → metrics
  are recomputed.
- **Gradio web app** (LAN-accessible) + reproducible CLI.

---

## Architecture

```
match video (.mp4/.mkv)
      │
      ▼  offline batch pipeline  (soccercoach.pipeline.runner)
┌──────────────────────────────────────────────────────────────────────┐
│ M1 preflight (resolution/fps/duration gate, segment + fps subsample)   │
│ M2 detect     YOLO26 football  (player/GK/referee/ball)                 │
│ M3 track      BoT-SORT (GMC camera-motion comp. + ReID)  [players+GK]   │
│ M4 team       jersey-color clustering (A/B)                             │
│ M5 calibrate  YOLOv8-pose pitch keypoints → homography                  │
│               (RANSAC + spread-check + optical-flow propagation)        │
│ ball          separate high-res detector (or TrackNet) + trajectory     │
│ map → pitch-range filter → fragment merge → Kalman/RTS smoothing        │
│ metrics + per-role transparent scoring                                  │
└──────────────────────────────────────────────────────────────────────┘
      │  writes  data/outputs/<match_id>/
      ▼
 match.json · players.json · events.json · tracks.parquet · run_manifest.json
 heatmaps/*.png · annotated.mp4   (front-end's single source of truth)
      │
      ▼
 Gradio web app (app/app.py):  Analysis Center · Corrections · New Analysis
```

**Coordinate contract**: pitch origin at center, meters; speed in km/h; `analysis_fps` is the
effective frame rate after integer subsampling. Pydantic models in
[`src/soccercoach/contracts.py`](src/soccercoach/contracts.py); JSON Schemas in `schemas/`.

Module map:

| Area | Module |
|---|---|
| Data contracts | `soccercoach/contracts.py` |
| Pitch geometry / calibration | `pitch.py`, `geometry.py`, `calibration.py`, `pitch_template.py`, `pitch_lines.py`, `pipeline/m5_auto.py` |
| Metrics / scoring / trajectory | `metrics.py`, `scoring.py`, `trajectory.py`, `track_merge.py`, `calibration_smooth.py` |
| Pipeline | `pipeline/{m1_preprocess,m2_detect,m3_track,m4_team,m5_pitch,tracknet,build_json,runner}.py` |
| Rendering | `render.py` |
| Corrections (HITL) | `corrections.py` |
| Web app | `app/app.py` |

---

## Project plan & status

| Stage | Item | Status |
|---|---|---|
| P1 | Detect → track → team → pitch calibration → minimap | ✅ Done |
| P1 | Physical metrics (distance/speed/sprints/heatmap) | ✅ Done |
| P1 | Per-role transparent scoring + split confidence | ✅ Done |
| P1 | Gradio dashboard + annotated video + data contracts | ✅ Done |
| P2 | BoT-SORT (GMC + ReID), fragment merge, keypoint temporal smoothing | ✅ Done |
| P2 | Football-specific ReID (OSNet) integration | ✅ Done (marginal gain — resolution-bound) |
| P2 | Camera-motion homography propagation (optical flow) | ✅ Done |
| P2 | Kalman/RTS trajectory optimization (players + ball) | ✅ Done |
| P2 | Ball detection: high-res + trajectory filter; TrackNet backend | ✅ Done (weights manual) |
| P2 | Human-in-the-loop ID correction + rebuild | ✅ Done |
| P2 | **Pitch line registration to standard template** | ⚠️ **Main open obstacle** (see below) |
| P3 | Whole-match batch processing (auto-segment) | ⏳ Planned |
| P3 | Event detection & timeline (pass/shot/tackle) | ⏳ Planned |
| P3 | Multi-match aggregated player profiles | ⏳ Planned |
| P3 | PDF/HTML scout report export | ⏳ Planned |
| P3 | Youth: maturity (PHV) modeling & compliance | ⏳ Planned |

---

## Install & configure

Requires Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/). A CUDA GPU is recommended for
the CV pipeline.

```bash
# 1) Core (geometry / metrics / contracts / web-app data — no heavy CV stack)
uv sync

# 2) Extras: cv = torch/ultralytics/supervision/onnxruntime; app = gradio; dev = pytest/ruff
uv sync --extra cv --extra app --extra dev
```

### Model weights (download manually — not in the repo)

```bash
mkdir -p weights
# Football detector (YOLO26n; classes: ball/goalkeeper/player/referee)
curl -L -o weights/football_yolo26n.pt \
  https://huggingface.co/asahwells/yolo26n-football-detection/resolve/main/weights/best.pt
# Pitch keypoint model (YOLOv8x-pose, roboflow-compatible 32 keypoints)  ~140 MB
curl -L -o weights/pitch_kpts_yolov8x_pose.pt \
  https://huggingface.co/hanspeterlyngsoeraaschoujensen/yolov8x-pose-pitch-keypoint-detector/resolve/main/weights/best.pt
# (Optional) TrackNet ball backend: download a TrackNetV3 checkpoint to weights/tracknet_ball.pt
#   architecture: github.com/qaz812345/TrackNetV3 ; set detector.ball_backend: tracknet
```

Paths and thresholds live in `configs/{demo,pitch,model}.yaml`.

### Run

```bash
# Web app (LAN-accessible on 0.0.0.0:7860; needs --extra cv to run analysis in-app)
uv run --extra app --extra cv python app/app.py

# CLI on a real video (writes data/outputs/<match_id>/)
uv run --extra cv python scripts/run_pipeline.py \
    --video data/raw/your_clip.mp4 --match-id my_match --start-s 0 --end-s 20 --target-fps 15

# Synthetic demo (no video/weights needed — good for a first look)
uv run python scripts/make_synthetic_demo.py --match-id demo_001

# Tests
uv run --extra dev pytest            # core (CV tests auto-skip without torch)
uv run --extra cv --extra dev pytest # full (incl. TrackNet forward pass)
```

For long/full matches: import into the app, pick a **time window + analysis fps** (don't run
the whole match at once), and use the pitch-keypoint detectability to locate stable tactical
segments.

---

## Honest limitations

### ⚠️ Main open obstacle: pitch line registration

Accurate metrics depend on the homography that maps the broadcast frame to a standard pitch.
The keypoint model gives a usable homography but with a residual (~1 m, varying with camera
motion). We tried to snap it onto the objectively-detected white lines — the **white-line
detection itself works well**, but the **matching to the standard template does not decisively
improve accuracy**. Attempts (all implemented, all regression-safe, none decisive):

1. **Point ICP** (template → nearest white via distance-transform): snaps to the wrong
   neighbouring line when the init is off by ~a line spacing (local minimum). Disabled by default.
2. **Line-correspondence DLT + center circle**: only 26/75 frames accepted; circle detection
   contaminated by the halfway line.
3. **ICP of detected centerline → template nearest-neighbour**: 65/75 accepted, median
   nearest-neighbour 15.7 → 8.9 px; good on typical frames, off on wide midfield shots.
4. **Three-part local matching + re-assembly** (goal-end / center / goal-end): 16.7 → 9.8 px.
5. **Dropping the off-screen near touchline** from matching: 9.8 → 9.1 px — marginal.

**Root cause (honest):** on wide midfield shots the only strong cues are the far touchline +
halfway line; the near touchline is off-screen, goal ends are out of frame, and center-circle
arc points are a small minority. The vertical scale along the halfway line is therefore weakly
observable — a **single-frame geometric observability problem**, not an algorithm bug, so every
single-frame method is capped by it. The intended fix is **multi-frame temporal fusion** (the
pitch is rigid; jointly estimate a consistent homography sequence), possibly with lens-distortion
modelling. See `docs/项目规划与架构设计.md` §15.19 and `src/soccercoach/line_registration.py`.

### Other limitations

- Estimates, not GPS-grade measurement: ~10–15% error at the far side / during fast camera
  moves. Every player carries a `metric_reliability` and the UI flags low-confidence ones.
- Ratings are **relative within a match** and explainable — **not** a transfer value, and not
  a selection/de-selection verdict.
- IDs are **tracking IDs, not jersey numbers** (jersey OCR is unreliable at broadcast scale).
- A single match ≠ long-term potential (needs multi-match, opponent strength, age, maturity).
- Broadcast MOT still fragments tracks; higher resolution / tactical cameras and the HITL
  correction step mitigate it.

---

## Acknowledgements & references

Built on excellent open work:

- **Ultralytics YOLO / YOLO26** — detection & BoT-SORT tracking (`ultralytics`).
- **Roboflow `sports`** — soccer pitch configuration & analysis patterns.
- **Football detector**: `asahwells/yolo26n-football-detection` (Hugging Face).
- **Pitch keypoints**: `hanspeterlyngsoeraaschoujensen/yolov8x-pose-pitch-keypoint-detector`
  (and `asahwells/yolo26n-pitch-keypoint-detection`).
- **Football ReID**: `rudrasinghm/football-osnet-reid`; **OSNet** (torchreid, Zhou et al.).
- **TrackNetV3** — multi-frame small-ball detector (`qaz812345/TrackNetV3`, Sun et al.).
- **mplsoccer** — pitch/heatmap visualization. **Gradio** — web UI.
- **socceraction / kloppy / SoccerNet** — soccer analytics standards & benchmarks that
  informed the design (VAEP/xT/EPV, GSR, calibration).

Sample footage used for development: an MLS clip (`QimingLi/video_human_select_Soccer`) and a
1080p FIFA World Cup match clip (Brazil vs Japan) provided locally.

Model weights follow their respective upstream licenses. This repository's code is provided
as-is for research and demonstration; add a license of your choice before distribution.
