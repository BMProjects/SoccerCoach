"""Visualization: heatmap PNGs and annotated video (browser-playable H.264).

Overlay text is ASCII drawn with cv2.putText. The tactical minimap is drawn live
with mplsoccer in the web app (see app/app.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Team colors (BGR, for cv2 circles/lines)
TEAM_COLORS_BGR = {
    "A": (60, 60, 220),     # red
    "B": (220, 120, 40),    # blue
    "ball": (0, 255, 255),  # yellow
}
# Movement-state labels (from metrics, Chinese) -> ASCII for burning into video
STATE_EN = {"走": "WALK", "慢跑": "JOG", "跑动": "RUN", "高强度": "HI", "冲刺": "SPRINT"}


def _text(img, s: str, org, color, scale=0.5, thick=1):
    import cv2
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _h264_writer(path, fps: float):
    import imageio.v2 as imageio
    return imageio.get_writer(
        str(path), fps=fps, codec="libx264", macro_block_size=1,
        ffmpeg_params=["-pix_fmt", "yuv420p"])


def _write_bgr(writer, bgr):
    writer.append_data(bgr[:, :, ::-1])  # BGR->RGB for imageio


def save_heatmap(heatmap: np.ndarray, path: str | Path, pitch_length: float = 105.0,
                 pitch_width: float = 68.0) -> None:
    """把 (y, x) 热图渲染到球场底图并存 PNG。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mplsoccer import Pitch

    pitch = Pitch(pitch_type="custom", pitch_length=pitch_length,
                  pitch_width=pitch_width, line_color="#666666")
    fig, ax = pitch.draw(figsize=(6, 4))
    ax.imshow(heatmap, extent=[0, pitch_length, 0, pitch_width],
              origin="lower", cmap="hot", alpha=0.75, aspect="auto")
    fig.savefig(path, dpi=100, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def render_annotated_video(tracks, out_path, img_w, img_h, fps, frames_dir=None) -> None:
    """Synthetic-demo annotated video (green field or real frames): dots + id + team color."""
    import cv2

    writer = _h264_writer(out_path, fps)
    for fid in sorted(tracks["frame"].unique()):
        if frames_dir is not None:
            img = cv2.imread(str(Path(frames_dir) / f"{int(fid):06d}.jpg"))
            if img is None:
                img = _green_frame(img_w, img_h)
        else:
            img = _green_frame(img_w, img_h)
        for _, r in tracks[tracks["frame"] == fid].iterrows():
            color = TEAM_COLORS_BGR.get(str(r["team"]), (200, 200, 200))
            x, y = int(r["x_img"]), int(r["y_img"])
            cv2.circle(img, (x, y), 8, color, -1)
            cv2.circle(img, (x, y), 8, (255, 255, 255), 1)
            _text(img, str(int(r["track_id"])), (x + 9, y - 9), (255, 255, 255))
        _write_bgr(writer, img)
    writer.close()


def render_annotated_over_video(
    video_path: str | Path,
    start_s: float,
    end_s: float | None,
    target_fps: float | None,
    tracks,
    out_path: str | Path,
    calibration=None,
    show_pitch_lines: bool = True,
) -> None:
    """Overlay detections on real frames (H.264): player foot dot + IDxx(+GK) + team color
    + speed + movement state + **pitch-anchored last-1s trail** (camera-motion compensated).

    Trails use historical *pitch coordinates* back-projected via the current-frame homography,
    so they stick to the (static) ground regardless of camera pan (needs `calibration`;
    falls back to pixel trail otherwise).
    """
    import cv2

    from .geometry import apply_homography
    from .pipeline.m1_preprocess import effective_fps, iter_frames, probe_video

    probe = probe_video(video_path)
    eff = effective_fps(probe.fps, target_fps)
    trail_len = max(1, int(round(eff)))  # 近 1 秒
    has_speed = "speed_kmh" in tracks.columns
    has_state = "state" in tracks.columns

    writer = _h264_writer(out_path, eff)
    by_frame = {f: g for f, g in tracks.groupby("frame")}
    by_track = {t: g.sort_values("frame") for t, g in tracks.groupby("track_id")}

    def draw_trail(img, tid, f0, color):
        g = by_track.get(tid)
        if g is None:
            return
        seg = g[(g["frame"] <= f0) & (g["frame"] >= f0 - trail_len)]
        if len(seg) < 2:
            return
        if calibration is not None:  # 球场坐标 -> 当前帧图像，得到"贴地"轨迹
            try:
                H, _ = calibration.homography_at(int(f0))
                pts = apply_homography(np.linalg.inv(H),
                                       seg[["x_pitch", "y_pitch"]].to_numpy())
            except Exception:
                pts = seg[["x_img", "y_img"]].to_numpy()
        else:
            pts = seg[["x_img", "y_img"]].to_numpy()
        pts = pts.astype(np.int32)
        for a, b in zip(pts[:-1], pts[1:], strict=False):
            cv2.line(img, tuple(a), tuple(b), color, 2, cv2.LINE_AA)

    draw_pitch = show_pitch_lines and calibration is not None
    for out_idx, frame in iter_frames(video_path, start_s, end_s, target_fps):
        if draw_pitch:
            _draw_pitch_lines(frame, calibration, out_idx)
        g = by_frame.get(out_idx)
        if g is not None:
            for _, r in g.iterrows():
                x, y = int(r["x_img"]), int(r["y_img"])
                if str(r["team"]) == "ball":  # ball: own marker + speed + trail
                    draw_trail(frame, -1, out_idx, (0, 255, 255))
                    cv2.circle(frame, (x, y), 6, (0, 255, 255), -1)
                    cv2.circle(frame, (x, y), 6, (0, 0, 0), 1)
                    lbl = "BALL" + (f" {r['speed_kmh']:.0f}km/h" if has_speed else "")
                    _text(frame, lbl, (x + 8, y - 8), (0, 255, 255), 0.5, 2)
                    continue
                bgr = TEAM_COLORS_BGR.get(str(r["team"]), (200, 200, 200))
                draw_trail(frame, int(r["track_id"]), out_idx, bgr)
                cv2.circle(frame, (x, y), 8, bgr, -1)
                cv2.circle(frame, (x, y), 8, (255, 255, 255), 1)
                tag = f"ID{int(r['track_id'])}"  # tracking id, not jersey number
                if str(r.get("role")) == "goalkeeper":
                    tag += " GK"
                _text(frame, tag, (x + 9, y - 10), (255, 255, 255), 0.5)
                if has_speed:
                    sub = f"{r['speed_kmh']:.0f}km/h"
                    if has_state and r["state"]:
                        sub += f" {STATE_EN.get(r['state'], r['state'])}"
                    _text(frame, sub, (x + 9, y + 6), (30, 255, 30), 0.42)
        _draw_hud(frame, has_speed)
        _write_bgr(writer, frame)
    writer.close()


def _draw_pitch_lines(img, calibration, frame_idx: int):
    """把系统识别的球场线（模板边 + 中心圆）经当前帧 homography 反投影叠加到画面。"""
    import cv2

    from .geometry import apply_homography
    from .pitch_template import CENTER_CIRCLE_RADIUS_M, EDGES, roboflow_template_fifa

    try:
        H, _ = calibration.homography_at(int(frame_idx))
        Hinv = np.linalg.inv(H)
    except Exception:
        return
    tpl = roboflow_template_fifa()  # (32,2) 球场坐标（米）
    pts = apply_homography(Hinv, tpl)  # -> 图像
    color = (0, 220, 255)  # 黄色球场线
    h, w = img.shape[:2]
    rect = (0, 0, w, h)

    def seg(p1, p2):
        # 只画落在画面内的线段（clipLine 求交），不向画面外外推
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
            return
        if max(abs(p1[0]), abs(p1[1]), abs(p2[0]), abs(p2[1])) > 1e5:
            return
        ok, a, b = cv2.clipLine(rect, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])))
        if ok:
            cv2.line(img, a, b, color, 2, cv2.LINE_AA)

    for a, b in EDGES:
        seg(pts[a], pts[b])
    # 中心圆（球场中心 (0,0)，半径 9.15m 采样）
    t = np.linspace(0, 2 * np.pi, 48)
    circle = np.column_stack([CENTER_CIRCLE_RADIUS_M * np.cos(t),
                              CENTER_CIRCLE_RADIUS_M * np.sin(t)])
    cpts = apply_homography(Hinv, circle)
    for a, b in zip(cpts[:-1], cpts[1:], strict=False):
        seg(a, b)


def _draw_hud(img, has_speed: bool):
    import cv2
    lines = ["Red=TeamA  Blue=TeamB  Yellow=ball  #=track ID (not jersey)  yellow lines=pitch"]
    if has_speed:
        lines.append("green=speed/state   colored line=last-1s ground trail")
    h = img.shape[0]
    y0 = h - 20 * len(lines) - 10
    cv2.rectangle(img, (8, y0 - 6), (760, y0 + 20 * len(lines)), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        _text(img, t, (14, y0 + 12 + i * 20), (255, 255, 255), 0.45)


def _green_frame(w: int, h: int):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (60, 130, 60)
    return img
