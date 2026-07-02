"""SoccerCoach 看板（Gradio）——视频中心化的球探复盘。

三大板块（Tabs）：
  🏟️ 赛事分析中心：标注视频 + 时间轴联动 2D 小地图 + 概览 + 球员画像/双人对比
  🔧 校正与异常：异常锚点 + track 概览 + 合并/改队/剔除 + 重建
  ➕ 新建分析：导入视频（服务器文件/上传）+ 时间窗/帧率 + 实时进度

前端只读 data/outputs/，不引入 torch；CV 分析经 soccercoach.pipeline.runner（内部延迟导入）。

    uv run --extra app --extra cv python app/app.py      # 局域网 0.0.0.0:7860
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import gradio as gr
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, rcParams  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "data" / "outputs"
RAW = ROOT / "data" / "raw"
PITCH_L, PITCH_W = 105.0, 68.0
TEAM_COLOR = {"A": "#e23c3c", "B": "#2f7ff0", "ball": "#ffd400"}
VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov")
DIM_KEYS = ["movement", "attack_involvement", "defense_involvement", "space_value",
            "reliability"]
DIM_LABELS = ["Movement", "Attack", "Defense", "Space", "Reliability"]
ROLE_EN = {"player": "Player", "goalkeeper": "Goalkeeper", "generic": "Generic"}
DISCLAIMER = ("⚠️ Demo system: run/speed are single-camera estimates (not GPS-grade); "
              "ratings are transparent rule-based aids, not a sole basis for scouting/transfer.")

_font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(_font).exists():
    font_manager.fontManager.addfont(_font)
    rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=_font).get_name()]
    rcParams["axes.unicode_minus"] = False


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def list_matches() -> list[str]:
    if not OUTPUTS.exists():
        return []
    return sorted(d.name for d in OUTPUTS.iterdir()
                  if d.is_dir() and (d / "players.json").exists())


def load_match(mid: str):
    base = OUTPUTS / mid
    match = json.loads((base / "match.json").read_text(encoding="utf-8"))
    players = json.loads((base / "players.json").read_text(encoding="utf-8"))["players"]
    tracks = pd.read_parquet(base / "tracks.parquet")
    corr = base / "corrections.json"
    if corr.exists():
        from soccercoach.corrections import Corrections, apply_corrections
        tracks = apply_corrections(
            tracks, Corrections.model_validate_json(corr.read_text(encoding="utf-8")))
    return match, players, tracks


def analysis_fps(match: dict) -> float:
    return match["video"].get("analysis_fps") or match["video"]["fps"]


# --------------------------------------------------------------------------- #
# 绘图
# --------------------------------------------------------------------------- #
def fig_minimap(tracks: pd.DataFrame, frame: int):
    pitch = Pitch(pitch_type="custom", pitch_length=PITCH_L, pitch_width=PITCH_W,
                  line_color="#d0d0d0", pitch_color="#22712a")
    fig, ax = pitch.draw(figsize=(7, 4.6))
    sub = tracks[tracks["frame"] == frame]
    for team, g in sub.groupby("team"):
        pitch.scatter(g["x_pitch"] + PITCH_L / 2, g["y_pitch"] + PITCH_W / 2, ax=ax,
                      s=160, color=TEAM_COLOR.get(str(team), "#888"),
                      edgecolors="white", zorder=3)
        if str(team) == "ball":
            continue
        for _, r in g.iterrows():
            ax.text(r["x_pitch"] + PITCH_L / 2, r["y_pitch"] + PITCH_W / 2 + 1.4,
                    str(int(r["track_id"])), color="white", fontsize=7, ha="center")
    ax.set_title(f"Tactical top-down (frame {frame})   attack →", fontsize=11)
    return fig


def fig_radar(pa: dict, pb: dict | None):
    import numpy as np
    ang = np.linspace(0, 2 * np.pi, len(DIM_LABELS), endpoint=False).tolist()
    ang += ang[:1]
    fig = plt.figure(figsize=(4.6, 4.6))
    ax = plt.subplot(111, polar=True)
    for p, col in [(pa, "#e23c3c"), (pb, "#2f7ff0")]:
        if p is None:
            continue
        sd = (p.get("rating") or {}).get("score_by_dim", {})
        v = [sd.get(k) or 0 for k in DIM_KEYS]
        v += v[:1]
        ax.plot(ang, v, color=col, lw=2, label=f"ID{p['track_id']}")
        ax.fill(ang, v, color=col, alpha=0.2)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(DIM_LABELS, fontsize=10)
    ax.set_ylim(0, 100)
    if pb is not None:
        ax.legend(loc="upper right", bbox_to_anchor=(1.15, 1.1))
    return fig


def player_opts(players: list) -> list[str]:
    return [f"[Team {p['team']}] ID{p['track_id']} · {ROLE_EN.get(p.get('role_guess',''), '')}"
            for p in sorted(players, key=lambda p: (p["team"], p["track_id"]))]


def _find_player(players: list, label: str) -> dict | None:
    if not label:
        return None
    for p in players:
        if f"ID{p['track_id']}" in label and f"Team {p['team']}" in label:
            return p
    return None


def player_md(p: dict | None) -> str:
    if p is None:
        return ""
    ph = p["physical"]
    r = (p["confidence"].get("metric_reliability") or 0) * 100
    role = ROLE_EN.get(p.get("role_guess", ""), "")
    md = (f"**Team {p['team']} · ID{p['track_id']} · {role}**  \n"
          f"Distance **{ph.get('distance_m')} m** ｜ Top speed **{ph.get('top_speed_kmh')} km/h**"
          f"  \nSprints **{ph.get('sprints')}** ｜ HI runs **{ph.get('high_intensity_runs')}**"
          f" ｜ Reliability **{r:.0f}%**")
    if r < 35:
        md += "  \n⚠️ Mostly near camera edge / far side; metrics are fitted — use with caution."
    return md


# --------------------------------------------------------------------------- #
# 事件回调
# --------------------------------------------------------------------------- #
def on_select_match(mid: str):
    if not mid:
        return (None, "", gr.update(maximum=1, value=0), None,
                gr.update(choices=[], value=None), gr.update(choices=[], value=None))
    match, players, tracks = load_match(mid)
    fps = analysis_fps(match)
    max_f = int(tracks["frame"].max())
    v = match["video"]
    rel = [p["confidence"].get("metric_reliability") for p in players
           if p["confidence"].get("metric_reliability") is not None]
    avg = sum(rel) / len(rel) if rel else 0
    kpi = (f"### 📊 {mid}\n"
           f"- Players **{len(players)}** ｜ Track fragments **{tracks['track_id'].nunique()}** ｜ "
           f"Analyzed **{max_f/fps:.0f}s**\n"
           f"- Metric reliability **{avg*100:.0f}%** ｜ Resolution {v['width']}×{v['height']} ｜ "
           f"fps {fps:.0f}\n\n{DISCLAIMER}")
    vp = OUTPUTS / mid / "annotated.mp4"
    opts = player_opts(players)
    return (str(vp) if vp.exists() else None, kpi,
            gr.update(maximum=max_f, value=0), fig_minimap(tracks, 0),
            gr.update(choices=opts, value=opts[0] if opts else None),
            gr.update(choices=opts, value=None))


def on_slider(mid: str, frame: float):
    if not mid:
        return None
    _, _, tracks = load_match(mid)
    return fig_minimap(tracks, int(frame))


def on_player(mid: str, la: str, lb: str):
    if not mid:
        return "", None, None
    _, players, _ = load_match(mid)
    pa = _find_player(players, la)
    pb = _find_player(players, lb)
    md = player_md(pa) + (("\n\n---\n\n" + player_md(pb)) if pb else "")
    hm = None
    if pa and pa.get("heatmap_ref"):
        h = OUTPUTS / mid / pa["heatmap_ref"]
        hm = str(h) if h.exists() else None
    return md, fig_radar(pa, pb), hm


# ---- 校正 ----
def corr_tables(mid: str):
    if not mid:
        return None, None
    match, _, tracks = load_match(mid)
    fps = analysis_fps(match)
    tk = tracks[tracks["team"] != "ball"]
    g = tk.groupby("track_id")
    summ = pd.DataFrame({
        "track": [int(t) for t in g.groups],
        "team": g["team"].first().values,
        "frames": g.size().values,
        "obs(s)": (g.size() / fps).round(1).values,
    }).sort_values("frames", ascending=False)
    # anomaly anchors (suspicious drift)
    rows = []
    for tid, gg in tk.sort_values("frame").groupby("track_id"):
        j = ((gg["x_pitch"].diff())**2 + (gg["y_pitch"].diff())**2)**0.5
        for fr, jj in zip(gg["frame"], j, strict=False):
            if pd.notna(jj) and jj > 8:
                rows.append({"time(s)": round(fr/fps, 1), "track": int(tid),
                             "jump(m)": round(float(jj), 1)})
    anchors = pd.DataFrame(rows).sort_values("time(s)") if rows else pd.DataFrame(
        columns=["time(s)", "track", "jump(m)"])
    return anchors, summ


def apply_corrections_ui(mid: str, merges: str, drop: str, team_tid: str, team_val: str):
    if not mid:
        return "Select a match first.", gr.update()
    from soccercoach.corrections import Corrections, rebuild_corrected
    src = OUTPUTS / mid
    cf = src / "corrections.json"
    corr = (Corrections.model_validate_json(cf.read_text(encoding="utf-8"))
            if cf.exists() else Corrections(match_id=mid))
    if merges.strip():
        ids = [int(x) for x in merges.replace("，", ",").split(",") if x.strip()]
        if len(ids) >= 2:
            corr.merges.append(ids)
    if drop.strip():
        corr.drops.extend(int(x) for x in drop.replace("，", ",").split(",") if x.strip())
    if team_tid.strip() and team_val:
        corr.team_overrides[str(int(team_tid))] = team_val
    cf.write_text(corr.model_dump_json(indent=2), encoding="utf-8")
    out = rebuild_corrected(src, corr)
    return (f"✅ Rebuilt `{out.name}` (select it in the match dropdown to view).",
            gr.update(choices=list_matches()))


# ---- 新建分析 ----
def raw_videos() -> list[str]:
    if not RAW.exists():
        return []
    return sorted(str(f.relative_to(RAW)) for f in RAW.rglob("*")
                  if f.suffix.lower() in VIDEO_EXTS)


def on_pick_video(server_file: str, upload):
    """探测所选视频时长 → 更新起止滑块上限 + 最大帧提示。"""
    video = upload if upload else (str(RAW / server_file) if server_file else None)
    if not video or not Path(video).exists():
        return (gr.update(maximum=60, value=0), gr.update(maximum=60, value=20), "")
    from soccercoach.pipeline.m1_preprocess import probe_video
    p = probe_video(video)
    dur = max(1, int(p.duration_s))
    hint = (f"**Duration {dur}s** ({dur//60}:{dur%60:02d}) · source fps {p.fps:.0f} · "
            f"{p.width}×{p.height} · total {p.frame_count} frames. "
            f"Pick a window below (analysis subsamples to the chosen fps).")
    return (gr.update(maximum=dur, value=0),
            gr.update(maximum=dur, value=min(dur, 20)), hint)


def run_analysis(server_file: str, upload, start_s: float, end_s: float, fps: int,
                 mid: str, progress=gr.Progress()):  # noqa: B008  (Gradio idiom)
    video = None
    if upload is not None:
        video = upload
    elif server_file:
        video = str(RAW / server_file)
    if not video or not Path(video).exists():
        return "Select a server video or upload a clip.", gr.update()
    if end_s <= start_s:
        return "Invalid time window (end must be greater than start).", gr.update()
    mid = mid.strip() or f"{Path(video).stem[:20]}_{datetime.now():%H%M%S}"
    try:
        from soccercoach.pipeline.runner import run_video_pipeline
    except ImportError:
        return "CV deps required: uv sync --extra cv --extra app", gr.update()

    def cb(label: str, frac: float):
        progress(min(1.0, frac), desc=label)

    try:
        r = run_video_pipeline(video, mid, start_s=float(start_s), end_s=float(end_s),
                               target_fps=float(fps), progress=cb)
    except Exception as e:  # noqa: BLE001
        return f"❌ Analysis failed: {e}", gr.update()
    return (f"✅ Done `{mid}`: players {r['n_players']}, track fragments {r['n_tracks']}, "
            f"calibration RMSE {r['calib_rmse']}. Select it in the match dropdown to view.",
            gr.update(choices=list_matches(), value=mid))


# --------------------------------------------------------------------------- #
# 界面
# --------------------------------------------------------------------------- #
def build() -> gr.Blocks:
    matches = list_matches()
    with gr.Blocks(title="SoccerCoach", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# ⚽ SoccerCoach — Football Player Analysis\n"
                    "Video → analysis → insights (scouting review aid)")
        match_dd = gr.Dropdown(matches, value=matches[0] if matches else None,
                               label="Match", interactive=True)

        with gr.Tabs():
            with gr.Tab("🏟️ Analysis Center"):
                kpi = gr.Markdown()
                with gr.Row():
                    with gr.Column(scale=7):
                        video = gr.Video(label="Annotated video (ID/team/speed/state/trail/pitch)",
                                         interactive=False)
                    with gr.Column(scale=5):
                        slider = gr.Slider(0, 1, step=1, value=0, label="Timeline (frame)")
                        minimap = gr.Plot(label="2D tactical top-down")
                gr.Markdown("### 👤 Player profile (pick a player for details)")
                with gr.Row():
                    pa_dd = gr.Dropdown([], label="Player")
                    pb_dd = gr.Dropdown([], label="Compare with (optional)")
                pstat = gr.Markdown()
                with gr.Row():
                    radar = gr.Plot(label="Tactical radar")
                    heat = gr.Image(label="Activity heatmap", type="filepath")

            with gr.Tab("🔧 Corrections"):
                gr.Markdown("Anchors flag suspicious track drift; merge / re-team / drop below, "
                            "then rebuild metrics.")
                with gr.Row():
                    anchors_tb = gr.Dataframe(label="Anomaly anchors", interactive=False)
                    tracks_tb = gr.Dataframe(label="Track overview", interactive=False)
                with gr.Row():
                    merge_in = gr.Textbox(label="Merge (track ids, comma-separated)", scale=2)
                    drop_in = gr.Textbox(label="Drop (track ids)", scale=2)
                    team_tid = gr.Textbox(label="Re-team track", scale=1)
                    team_val = gr.Radio(["A", "B"], label="Team", scale=1)
                corr_btn = gr.Button("💾 Apply & rebuild", variant="primary")
                corr_msg = gr.Markdown()

            with gr.Tab("➕ New Analysis"):
                gr.Markdown("Put full matches in `data/raw/` and select them here; "
                            "upload suits ≤200MB clips only.")
                with gr.Row():
                    srv_dd = gr.Dropdown(raw_videos(), label="Server video (data/raw/)")
                    up_in = gr.Video(label="…or upload a clip", sources=["upload"])
                dur_hint = gr.Markdown("Select a video to see its duration / max length.")
                with gr.Row():
                    start_in = gr.Slider(0, 60, value=0, step=1, label="Start (s)")
                    end_in = gr.Slider(0, 60, value=20, step=1, label="End (s)")
                    fps_in = gr.Dropdown([10, 15, 25], value=15, label="Analysis fps")
                    mid_in = gr.Textbox(label="Match id (blank = auto)")
                run_btn = gr.Button("🚀 Run analysis", variant="primary")
                run_msg = gr.Markdown()

        # ---- 事件 ----
        view_out = [video, kpi, slider, minimap, pa_dd, pb_dd]
        match_dd.change(on_select_match, match_dd, view_out)
        match_dd.change(corr_tables, match_dd, [anchors_tb, tracks_tb])
        slider.change(on_slider, [match_dd, slider], minimap)
        for dd in (pa_dd, pb_dd):
            dd.change(on_player, [match_dd, pa_dd, pb_dd], [pstat, radar, heat])
        corr_btn.click(apply_corrections_ui,
                       [match_dd, merge_in, drop_in, team_tid, team_val],
                       [corr_msg, match_dd])
        srv_dd.change(on_pick_video, [srv_dd, up_in], [start_in, end_in, dur_hint])
        up_in.change(on_pick_video, [srv_dd, up_in], [start_in, end_in, dur_hint])
        run_btn.click(run_analysis,
                      [srv_dd, up_in, start_in, end_in, fps_in, mid_in],
                      [run_msg, match_dd])
        demo.load(on_select_match, match_dd, view_out)
        demo.load(corr_tables, match_dd, [anchors_tb, tracks_tb])
        demo.load(on_pick_video, [srv_dd, up_in], [start_in, end_in, dur_hint])
    return demo


if __name__ == "__main__":
    build().launch(server_name="0.0.0.0", server_port=7860)
