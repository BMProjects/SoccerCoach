"""视频分析管道的可调用入口（供 CLI 与看板共用），带分阶段进度回调。

progress(label, frac)：label 为当前阶段中文名，frac 为整体进度 [0,1]。
段落/帧率可覆盖，便于长视频只处理选定时间窗、并用更低 fps 提速。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ..calibration import ManualCalibration
from ..calibration_smooth import smooth_homographies
from ..config import load_config
from ..contracts import EventsDoc, VideoMeta
from ..manifest import ManifestBuilder, sha256_file
from ..metrics import MetricsConfig
from ..pitch import load_pitch
from ..track_merge import merge_fragments
from . import m1_preprocess as m1
from .build_json import build_match_meta, build_players_doc, write_outputs
from .m2_detect import YoloDetector
from .m4_team import assign_teams, jersey_color
from .m5_auto import PitchKeypointCalibrator
from .m5_pitch import foot_point

ATTACK_MAP = {"A": "+x", "B": "-x"}
ProgressCB = Callable[[str, float], None]


def _noop(label: str, frac: float) -> None:  # 默认无进度
    pass


def _interframe_homography(prev_gray, gray):
    """用稀疏光流(LK)估计相邻帧的图像 homography：curr ≈ Hif · prev。失败返回 None。"""
    import cv2
    p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01,
                                 minDistance=8, blockSize=7)
    if p0 is None or len(p0) < 12:
        return None
    p1, stt, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None)
    if p1 is None:
        return None
    m = stt.ravel() == 1
    g0, g1 = p0[m], p1[m]
    if len(g0) < 12:
        return None
    Hif, _ = cv2.findHomography(g0, g1, cv2.RANSAC, 3.0)
    return Hif


def _add_speed_state(df: pd.DataFrame, fps: float, cfg) -> pd.DataFrame:
    """给每 track 加逐帧速度(km/h)与运动状态列（供视频叠加）。"""
    from ..metrics import movement_state, per_frame_speed_kmh
    df = df.sort_values(["track_id", "frame"]).reset_index(drop=True)
    speeds = np.zeros(len(df))
    for _, g in df.groupby("track_id"):
        speeds[g.index] = per_frame_speed_kmh(
            g["frame"].to_numpy(), g["x_pitch"].to_numpy(), g["y_pitch"].to_numpy(), fps, cfg)
    df["speed_kmh"] = np.round(speeds, 1)
    df["state"] = [movement_state(s, cfg) for s in df["speed_kmh"]]
    return df


def _apply_trajectory(df: pd.DataFrame, fps: float, metrics_cfg, meas_noise: float,
                      accel_noise: float, max_speed: float) -> pd.DataFrame:
    """卡尔曼+RTS 双向平滑：替换 x_pitch/y_pitch 为平滑轨迹，并由速度分量得 speed/state。"""
    from ..metrics import movement_state
    from ..trajectory import smooth_track
    df = df.sort_values(["track_id", "frame"]).reset_index(drop=True)
    sx = np.zeros(len(df))
    sy = np.zeros(len(df))
    sp = np.zeros(len(df))
    for _, g in df.groupby("track_id"):
        x, y, s = smooth_track(g["frame"].to_numpy(), g["x_pitch"].to_numpy(),
                               g["y_pitch"].to_numpy(), fps, meas_noise, accel_noise,
                               max_speed)
        sx[g.index] = x
        sy[g.index] = y
        sp[g.index] = s
    df["x_pitch"] = np.round(sx, 3)
    df["y_pitch"] = np.round(sy, 3)
    df["speed_kmh"] = np.round(sp, 1)
    df["state"] = [movement_state(v, metrics_cfg) for v in df["speed_kmh"]]
    return df


def _build_ball_df(ball_rows: list[dict], calibration, fps: float, cfg,
                   ball_cls: int, pitch,
                   max_step_m: float = 12.0, max_gap_fill: int = 5) -> pd.DataFrame:
    """足球逐帧位置 → 球场坐标 + 轨迹过滤（出界/门控/剔孤立/短间隔插值）。速度后续统一给出。"""
    if not ball_rows:
        return pd.DataFrame()
    b = pd.DataFrame(ball_rows).sort_values("frame").reset_index(drop=True)
    xy = np.zeros((len(b), 2))
    hc = np.zeros(len(b))
    for fr, g in b.groupby("frame"):
        pt, cf = calibration.pixel_to_pitch(int(fr), g[["x_img", "y_img"]].to_numpy())
        xy[g.index] = pt
        hc[g.index] = cf
    b["x_pitch"], b["y_pitch"], b["homography_conf"] = xy[:, 0], xy[:, 1], hc

    # 轨迹过滤：① 剔除落在球场外的（明显误检）；② 门控跳变（与上一有效点位移过大）；
    #           ③ 剔除孤立点（前后都无邻近帧）；④ 短间隔线性插值补齐
    inb = (b["x_pitch"].abs() <= pitch.length_m / 2 + 3) & (
        b["y_pitch"].abs() <= pitch.width_m / 2 + 3)
    b = b[inb].reset_index(drop=True)
    if b.empty:
        return pd.DataFrame()
    keep, last = [], None
    for i in range(len(b)):
        if last is None:
            keep.append(i)
            last = i
            continue
        d = float(np.hypot(b.x_pitch[i] - b.x_pitch[last], b.y_pitch[i] - b.y_pitch[last]))
        df = b.frame[i] - b.frame[last]
        if d <= max_step_m * max(1, df):  # 位移在可达范围内
            keep.append(i)
            last = i
    b = b.iloc[keep].reset_index(drop=True)
    # 剔除孤立点（与相邻检测帧间隔都很大）
    if len(b) >= 3:
        fr = b.frame.to_numpy()
        prev_gap = np.r_[10**9, np.diff(fr)]
        next_gap = np.r_[np.diff(fr), 10**9]
        b = b[(prev_gap <= max_gap_fill) | (next_gap <= max_gap_fill)].reset_index(drop=True)
    if b.empty:
        return pd.DataFrame()
    # 短间隔线性插值补齐（让轨迹连续）
    full = []
    for i in range(len(b)):
        full.append(b.iloc[i].to_dict())
        if i + 1 < len(b):
            gap = int(b.frame[i + 1] - b.frame[i])
            if 1 < gap <= max_gap_fill:
                for k in range(1, gap):
                    a = k / gap
                    full.append({"frame": int(b.frame[i] + k),
                                 "x_pitch": (1 - a) * b.x_pitch[i] + a * b.x_pitch[i + 1],
                                 "y_pitch": (1 - a) * b.y_pitch[i] + a * b.y_pitch[i + 1],
                                 "x_img": (1 - a) * b.x_img[i] + a * b.x_img[i + 1],
                                 "y_img": (1 - a) * b.y_img[i] + a * b.y_img[i + 1],
                                 "det_conf": None, "homography_conf": b.homography_conf[i]})
    b = pd.DataFrame(full).sort_values("frame").reset_index(drop=True)
    b["track_id"] = -1
    b["team"] = "ball"
    b["role"] = "ball"
    b["cls"] = ball_cls
    b["track_conf"] = None
    b["speed_kmh"] = 0.0   # 速度由后续时序平滑(_apply_trajectory)统一给出
    b["state"] = ""
    return b


def run_video_pipeline(
    video: str,
    match_id: str,
    start_s: float | None = None,
    end_s: float | None = None,
    target_fps: float | None = None,
    calibration_file: str | None = None,
    progress: ProgressCB | None = None,
) -> dict:
    """端到端处理一段视频，产出 data/outputs/<match_id>/，返回摘要 dict。"""
    p = progress or _noop
    demo_cfg = load_config("demo")
    model_cfg = load_config("model")
    metrics_cfg = MetricsConfig.from_dict(demo_cfg.get("metrics", {}))
    pitch = load_pitch()
    seg = demo_cfg["segment"]
    start_s = seg["start_s"] if start_s is None else start_s
    end_s = seg["end_s"] if end_s is None else end_s
    target_fps = float(seg["target_fps"] if target_fps is None else target_fps)
    out_dir = Path(demo_cfg["output"]["root"]) / match_id
    cal_cfg = model_cfg["calibration"]
    cal_mode = cal_cfg["mode"]

    mb = ManifestBuilder(match_id, input_video=video,
                         pipeline_version=demo_cfg["pipeline_version"])
    mb.set_config(demo_cfg)
    weights_info = {"detector": model_cfg["detector"]["weights"]}
    if cal_mode == "auto_keypoint":
        weights_info["pitch_keypoints"] = cal_cfg["keypoint_weights"]
    mb.set_weights(weights_info)

    # ---- 探测 + preflight ----
    p("探测与质量校验", 0.01)
    with mb.stage("m1_probe_preflight"):
        probe = m1.probe_video(video)
        ok, errors, warnings = m1.preflight(probe, demo_cfg["input_requirements"])
        for w in warnings:
            mb.warn(w)
        if not ok:
            raise ValueError("视频未通过质量门槛: " + "; ".join(errors))
        mb.set_video_info(sha256_file(video), probe.fps, f"{probe.width}x{probe.height}")
        eff_fps = m1.effective_fps(probe.fps, target_fps)

    # 估算需处理帧数（用于进度）
    step = m1.frame_step(probe.fps, target_fps)
    s_idx = int(start_s * probe.fps)
    e_idx = int(end_s * probe.fps) if end_s is not None else probe.frame_count
    total_frames = max(1, (min(e_idx, probe.frame_count) - s_idx) // step)

    p("加载模型", 0.04)
    detector = YoloDetector(model_cfg["detector"])
    tracker_cfg = model_cfg["tracker"]["config"]
    det_cfg = model_cfg["detector"]
    track_class_ids = list(det_cfg["track_class_ids"])
    gk_cls = int(det_cfg["goalkeeper_class_id"])
    player_cls = int(det_cfg["player_class_id"])
    ball_cls = int(det_cfg["ball_class_id"])
    track_classes = list(track_class_ids)  # 仅门将+球员进多目标追踪
    team_cfg = model_cfg["team"]
    show_ball = demo_cfg["output"].get("show_ball", False)  # 足球单独检测（不入追踪器）
    ball_backend = det_cfg.get("ball_backend", "yolo")
    ball_detector = None   # yolo 后端：独立实例 + 高 imgsz/低 conf
    tracknet = None        # tracknet 后端：多帧时序小目标检测
    if show_ball and ball_backend == "tracknet":
        from .tracknet import TrackNetBallDetector
        tracknet = TrackNetBallDetector(
            det_cfg["tracknet_weights"], gray=det_cfg.get("tracknet_gray", False),
            heatmap_thresh=det_cfg.get("tracknet_heatmap_thresh", 0.5))
        mb.warn("足球检测后端：TrackNet（多帧时序）")
    elif show_ball:
        ball_cfg = {**det_cfg, "imgsz": det_cfg.get("ball_imgsz", det_cfg["imgsz"]),
                    "conf_threshold": det_cfg.get("ball_conf", det_cfg["conf_threshold"])}
        ball_detector = YoloDetector(ball_cfg)

    auto_cal = None
    keyframes: list[tuple[int, np.ndarray, float]] = []
    propagate = bool(cal_cfg.get("propagate_optical_flow", False))
    prev_gray = None
    last_H = None
    last_rmse = 0.0
    n_propagated = 0
    if cal_mode == "auto_keypoint":
        auto_cal = PitchKeypointCalibrator(
            weights=cal_cfg["keypoint_weights"], min_kpt_conf=cal_cfg["min_kpt_conf"],
            min_points=cal_cfg["min_points"], length_m=pitch.length_m, width_m=pitch.width_m,
            min_spread_x=cal_cfg.get("min_spread_x", 0.30),
            min_spread_y=cal_cfg.get("min_spread_y", 0.18),
            refine_lines=cal_cfg.get("refine_lines", False),
            refine_search_px=cal_cfg.get("refine_search_px", 25.0),
            refine_iters=cal_cfg.get("refine_iters", 3),
        )
        stride = int(cal_cfg["keyframe_stride"])
    else:
        manual_path = calibration_file or (Path("data/raw") / cal_cfg["manual_file"])
        calibration = ManualCalibration.from_file(manual_path, pitch)

    # ---- 帧循环：检测·追踪·标定 ----
    per_frame_rows: list[dict] = []
    ball_rows: list[dict] = []
    colors_by_track: dict[int, list[np.ndarray]] = {}
    tick = max(1, total_frames // 50)
    with mb.stage("m2_m5_frame_loop"):
        for out_idx, frame in m1.iter_frames(video, start_s, end_s, target_fps):
            xyxy, conf, cls, tids = detector.track(frame, tracker_cfg, track_classes)
            for i in range(len(tids)):
                c = int(cls[i])
                if c not in (gk_cls, player_cls):
                    continue
                tid = int(tids[i])
                box = xyxy[i]
                fx, fy = foot_point(box)
                per_frame_rows.append({
                    "frame": out_idx, "track_id": tid, "x_img": fx, "y_img": fy,
                    "det_conf": float(conf[i]), "cls": c,
                })
                col = jersey_color(frame, box, team_cfg["jersey_crop_top_frac"],
                                   team_cfg["jersey_crop_bottom_frac"])
                colors_by_track.setdefault(tid, []).append(col)
            if tracknet is not None:  # TrackNet 多帧时序检测
                res = tracknet.detect(frame)
                if res is not None:
                    ball_rows.append({"frame": out_idx, "x_img": res[0],
                                      "y_img": res[1], "det_conf": res[2]})
            elif show_ball:  # YOLO 独立实例原始检测（追踪器会丢弃不稳定小目标）
                det = ball_detector.detect(frame)
                bmask = det.class_id == ball_cls
                if bmask.any():
                    j = int(np.argmax(det.confidence[bmask]))
                    bx = det.xyxy[bmask][j]
                    ball_rows.append({"frame": out_idx,
                                      "x_img": float((bx[0] + bx[2]) / 2),
                                      "y_img": float((bx[1] + bx[3]) / 2),
                                      "det_conf": float(det.confidence[bmask][j])})
            if auto_cal is not None and out_idx % stride == 0:
                H, rmse, _ = auto_cal.homography_for_frame(frame)
                if H is not None:  # 关键点直接定标（锚点）
                    keyframes.append((out_idx, H, rmse))
                    last_H, last_rmse = H, rmse
                elif propagate and last_H is not None and prev_gray is not None:
                    import cv2
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    Hif = _interframe_homography(prev_gray, gray)
                    if Hif is not None:  # 稀疏光流从上一帧传递 homography
                        try:
                            last_H = last_H @ np.linalg.inv(Hif)
                            keyframes.append((out_idx, last_H, last_rmse))
                            n_propagated += 1
                        except np.linalg.LinAlgError:
                            pass
                if propagate:
                    import cv2
                    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # 下一帧光流用
            if out_idx % tick == 0:
                p(f"检测·追踪·标定（帧 {out_idx}/{total_frames}）",
                  0.05 + 0.70 * min(1.0, out_idx / total_frames))

    calib_rmse = None
    if auto_cal is not None:
        if not keyframes:
            raise ValueError("自动标定失败：所有关键帧均未检出足够球场关键点")
        calib_rmse = float(np.mean([k[2] for k in keyframes]))
        if cal_cfg.get("smooth", False):
            keyframes, dropped = smooth_homographies(
                keyframes, cal_cfg["smooth_max_rmse_m"], cal_cfg["smooth_ema_alpha"])
            if not keyframes:
                raise ValueError("时序平滑后无可用关键帧")
            mb.warn(f"标定时序平滑：剔除离群 {dropped} 帧，保留 {len(keyframes)} 帧")
        mb.warn(f"auto 标定关键帧 {len(keyframes)} 个（其中光流传递 {n_propagated} 帧）；"
                f"平滑前平均 RMSE={calib_rmse:.2f} m")
        calibration = ManualCalibration(sorted(keyframes, key=lambda k: k[0]))

    # ---- 映射·过滤·分队·合并 ----
    p("映射·过滤·分队·合并", 0.80)
    with mb.stage("m5_map_filter_m4_assign"):
        df = pd.DataFrame(per_frame_rows)
        pitch_xy = np.zeros((len(df), 2))
        homog_conf = np.zeros(len(df))
        for frame_id, g in df.groupby("frame"):
            xy = g[["x_img", "y_img"]].to_numpy()
            pt, cf = calibration.pixel_to_pitch(int(frame_id), xy)
            pitch_xy[g.index] = pt
            homog_conf[g.index] = cf
        df["x_pitch"] = pitch_xy[:, 0]
        df["y_pitch"] = pitch_xy[:, 1]
        df["homography_conf"] = homog_conf

        margin = 3.0
        inb = (df["x_pitch"].abs() <= pitch.length_m / 2 + margin) & (
            df["y_pitch"].abs() <= pitch.width_m / 2 + margin)
        df = df[inb].reset_index(drop=True)
        counts = df["track_id"].value_counts()
        df = df[df["track_id"].isin(counts[counts >= 3].index)].reset_index(drop=True)

        surv = {t: colors_by_track[t] for t in df["track_id"].unique()
                if t in colors_by_track}
        df["team"] = df["track_id"].map(assign_teams(surv))
        df["track_conf"] = 0.9

        tk_cfg = model_cfg["tracker"]
        if tk_cfg.get("merge_fragments", False):
            df, n_merge = merge_fragments(df, eff_fps, tk_cfg["merge_max_gap_s"],
                                          tk_cfg["merge_max_speed_ms"])
            mb.warn(f"track 合并 {n_merge} 次 -> {df['track_id'].nunique()} 个 track")

        cls_major = df.groupby("track_id")["cls"].agg(lambda s: s.mode().iloc[0])
        df["role"] = df["track_id"].map(
            {t: ("goalkeeper" if c == gk_cls else "player") for t, c in cls_major.items()})
        # 时序轨迹优化（卡尔曼+RTS 双向平滑）；否则退回逐帧差分速度
        traj = demo_cfg.get("trajectory", {})
        if traj.get("enabled", False):
            df = _apply_trajectory(df, eff_fps, metrics_cfg, traj["meas_noise_m"],
                                   traj["player_accel_noise_ms2"],
                                   traj["player_max_speed_kmh"])
            mb.warn("轨迹优化：球员卡尔曼+RTS 双向平滑已启用")
        else:
            df = _add_speed_state(df, eff_fps, metrics_cfg)

    # 足球轨迹（映射 + 过滤 + 时序平滑）
    ball_df = (_build_ball_df(ball_rows, calibration, eff_fps, metrics_cfg, ball_cls,
                              pitch)
               if show_ball else pd.DataFrame())
    if not ball_df.empty and demo_cfg.get("trajectory", {}).get("enabled", False):
        traj = demo_cfg["trajectory"]
        ball_df = _apply_trajectory(ball_df, eff_fps, metrics_cfg, traj["meas_noise_m"],
                                    traj["ball_accel_noise_ms2"], traj["ball_max_speed_kmh"])

    # ---- 指标·评分·产出 ----
    p("计算指标·评分", 0.90)
    with mb.stage("build_and_write"):
        players, heatmaps = build_players_doc(match_id, df, eff_fps, metrics_cfg,
                                              ATTACK_MAP, pitch)
        combined = pd.concat([df, ball_df], ignore_index=True) if not ball_df.empty else df
        video_meta = VideoMeta(
            path=video, sha256=mb.build().input_sha256, fps=probe.fps,
            analysis_fps=eff_fps, width=probe.width, height=probe.height,
            duration_s=probe.duration_s, segment_start_s=start_s, segment_end_s=end_s)
        match = build_match_meta(match_id, video_meta, ATTACK_MAP,
                                 pipeline_version=demo_cfg["pipeline_version"])
        write_outputs(out_dir, match, players, EventsDoc(match_id=match_id),
                      combined, heatmaps, write_heatmaps=demo_cfg["output"]["write_heatmaps"])
        df = combined  # 渲染用合并后的（含球）

    if demo_cfg["output"]["write_annotated_video"]:
        p("渲染标注视频", 0.95)
        with mb.stage("render_annotated"):
            from ..render import render_annotated_over_video
            render_annotated_over_video(
                video, start_s, end_s, target_fps, df, out_dir / "annotated.mp4",
                calibration=calibration,
                show_pitch_lines=demo_cfg["output"].get("show_pitch_lines", True))

    (out_dir / "run_manifest.json").write_text(
        mb.build().model_dump_json(indent=2), encoding="utf-8")
    p("完成", 1.0)
    return {
        "match_id": match_id, "out_dir": str(out_dir),
        "n_players": len(players.players), "n_tracks": int(df["track_id"].nunique()),
        "calib_rmse": calib_rmse, "frames": total_frames,
        "warnings": mb.build().warnings,
    }
