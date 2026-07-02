"""从球场坐标轨迹计算运动指标（审核补强 #4：可靠性独立于检测置信度）。

输入均为球场坐标（米）序列；速度内部按 m/s 计算，输出 km/h。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MS_TO_KMH = 3.6


@dataclass
class MetricsConfig:
    smoothing_window_frames: int = 5
    max_plausible_speed_kmh: float = 38.0
    walk_kmh: float = 7.0
    jog_kmh: float = 14.0
    run_kmh: float = 20.0
    sprint_kmh: float = 25.0
    sprint_min_duration_s: float = 0.7
    accel_threshold_ms2: float = 3.0
    heatmap_bins: tuple[int, int] = (52, 34)

    @classmethod
    def from_dict(cls, d: dict) -> MetricsConfig:
        z = d.get("speed_zones_kmh", {})
        return cls(
            smoothing_window_frames=int(d.get("smoothing_window_frames", 5)),
            max_plausible_speed_kmh=float(d.get("max_plausible_speed_kmh", 38.0)),
            walk_kmh=float(z.get("walk", 7.0)),
            jog_kmh=float(z.get("jog", 14.0)),
            run_kmh=float(z.get("run", 20.0)),
            sprint_kmh=float(z.get("sprint", 25.0)),
            sprint_min_duration_s=float(d.get("sprint_min_duration_s", 0.7)),
            accel_threshold_ms2=float(d.get("accel_threshold_ms2", 3.0)),
            heatmap_bins=tuple(d.get("heatmap_bins", (52, 34))),
        )


@dataclass
class PlayerMetrics:
    distance_m: float
    top_speed_kmh: float
    avg_speed_kmh: float
    sprints: int
    high_intensity_runs: int
    accelerations: int
    distance_by_zone_m: dict[str, float]
    avg_position: tuple[float, float]
    coverage_area_m2: float
    metric_reliability: float
    heatmap: np.ndarray = field(repr=False)


def _moving_average(a: np.ndarray, window: int) -> np.ndarray:
    """边界用最近值填充的滑动平均：恒速输入 -> 恒速输出（不在端点衰减）。"""
    if window <= 1 or a.size <= 1:
        return a
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(a, size=min(window, a.size), mode="nearest")


def per_frame_speed_kmh(
    frames: np.ndarray, x: np.ndarray, y: np.ndarray, fps: float, cfg: MetricsConfig
) -> np.ndarray:
    """每帧平滑速度 (km/h)，与输入 frames 对齐（长度 N）。用于视频叠加显示。"""
    frames = np.asarray(frames, dtype=np.int64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    if n < 2:
        return np.zeros(n)
    # 先平滑位置（~0.8s），抑制标定逐帧噪声在差分时被放大成虚高速度
    win = max(cfg.smoothing_window_frames, int(round(0.8 * fps)))
    xs = _moving_average(x, win)
    ys = _moving_average(y, win)
    df = np.diff(frames).astype(np.float64)
    df[df <= 0] = 1.0
    dt = df / float(fps)
    step = np.hypot(np.diff(xs), np.diff(ys)) / dt * MS_TO_KMH  # (N-1,) km/h
    step = np.clip(step, 0.0, cfg.max_plausible_speed_kmh)
    return np.concatenate([[step[0]], step])  # 对齐到 N，首帧沿用


def movement_state(speed_kmh: float, cfg: MetricsConfig) -> str:
    """按速度区间给运动状态标签（"动作分类"的可靠近似）。"""
    if speed_kmh < cfg.walk_kmh:
        return "走"
    if speed_kmh < cfg.jog_kmh:
        return "慢跑"
    if speed_kmh < cfg.run_kmh:
        return "跑动"
    if speed_kmh < cfg.sprint_kmh:
        return "高强度"
    return "冲刺"


def _count_sustained_segments(mask: np.ndarray, dt: np.ndarray, min_dur_s: float) -> int:
    """统计布尔序列中持续时长 >= min_dur_s 的 True 段数。"""
    count = 0
    seg_dur = 0.0
    for i, on in enumerate(mask):
        if on:
            seg_dur += dt[i] if i < dt.size else 0.0
        else:
            if seg_dur >= min_dur_s:
                count += 1
            seg_dur = 0.0
    if seg_dur >= min_dur_s:
        count += 1
    return count


def compute_player_metrics(
    frames: np.ndarray,
    x_pitch: np.ndarray,
    y_pitch: np.ndarray,
    fps: float,
    cfg: MetricsConfig,
    homography_conf: np.ndarray | None = None,
    expected_frames: int | None = None,
) -> PlayerMetrics:
    """计算单球员运动指标。

    Args:
        frames: (N,) 帧号（升序）。
        x_pitch, y_pitch: (N,) 球场坐标（米）。
        fps: 帧率。
        cfg: 阈值配置。
        homography_conf: (N,) 每帧标定置信度，用于 metric_reliability。
        expected_frames: 片段应出现的总帧数，用于估计轨迹连续性（缺失惩罚）。
    """
    frames = np.asarray(frames, dtype=np.int64)
    x = np.asarray(x_pitch, dtype=np.float64)
    y = np.asarray(y_pitch, dtype=np.float64)
    n = x.size

    if n < 2:
        return PlayerMetrics(
            distance_m=0.0, top_speed_kmh=0.0, avg_speed_kmh=0.0,
            sprints=0, high_intensity_runs=0, accelerations=0,
            distance_by_zone_m={}, avg_position=(float(x[0]) if n else 0.0,
                                                 float(y[0]) if n else 0.0),
            coverage_area_m2=0.0, metric_reliability=0.0,
            heatmap=np.zeros(cfg.heatmap_bins[::-1]),
        )

    df = np.diff(frames).astype(np.float64)
    df[df <= 0] = 1.0
    dt = df / float(fps)                       # (N-1,) 秒
    disp = np.hypot(np.diff(x), np.diff(y))    # (N-1,) 米
    speed_ms = disp / dt                        # (N-1,) m/s
    speed_ms = _moving_average(speed_ms, cfg.smoothing_window_frames)
    speed_kmh = speed_ms * MS_TO_KMH

    # 速度裁剪：超过物理上限判为噪声
    clip_mask = speed_kmh > cfg.max_plausible_speed_kmh
    clipped_frac = float(np.mean(clip_mask)) if speed_kmh.size else 0.0
    speed_kmh = np.clip(speed_kmh, 0.0, cfg.max_plausible_speed_kmh)
    speed_ms = speed_kmh / MS_TO_KMH
    disp_clip = speed_ms * dt

    distance_m = float(np.sum(disp_clip))
    total_time = float(np.sum(dt))
    top_speed = float(np.max(speed_kmh))
    avg_speed = float(distance_m / total_time * MS_TO_KMH) if total_time > 0 else 0.0

    # 速度区间距离
    zones = {
        "walk": (0.0, cfg.walk_kmh),
        "jog": (cfg.walk_kmh, cfg.jog_kmh),
        "run": (cfg.jog_kmh, cfg.run_kmh),
        "high_intensity": (cfg.run_kmh, cfg.sprint_kmh),
        "sprint": (cfg.sprint_kmh, np.inf),
    }
    distance_by_zone = {
        name: float(np.sum(disp_clip[(speed_kmh >= lo) & (speed_kmh < hi)]))
        for name, (lo, hi) in zones.items()
    }

    sprints = _count_sustained_segments(
        speed_kmh >= cfg.sprint_kmh, dt, cfg.sprint_min_duration_s
    )
    hir = _count_sustained_segments(
        speed_kmh >= cfg.run_kmh, dt, cfg.sprint_min_duration_s
    )

    # 加速次数：加速度上升沿计数
    accel = np.diff(speed_ms) / dt[1:] if speed_ms.size > 1 else np.array([])
    accel_mask = accel >= cfg.accel_threshold_ms2
    accelerations = int(np.sum(np.diff(accel_mask.astype(int)) == 1)) + int(
        accel_mask[0] if accel_mask.size else 0
    )

    avg_position = (float(np.mean(x)), float(np.mean(y)))
    coverage_area = _coverage_area(x, y)

    # 热图
    from .pitch import load_pitch  # 局部导入，避免循环

    pitch = load_pitch()
    heatmap, _, _ = np.histogram2d(
        x, y,
        bins=cfg.heatmap_bins,
        range=[list(pitch.x_range), list(pitch.y_range)],
    )
    heatmap = heatmap.T  # (y, x) 便于绘图

    # metric_reliability：连续性 × 平均标定置信度 × (1 - 裁剪比例)
    continuity = 1.0
    if expected_frames and expected_frames > 0:
        continuity = min(1.0, n / expected_frames)
    homog_c = float(np.mean(homography_conf)) if homography_conf is not None else 1.0
    reliability = float(continuity * homog_c * (1.0 - clipped_frac))

    return PlayerMetrics(
        distance_m=distance_m,
        top_speed_kmh=top_speed,
        avg_speed_kmh=avg_speed,
        sprints=sprints,
        high_intensity_runs=hir,
        accelerations=accelerations,
        distance_by_zone_m=distance_by_zone,
        avg_position=avg_position,
        coverage_area_m2=coverage_area,
        metric_reliability=reliability,
        heatmap=heatmap,
    )


def _coverage_area(x: np.ndarray, y: np.ndarray) -> float:
    """活动面积：凸包面积（米²），点太少时退化为 0。"""
    pts = np.column_stack([x, y])
    pts = np.unique(pts, axis=0)
    if pts.shape[0] < 3:
        return 0.0
    try:
        from scipy.spatial import ConvexHull

        return float(ConvexHull(pts).volume)  # 2D 下 volume 即面积
    except Exception:
        # 退化：轴对齐包围盒面积
        return float((x.max() - x.min()) * (y.max() - y.min()))
