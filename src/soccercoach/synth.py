"""合成轨迹生成（审核补强 #8：稳定的回归基线；并支持无真实视频的端到端演示）。

产出与真实管道一致的 tracks 表：
frame, track_id, team, role, x_pitch, y_pitch, x_img, y_img,
det_conf, track_conf, homography_conf
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .pitch import Pitch, load_pitch

# 4-3-3 各角色的平均 x 站位（半场 -x 为本方，+x 为进攻方向）与角色标签
_FORMATION = [
    ("center_back", -40.0, -12.0),
    ("center_back", -40.0, 12.0),
    ("full_back", -30.0, -28.0),
    ("full_back", -30.0, 28.0),
    ("defensive_mid", -15.0, 0.0),
    ("attacking_mid", 0.0, -14.0),
    ("attacking_mid", 0.0, 14.0),
    ("winger", 20.0, -26.0),
    ("winger", 20.0, 26.0),
    ("striker", 30.0, 0.0),
    ("striker", 25.0, 8.0),
]


def straight_line_track(
    distance_m: float,
    duration_s: float,
    fps: float,
    start: tuple[float, float] = (-20.0, 0.0),
    direction: tuple[float, float] = (1.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """匀速直线轨迹，返回 (frames, x_pitch, y_pitch)。

    用于合成轨迹测试：已知距离/时长 -> 已知速度/冲刺。
    """
    n = int(round(duration_s * fps)) + 1
    frames = np.arange(n, dtype=np.int64)
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    s = np.linspace(0.0, distance_m, n)
    x = start[0] + d[0] * s
    y = start[1] + d[1] * s
    return frames, x, y


def _pitch_to_image(
    x: np.ndarray, y: np.ndarray, pitch: Pitch, img_w: int, img_h: int
) -> tuple[np.ndarray, np.ndarray]:
    """把球场坐标（中心原点，米）线性映射到图像像素（左上原点，模拟固定俯拍）。"""
    L, W = pitch.length_m, pitch.width_m
    margin = 0.06
    sx = img_w * (1 - 2 * margin) / L
    sy = img_h * (1 - 2 * margin) / W
    px = (x + L / 2) * sx + img_w * margin
    py = (W / 2 - y) * sy + img_h * margin  # y 翻转到图像坐标
    return px, py


def generate_match_tracks(
    duration_s: float = 120.0,
    fps: float = 25.0,
    img_w: int = 1280,
    img_h: int = 720,
    seed: int = 42,
    pitch: Pitch | None = None,
) -> pd.DataFrame:
    """生成两队各 11 名球员的合成轨迹 DataFrame。"""
    pitch = pitch or load_pitch()
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fps)) + 1
    frames = np.arange(n, dtype=np.int64)
    dt = 1.0 / fps

    rows = []
    track_id = 0
    for team_sign, team in [(1.0, "A"), (-1.0, "B")]:
        for role, base_x, base_y in _FORMATION:
            track_id += 1
            mean_x = team_sign * base_x
            mean_y = base_y
            # Ornstein-Uhlenbeck 随机游走：围绕站位均值的平滑移动
            x = np.empty(n)
            y = np.empty(n)
            x[0], y[0] = mean_x, mean_y
            vx = vy = 0.0
            theta, sigma = 0.9, 3.2
            for i in range(1, n):
                vx += theta * (mean_x - x[i - 1]) * dt + sigma * np.sqrt(dt) * rng.standard_normal()
                vy += theta * (mean_y - y[i - 1]) * dt + sigma * np.sqrt(dt) * rng.standard_normal()
                vx *= 0.9
                vy *= 0.9
                x[i] = np.clip(x[i - 1] + vx * dt, *pitch.x_range)
                y[i] = np.clip(y[i - 1] + vy * dt, *pitch.y_range)

            px, py = _pitch_to_image(x, y, pitch, img_w, img_h)
            df = pd.DataFrame(
                {
                    "frame": frames,
                    "track_id": track_id,
                    "team": team,
                    "role": role,
                    "x_pitch": x,
                    "y_pitch": y,
                    "x_img": px,
                    "y_img": py,
                    "det_conf": rng.uniform(0.7, 0.95, n),
                    "track_conf": 0.9,
                    "homography_conf": 0.85,
                }
            )
            rows.append(df)

    return pd.concat(rows, ignore_index=True)
