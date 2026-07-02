import numpy as np
import pandas as pd

from soccercoach.calibration_smooth import smooth_homographies
from soccercoach.track_merge import merge_fragments


def _frag(track_id, frames, x0, team, vx=0.5):
    """构造一段沿 +x 匀速的轨迹碎片。"""
    return pd.DataFrame({
        "frame": frames,
        "track_id": track_id,
        "x_pitch": x0 + vx * (frames - frames[0]),
        "y_pitch": 0.0,
        "team": team,
    })


def test_merge_bridges_continuous_same_team_fragments():
    # A: 帧0-9 到 x≈4.5；B: 帧12-20 从 x≈5 起（间隔小、位置连续、同队）→ 应合并
    a = _frag(1, np.arange(0, 10), 0.0, "A")
    b = _frag(2, np.arange(12, 21), 5.0, "A")
    df = pd.concat([a, b], ignore_index=True)
    merged, n = merge_fragments(df, fps=15.0, max_gap_s=1.2, max_speed_ms=9.0)
    assert n == 1
    assert merged["track_id"].nunique() == 1


def test_merge_rejects_different_team():
    a = _frag(1, np.arange(0, 10), 0.0, "A")
    b = _frag(2, np.arange(12, 21), 5.0, "B")  # 不同队 -> 不合并
    df = pd.concat([a, b], ignore_index=True)
    _, n = merge_fragments(df, fps=15.0)
    assert n == 0


def test_merge_rejects_teleport():
    # 间隔小但位置跳变过大（>max_speed*gap+slack）-> 不合并
    a = _frag(1, np.arange(0, 10), 0.0, "A")
    b = _frag(2, np.arange(12, 21), 50.0, "A")
    df = pd.concat([a, b], ignore_index=True)
    _, n = merge_fragments(df, fps=15.0, max_gap_s=1.2, max_speed_ms=9.0)
    assert n == 0


def test_smooth_drops_outlier_and_reduces_jitter():
    eye = np.eye(3)
    kfs = [
        (0, eye.copy(), 0.5),
        (1, eye * 1.0, 0.5),
        (2, eye.copy(), 9.9),          # 高 RMSE 离群 -> 剔除
        (3, eye.copy(), 0.5),
    ]
    out, dropped = smooth_homographies(kfs, max_rmse_m=3.0, ema_alpha=0.4)
    assert dropped == 1
    assert len(out) == 3
    # 归一化后 H[2,2]==1
    for _, H, _ in out:
        assert abs(H[2, 2] - 1.0) < 1e-9
