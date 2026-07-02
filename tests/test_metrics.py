import numpy as np

from soccercoach.metrics import MetricsConfig, compute_player_metrics
from soccercoach.pitch import normalize_attack_direction
from soccercoach.synth import straight_line_track


def _cfg():
    return MetricsConfig()


def test_straight_line_distance_and_speed():
    # 60m / 10s = 6 m/s = 21.6 km/h（高强度区间 [20,25)）
    frames, x, y = straight_line_track(distance_m=60.0, duration_s=10.0, fps=25.0)
    m = compute_player_metrics(frames, x, y, fps=25.0, cfg=_cfg())
    assert abs(m.distance_m - 60.0) < 2.0
    assert 20.0 < m.top_speed_kmh < 23.0
    assert 20.0 < m.avg_speed_kmh < 23.0


def test_straight_line_zone_and_sprint_counts():
    frames, x, y = straight_line_track(distance_m=60.0, duration_s=10.0, fps=25.0)
    m = compute_player_metrics(frames, x, y, fps=25.0, cfg=_cfg())
    # 恒速 21.6 km/h：属高强度、非冲刺
    assert m.sprints == 0
    assert m.high_intensity_runs == 1
    assert m.distance_by_zone_m["high_intensity"] > 50.0
    assert m.distance_by_zone_m["sprint"] == 0.0


def test_constant_speed_has_no_false_acceleration():
    frames, x, y = straight_line_track(distance_m=60.0, duration_s=10.0, fps=25.0)
    m = compute_player_metrics(frames, x, y, fps=25.0, cfg=_cfg())
    assert m.accelerations == 0


def test_sprint_counted_above_threshold():
    # 80m / 10s = 8 m/s = 28.8 km/h > 25 冲刺阈值
    frames, x, y = straight_line_track(distance_m=80.0, duration_s=10.0, fps=25.0)
    m = compute_player_metrics(frames, x, y, fps=25.0, cfg=_cfg())
    assert m.sprints == 1


def test_reliability_reflects_homography_conf():
    frames, x, y = straight_line_track(distance_m=60.0, duration_s=10.0, fps=25.0)
    hc = np.full(x.size, 0.5)
    m = compute_player_metrics(frames, x, y, fps=25.0, cfg=_cfg(), homography_conf=hc)
    assert abs(m.metric_reliability - 0.5) < 1e-6


def test_attack_direction_normalization_flips_sign():
    xy = np.array([[10.0, 5.0], [-3.0, 2.0]])
    out = normalize_attack_direction(xy, "-x")
    np.testing.assert_allclose(out, np.array([[-10.0, -5.0], [3.0, -2.0]]))
    same = normalize_attack_direction(xy, "+x")
    np.testing.assert_allclose(same, xy)
