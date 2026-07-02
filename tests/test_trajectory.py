import numpy as np

from soccercoach.trajectory import smooth_track


def test_constant_velocity_speed_recovered():
    # 6 m/s 沿 +x 匀速，10s @ 25fps → 平滑速度应≈21.6 km/h
    fps = 25.0
    frames = np.arange(0, 251)
    t = frames / fps
    x = 6.0 * t
    y = np.zeros_like(t)
    sx, sy, sp = smooth_track(frames, x, y, fps, meas_noise_m=0.5, accel_noise_ms2=2.0)
    # 稳态区间速度接近 21.6 km/h
    assert abs(np.median(sp[25:-25]) - 21.6) < 2.5


def test_smoothing_reduces_position_noise():
    rng = np.random.default_rng(0)
    fps = 25.0
    frames = np.arange(0, 200)
    x_true = 0.5 * frames / fps  # 缓慢移动
    y_true = np.zeros_like(x_true, dtype=float)
    x_obs = x_true + rng.normal(0, 0.8, x_true.size)
    y_obs = y_true + rng.normal(0, 0.8, y_true.size)
    sx, sy, _ = smooth_track(frames, x_obs, y_obs, fps)
    # 平滑后与真值的误差应小于原始观测噪声
    assert np.std(sx - x_true) < np.std(x_obs - x_true)
    assert np.std(sy - y_true) < np.std(y_obs - y_true)


def test_handles_frame_gaps():
    fps = 15.0
    frames = np.array([0, 1, 2, 8, 9, 10])  # 中间有缺口
    x = np.array([0.0, 1.0, 2.0, 8.0, 9.0, 10.0])
    y = np.zeros_like(x)
    sx, sy, sp = smooth_track(frames, x, y, fps)
    assert sx.shape == frames.shape
    assert np.all(np.isfinite(sx)) and np.all(np.isfinite(sp))


def test_single_point_safe():
    sx, sy, sp = smooth_track(np.array([5]), np.array([1.0]), np.array([2.0]), 25.0)
    assert sx[0] == 1.0 and sp[0] == 0.0
