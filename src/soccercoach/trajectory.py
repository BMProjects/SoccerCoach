"""时序轨迹优化：常速卡尔曼滤波 + RTS 后向平滑（离线，双向利用前后帧信息）。

对每条轨迹的球场坐标做最优平滑，抑制逐帧标定/追踪抖动，并直接给出速度估计
（由状态里的速度分量得到，比逐帧差分更稳、更少虚高"冲刺"）。支持非均匀帧间隔。
"""

from __future__ import annotations

import numpy as np

MS_TO_KMH = 3.6


def _kalman_rts_1d(dts: np.ndarray, z: np.ndarray, meas_noise: float,
                   accel_noise: float) -> np.ndarray:
    """一维常速模型的卡尔曼前向 + RTS 后向平滑。

    Args:
        dts: (N,) 每个观测相对上一观测的时间步（秒），dts[0] 不用。
        z: (N,) 观测位置。
        meas_noise: 观测噪声标准差（米）。
        accel_noise: 过程加速度噪声标准差（m/s²）。

    Returns:
        (N, 2) 平滑后的 [位置, 速度]。
    """
    n = len(z)
    if n == 1:
        return np.array([[z[0], 0.0]])
    R = meas_noise ** 2
    Hm = np.array([[1.0, 0.0]])
    xp = np.zeros((n, 2))
    Pp = np.zeros((n, 2, 2))
    Fs = np.zeros((n, 2, 2))
    xf = np.zeros((n, 2))
    Pf = np.zeros((n, 2, 2))

    x = np.array([z[0], 0.0])
    P = np.diag([R, 1.0])
    for i in range(n):
        dt = float(dts[i]) if i > 0 else 0.0
        F = np.array([[1.0, dt], [0.0, 1.0]])
        if i > 0:
            x = F @ x
            q = accel_noise ** 2
            Q = q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
            P = F @ P @ F.T + Q
        xp[i], Pp[i], Fs[i] = x, P, F
        # 更新
        y = z[i] - (Hm @ x)[0]
        S = (Hm @ P @ Hm.T)[0, 0] + R
        K = (P @ Hm.T).flatten() / S
        x = x + K * y
        P = (np.eye(2) - np.outer(K, Hm)) @ P
        xf[i], Pf[i] = x, P

    xs = np.zeros((n, 2))
    xs[-1] = xf[-1]
    Ps = Pf[-1].copy()
    for i in range(n - 2, -1, -1):
        C = Pf[i] @ Fs[i + 1].T @ np.linalg.inv(Pp[i + 1])
        xs[i] = xf[i] + C @ (xs[i + 1] - xp[i + 1])
        Ps = Pf[i] + C @ (Ps - Pp[i + 1]) @ C.T
    return xs


def smooth_track(
    frames: np.ndarray, x: np.ndarray, y: np.ndarray, fps: float,
    meas_noise_m: float = 0.6, accel_noise_ms2: float = 4.0,
    max_speed_kmh: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """平滑单条轨迹，返回 (sx, sy, speed_kmh)，长度与输入相同、逐帧对齐。"""
    frames = np.asarray(frames, dtype=np.int64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    if n < 2:
        return x.copy(), y.copy(), np.zeros(n)
    dts = np.zeros(n)
    dts[1:] = np.maximum(np.diff(frames), 1) / float(fps)
    sx = _kalman_rts_1d(dts, x, meas_noise_m, accel_noise_ms2)
    sy = _kalman_rts_1d(dts, y, meas_noise_m, accel_noise_ms2)
    speed = np.hypot(sx[:, 1], sy[:, 1]) * MS_TO_KMH
    speed = np.clip(speed, 0.0, max_speed_kmh)
    return sx[:, 0], sy[:, 0], speed
