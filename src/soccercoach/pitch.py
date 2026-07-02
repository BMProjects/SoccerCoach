"""球场规格与关键点模板、进攻方向归一化。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import load_config


@dataclass(frozen=True)
class Pitch:
    length_m: float
    width_m: float
    keypoints: dict[str, tuple[float, float]]

    @property
    def x_range(self) -> tuple[float, float]:
        return (-self.length_m / 2, self.length_m / 2)

    @property
    def y_range(self) -> tuple[float, float]:
        return (-self.width_m / 2, self.width_m / 2)

    def keypoint(self, name: str) -> tuple[float, float]:
        return self.keypoints[name]


def load_pitch(config_name: str = "pitch") -> Pitch:
    cfg = load_config(config_name)
    kps = {k: (v["x"], v["y"]) for k, v in cfg.get("keypoints", {}).items()}
    return Pitch(
        length_m=float(cfg["length_m"]),
        width_m=float(cfg["width_m"]),
        keypoints=kps,
    )


def normalize_attack_direction(
    xy_pitch: np.ndarray, attack_dir: str
) -> np.ndarray:
    """把球场坐标翻转到"统一朝 +x 进攻"的归一化坐标。

    Args:
        xy_pitch: (..., 2) 球场坐标（米）。
        attack_dir: "+x" 或 "-x"，该队该半场的进攻方向。

    Returns:
        与输入同形状的归一化坐标；attack_dir=="-x" 时对 x 与 y 取反
        （180° 旋转，保持左右一致性）。
    """
    xy = np.asarray(xy_pitch, dtype=np.float64).copy()
    if attack_dir == "-x":
        xy[..., 0] *= -1.0
        xy[..., 1] *= -1.0
    elif attack_dir != "+x":
        raise ValueError(f"attack_dir 必须为 '+x' 或 '-x'，收到 {attack_dir!r}")
    return xy
