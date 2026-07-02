"""分位置透明评分（审核补强 #5、#6）。

P1 只用稳定的 tracking 指标（跑动/位置/区域/覆盖）做透明加权，不用监督模型、
不依赖高风险的事件检测。各维度在同场球员内归一化到 0-100，按角色模板加权求和；
输出每个维度的贡献分解，可直接讲清"为什么高/低"。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import ContributionItem, Rating, RatingDimensions

# 角色模板：五维权重（求和=1）。维度含义见 RatingDimensions。
ROLE_TEMPLATES: dict[str, dict[str, float]] = {
    "winger": {"movement": 0.30, "attack_involvement": 0.30, "space_value": 0.20,
               "defense_involvement": 0.10, "reliability": 0.10},
    "striker": {"attack_involvement": 0.35, "movement": 0.20, "space_value": 0.20,
                "defense_involvement": 0.10, "reliability": 0.15},
    "attacking_mid": {"attack_involvement": 0.30, "movement": 0.25, "space_value": 0.20,
                      "defense_involvement": 0.10, "reliability": 0.15},
    "defensive_mid": {"defense_involvement": 0.30, "movement": 0.25, "space_value": 0.20,
                      "attack_involvement": 0.10, "reliability": 0.15},
    "center_back": {"defense_involvement": 0.40, "reliability": 0.20, "space_value": 0.15,
                    "movement": 0.15, "attack_involvement": 0.10},
    "full_back": {"movement": 0.30, "defense_involvement": 0.25, "attack_involvement": 0.20,
                  "space_value": 0.15, "reliability": 0.10},
    "generic": {"movement": 0.25, "attack_involvement": 0.20, "defense_involvement": 0.20,
                "space_value": 0.20, "reliability": 0.15},
}

DIMENSIONS = ["movement", "attack_involvement", "defense_involvement",
              "space_value", "reliability"]


@dataclass
class PlayerFeatureRow:
    """单球员评分输入（均为原始量，函数内做同场归一化）。"""

    track_id: int
    distance_m: float
    top_speed_kmh: float
    sprints: int
    frac_attacking_third: float
    frac_defensive_third: float
    coverage_area_m2: float
    metric_reliability: float  # [0,1]


def _minmax_0_100(values: np.ndarray) -> np.ndarray:
    """同场 min-max 归一化到 [0,100]；零跨度时返回 50。"""
    values = np.asarray(values, dtype=np.float64)
    lo, hi = values.min(), values.max()
    if hi - lo < 1e-9:
        return np.full_like(values, 50.0)
    return (values - lo) / (hi - lo) * 100.0


def compute_dimensions(rows: list[PlayerFeatureRow]) -> dict[int, RatingDimensions]:
    """由原始特征计算同场归一化后的五维分数。"""
    ids = [r.track_id for r in rows]
    # movement = 距离/冲刺/最高速三者归一化后的均值
    dist = _minmax_0_100(np.array([r.distance_m for r in rows]))
    spr = _minmax_0_100(np.array([r.sprints for r in rows], dtype=float))
    spd = _minmax_0_100(np.array([r.top_speed_kmh for r in rows]))
    movement = (dist + spr + spd) / 3.0

    attack = _minmax_0_100(np.array([r.frac_attacking_third for r in rows]))
    defense = _minmax_0_100(np.array([r.frac_defensive_third for r in rows]))
    space = _minmax_0_100(np.array([r.coverage_area_m2 for r in rows]))
    reliability = np.clip(
        np.array([r.metric_reliability for r in rows]) * 100.0, 0.0, 100.0
    )

    out: dict[int, RatingDimensions] = {}
    for i, tid in enumerate(ids):
        out[tid] = RatingDimensions(
            movement=float(round(movement[i], 1)),
            attack_involvement=float(round(attack[i], 1)),
            defense_involvement=float(round(defense[i], 1)),
            space_value=float(round(space[i], 1)),
            reliability=float(round(reliability[i], 1)),
        )
    return out


def score_player(dims: RatingDimensions, role: str) -> Rating:
    """按角色模板加权求和，返回带贡献分解的 Rating。"""
    weights = ROLE_TEMPLATES.get(role, ROLE_TEMPLATES["generic"])
    dim_values = {
        "movement": dims.movement or 0.0,
        "attack_involvement": dims.attack_involvement or 0.0,
        "defense_involvement": dims.defense_involvement or 0.0,
        "space_value": dims.space_value or 0.0,
        "reliability": dims.reliability or 0.0,
    }
    contributions = []
    total = 0.0
    for dim in DIMENSIONS:
        w = weights.get(dim, 0.0)
        v = dim_values[dim]
        c = w * v
        total += c
        contributions.append(
            ContributionItem(
                feature=dim, weight=round(w, 3),
                normalized_value=round(v, 1), contribution=round(c, 2),
            )
        )
    contributions.sort(key=lambda c: c.contribution, reverse=True)
    return Rating(
        role_template=role,
        score_by_dim=dims,
        total=float(round(total, 1)),
        method="transparent_weighted",
        contributions=contributions,
    )
