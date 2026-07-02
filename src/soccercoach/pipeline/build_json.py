"""由 tracks 表汇总产出 match/players/events.json（前端唯一数据源）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..contracts import (
    AttackDirection,
    Confidence,
    EventsDoc,
    MatchMeta,
    PhysicalMetrics,
    PlayerRecord,
    PlayersDoc,
    Position,
    VideoMeta,
)
from ..metrics import MetricsConfig, compute_player_metrics
from ..pitch import Pitch, load_pitch, normalize_attack_direction
from ..scoring import PlayerFeatureRow, compute_dimensions, score_player

TRACKS_COLUMNS = [
    "frame", "track_id", "team", "x_pitch", "y_pitch",
    "x_img", "y_img", "det_conf", "track_conf", "homography_conf",
]


def _thirds_fractions(
    x: np.ndarray, y: np.ndarray, attack_dir: str, pitch: Pitch
) -> tuple[float, float]:
    """返回 (进攻占比, 防守占比)，按归一化到 +x 进攻的坐标。

    以**球场半场**（中线）划分而非三区：三区在中场序列里大多为 0 → 雷达两轴塌陷；
    半场划分让"前压/回撤"在各球员间始终有区分度（后卫偏守、前锋偏攻），雷达更可参考。
    """
    xy = normalize_attack_direction(np.column_stack([x, y]), attack_dir)
    xn = xy[:, 0]
    att = float(np.mean(xn > 0.0))   # 进攻半场时间占比
    dfn = float(np.mean(xn < 0.0))   # 防守半场时间占比
    return att, dfn


def build_players_doc(
    match_id: str,
    tracks: pd.DataFrame,
    fps: float,
    metrics_cfg: MetricsConfig,
    attack_map: dict[str, str],
    pitch: Pitch | None = None,
) -> tuple[PlayersDoc, dict[int, np.ndarray]]:
    """计算每球员指标+评分，返回 PlayersDoc 与 {track_id: heatmap}。"""
    pitch = pitch or load_pitch()
    total_frames = int(tracks["frame"].max() - tracks["frame"].min() + 1)

    records: list[PlayerRecord] = []
    heatmaps: dict[int, np.ndarray] = {}
    feature_rows: list[PlayerFeatureRow] = []
    role_map: dict[int, str] = {}

    for tid, g in tracks.sort_values("frame").groupby("track_id"):
        team = str(g["team"].iloc[0])
        attack_dir = attack_map.get(team, "+x")
        role = str(g["role"].iloc[0]) if "role" in g.columns else "generic"
        role_map[int(tid)] = role

        hc = g["homography_conf"].to_numpy() if "homography_conf" in g else None
        m = compute_player_metrics(
            frames=g["frame"].to_numpy(),
            x_pitch=g["x_pitch"].to_numpy(),
            y_pitch=g["y_pitch"].to_numpy(),
            fps=fps,
            cfg=metrics_cfg,
            homography_conf=hc,
            expected_frames=total_frames,
        )
        heatmaps[int(tid)] = m.heatmap

        att_frac, def_frac = _thirds_fractions(
            g["x_pitch"].to_numpy(), g["y_pitch"].to_numpy(), attack_dir, pitch
        )
        feature_rows.append(
            PlayerFeatureRow(
                track_id=int(tid),
                distance_m=m.distance_m,
                top_speed_kmh=m.top_speed_kmh,
                sprints=m.sprints,
                frac_attacking_third=att_frac,
                frac_defensive_third=def_frac,
                coverage_area_m2=m.coverage_area_m2,
                metric_reliability=m.metric_reliability,
            )
        )

        minutes = len(g) / fps / 60.0  # 该球员实际出现帧数（非片段总长）
        records.append(
            PlayerRecord(
                track_id=int(tid),
                team=team,
                role_guess=role,
                minutes_observed=round(minutes, 2),
                physical=PhysicalMetrics(
                    distance_m=round(m.distance_m, 1),
                    top_speed_kmh=round(m.top_speed_kmh, 1),
                    avg_speed_kmh=round(m.avg_speed_kmh, 1),
                    sprints=m.sprints,
                    high_intensity_runs=m.high_intensity_runs,
                    accelerations=m.accelerations,
                    distance_by_zone_m={
                        k: round(v, 1) for k, v in m.distance_by_zone_m.items()
                    },
                    avg_position=Position(
                        x=round(m.avg_position[0], 1), y=round(m.avg_position[1], 1)
                    ),
                    coverage_area_m2=round(m.coverage_area_m2, 1),
                ),
                confidence=Confidence(
                    det_conf=round(float(g["det_conf"].mean()), 3)
                    if "det_conf" in g else None,
                    track_conf=round(float(g["track_conf"].mean()), 3)
                    if "track_conf" in g else None,
                    homography_conf=round(float(np.mean(hc)), 3) if hc is not None else None,
                    metric_reliability=round(m.metric_reliability, 3),
                ),
                heatmap_ref=f"heatmaps/track_{int(tid)}.png",
            )
        )

    # 同场归一化 + 分位置评分
    dims = compute_dimensions(feature_rows)
    by_id = {r.track_id: r for r in records}
    for tid, d in dims.items():
        by_id[tid].rating = score_player(d, role_map[tid])

    records.sort(key=lambda r: (r.team, r.track_id))
    return PlayersDoc(match_id=match_id, players=records), heatmaps


def build_match_meta(
    match_id: str,
    video_meta: VideoMeta,
    attack_map: dict[str, str],
    pitch: Pitch | None = None,
    pipeline_version: str = "0.1.0",
) -> MatchMeta:
    pitch = pitch or load_pitch()
    dirs = [
        AttackDirection(team=t, per_half={"1": d})  # type: ignore[arg-type]
        for t, d in attack_map.items()
    ]
    return MatchMeta(
        match_id=match_id,
        video=video_meta,
        teams=list(attack_map.keys()),
        attack_directions=dirs,
        pipeline_version=pipeline_version,
    )


def write_outputs(
    out_dir: str | Path,
    match: MatchMeta,
    players: PlayersDoc,
    events: EventsDoc,
    tracks: pd.DataFrame,
    heatmaps: dict[int, np.ndarray],
    write_heatmaps: bool = True,
) -> None:
    """把所有产出写入 out_dir。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "match.json").write_text(match.model_dump_json(indent=2), encoding="utf-8")
    (out / "players.json").write_text(players.model_dump_json(indent=2), encoding="utf-8")
    (out / "events.json").write_text(events.model_dump_json(indent=2), encoding="utf-8")
    tracks.to_parquet(out / "tracks.parquet", index=False)

    if write_heatmaps and heatmaps:
        from ..render import save_heatmap  # 局部导入，matplotlib 较重

        hm_dir = out / "heatmaps"
        hm_dir.mkdir(exist_ok=True)
        for tid, hm in heatmaps.items():
            save_heatmap(hm, hm_dir / f"track_{tid}.png")
