"""半自动人工校正（human-in-the-loop）：合并/改队/删除 track，重建产出。

校正持久化为 corrections.json；apply 到 tracks 后重新计算指标与评分，写入
`<match>_corrected/`，原始产出保留。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from .contracts import EventsDoc, VideoMeta
from .metrics import MetricsConfig
from .pipeline.build_json import build_match_meta, build_players_doc, write_outputs
from .pitch import load_pitch


class Corrections(BaseModel):
    """人工校正集合。

    - merges: 每组 track_id 合并为组内最小 id（缝合被拆断的同一球员）。
    - team_overrides: track_id(字符串) -> 队伍标签（纠正分队错误）。
    - drops: 删除的 track_id（误检：观众/广告牌/替补席等）。
    """

    match_id: str
    merges: list[list[int]] = Field(default_factory=list)
    team_overrides: dict[str, str] = Field(default_factory=dict)
    drops: list[int] = Field(default_factory=list)


def apply_corrections(df: pd.DataFrame, corr: Corrections) -> pd.DataFrame:
    """把校正应用到 tracks 表，返回新表（不改原表）。"""
    df = df.copy()
    remap: dict[int, int] = {}
    for group in corr.merges:
        if not group:
            continue
        keep = min(group)
        for t in group:
            remap[int(t)] = keep
    df["track_id"] = df["track_id"].map(lambda t: remap.get(int(t), int(t)))

    if corr.drops:
        drops = {remap.get(int(t), int(t)) for t in corr.drops}
        df = df[~df["track_id"].isin(drops)]

    for tid, team in corr.team_overrides.items():
        target = remap.get(int(tid), int(tid))
        df.loc[df["track_id"] == target, "team"] = team

    return df.reset_index(drop=True)


def _attack_map(match: dict) -> dict[str, str]:
    return {
        d["team"]: d["per_half"].get("1", "+x")
        for d in match.get("attack_directions", [])
    } or {"A": "+x", "B": "-x"}


def rebuild_corrected(src_dir: str | Path, corr: Corrections,
                      out_dir: str | Path | None = None) -> Path:
    """读取 src_dir 的产出，应用校正并重建，写入 out_dir（默认 <src>_corrected）。"""
    src = Path(src_dir)
    out = Path(out_dir) if out_dir else src.parent / f"{src.name}_corrected"
    match = json.loads((src / "match.json").read_text(encoding="utf-8"))
    tracks = pd.read_parquet(src / "tracks.parquet")

    corrected = apply_corrections(tracks, corr)
    fps = match["video"].get("analysis_fps") or match["video"]["fps"]
    attack_map = _attack_map(match)
    pitch = load_pitch()

    players, heatmaps = build_players_doc(
        match["match_id"], corrected, fps, MetricsConfig(), attack_map, pitch
    )
    video_meta = VideoMeta(**match["video"])
    new_match = build_match_meta(match["match_id"], video_meta, attack_map,
                                 pitch, match.get("pipeline_version", "0.1.0"))
    write_outputs(out, new_match, players, EventsDoc(match_id=match["match_id"]),
                  corrected, heatmaps, write_heatmaps=True)
    (out / "corrections.json").write_text(corr.model_dump_json(indent=2), encoding="utf-8")
    return out
