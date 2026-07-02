"""前端唯一数据源的 Pydantic 数据契约（审核补强 #3、#4）。

设计要点：
- frame 与 timestamp_s 同时保留，timestamp_s = frame / fps（片段起点对齐）。
- 坐标原点=球场中心，单位米；速度单位 km/h（展示值），距离米。
- 置信度拆分为多个字段，语义各异，不合并（审核补强 #4）。
- 缺失值策略：数值缺失用 None（JSON null）；parquet 逐帧表用 NaN。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# 置信度（拆分，语义各异）
# --------------------------------------------------------------------------- #


class Confidence(BaseModel):
    """各来源置信度，取值 [0, 1]，缺失为 None。

    - det_conf: YOLO 检测框置信度（单帧感知质量）。
    - track_conf: 轨迹连续性（1 - id_switch / 出现帧占比 等聚合）。
    - team_conf: 队伍归属投票一致度。
    - homography_conf: 该球员坐标所依赖标定的可靠度（重投影误差反推）。
    - metric_reliability: 跑动/速度指标可靠度，主要由 homography 与 track 连续性决定，
      **不与 det_conf 混淆**（审核补强 #4）。
    - event_conf: 事件候选置信度。
    """

    det_conf: float | None = None
    track_conf: float | None = None
    team_conf: float | None = None
    homography_conf: float | None = None
    metric_reliability: float | None = None
    event_conf: float | None = None


# --------------------------------------------------------------------------- #
# 比赛 / 视频 / 球场元数据
# --------------------------------------------------------------------------- #


class VideoMeta(BaseModel):
    path: str
    sha256: str | None = None
    fps: float
    analysis_fps: float | None = None  # 整数抽帧后的有效帧率（tracks.frame 的实际节奏）
    width: int
    height: int
    duration_s: float
    segment_start_s: float = 0.0
    segment_end_s: float | None = None


class PitchSpec(BaseModel):
    length_m: float = 105.0
    width_m: float = 68.0
    origin: Literal["center", "corner"] = "center"
    distance_unit: str = "m"
    speed_unit: str = "km/h"


class AttackDirection(BaseModel):
    """每队每半场的进攻方向（用于"朝对方球门"类指标的归一化）。

    值为 "+x" 或 "-x"：球队在该半场从原点指向的进攻方向。
    half 键为字符串 "1"/"2"。
    """

    team: str
    per_half: dict[str, Literal["+x", "-x"]] = Field(default_factory=dict)


class MatchMeta(BaseModel):
    match_id: str
    video: VideoMeta
    pitch: PitchSpec = Field(default_factory=PitchSpec)
    teams: list[str] = Field(default_factory=lambda: ["A", "B"])
    attack_directions: list[AttackDirection] = Field(default_factory=list)
    coordinate_system: str = (
        "origin=pitch_center; x in [-L/2,L/2] along length; "
        "y in [-W/2,W/2] along width; meters"
    )
    pipeline_version: str = "0.1.0"
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# --------------------------------------------------------------------------- #
# 球员记录
# --------------------------------------------------------------------------- #


class Position(BaseModel):
    x: float
    y: float


class PhysicalMetrics(BaseModel):
    distance_m: float | None = None
    top_speed_kmh: float | None = None
    avg_speed_kmh: float | None = None
    sprints: int | None = None
    high_intensity_runs: int | None = None
    accelerations: int | None = None
    distance_by_zone_m: dict[str, float] = Field(default_factory=dict)
    avg_position: Position | None = None
    coverage_area_m2: float | None = None


class PerformanceMetrics(BaseModel):
    xt_sum: float | None = None
    actions: int | None = None
    danger_zone_entries: int | None = None


class RatingDimensions(BaseModel):
    """分维度评分（0-100），P1 为透明规则权重结果（审核补强 #5）。"""

    movement: float | None = None
    attack_involvement: float | None = None
    defense_involvement: float | None = None
    space_value: float | None = None
    reliability: float | None = None


class ContributionItem(BaseModel):
    feature: str
    weight: float
    normalized_value: float
    contribution: float


class Rating(BaseModel):
    role_template: str
    score_by_dim: RatingDimensions
    total: float | None = None
    method: Literal["transparent_weighted", "xgboost_shap"] = "transparent_weighted"
    contributions: list[ContributionItem] = Field(default_factory=list)
    disclaimer: str = (
        "演示性评级，基于单场视频与透明规则权重；受样本量、标定与追踪质量影响，"
        "不作选拔/引援的唯一依据，最终由球探/教练决定。"
    )


class PlayerRecord(BaseModel):
    track_id: int
    team: str
    jersey_number: int | None = None
    name: str | None = None
    role_guess: str | None = None
    minutes_observed: float | None = None
    physical: PhysicalMetrics = Field(default_factory=PhysicalMetrics)
    performance: PerformanceMetrics = Field(default_factory=PerformanceMetrics)
    rating: Rating | None = None
    confidence: Confidence = Field(default_factory=Confidence)
    heatmap_ref: str | None = None
    clip_refs: list[str] = Field(default_factory=list)


class PlayersDoc(BaseModel):
    match_id: str
    players: list[PlayerRecord] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# 事件候选（P1 仅展示）
# --------------------------------------------------------------------------- #


class EventRecord(BaseModel):
    type: Literal["touch", "pass", "shot", "tackle", "danger_entry", "press"]
    frame: int
    timestamp_s: float
    x_pitch: float | None = None
    y_pitch: float | None = None
    actor_track_id: int | None = None
    confidence: Confidence = Field(default_factory=Confidence)
    verified: bool = False


class EventsDoc(BaseModel):
    match_id: str
    events: list[EventRecord] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# 运行清单（可复现性，审核补强 #9）
# --------------------------------------------------------------------------- #


class ModuleTiming(BaseModel):
    module: str
    seconds: float
    ok: bool = True
    message: str | None = None


class RunManifest(BaseModel):
    match_id: str
    input_video: str
    input_sha256: str | None = None
    fps: float | None = None
    resolution: str | None = None
    model_weights: dict[str, str] = Field(default_factory=dict)
    config_snapshot: dict = Field(default_factory=dict)
    code_version: str | None = None
    pipeline_version: str = "0.1.0"
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    timings: list[ModuleTiming] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
