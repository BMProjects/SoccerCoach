import json

from soccercoach.contracts import EventsDoc, MatchMeta, PlayersDoc, VideoMeta
from soccercoach.metrics import MetricsConfig
from soccercoach.pipeline.build_json import (
    build_match_meta,
    build_players_doc,
    write_outputs,
)
from soccercoach.scoring import ROLE_TEMPLATES
from soccercoach.synth import generate_match_tracks

ATTACK_MAP = {"A": "+x", "B": "-x"}


def test_role_template_weights_sum_to_one():
    for role, weights in ROLE_TEMPLATES.items():
        assert abs(sum(weights.values()) - 1.0) < 1e-9, role


def test_contracts_json_schema_generation():
    for model in (MatchMeta, PlayersDoc, EventsDoc):
        schema = model.model_json_schema()
        assert "properties" in schema


def test_synthetic_end_to_end(tmp_path):
    tracks = generate_match_tracks(duration_s=20.0, fps=25.0, seed=1)
    assert tracks["track_id"].nunique() == 22

    players, heatmaps = build_players_doc(
        "demo_test", tracks, 25.0, MetricsConfig(), ATTACK_MAP
    )
    assert isinstance(players, PlayersDoc)
    assert len(players.players) == 22

    for p in players.players:
        assert p.physical.distance_m is not None and p.physical.distance_m >= 0
        assert p.rating is not None
        assert p.rating.total is not None
        # 分维度贡献之和约等于总分
        s = sum(c.contribution for c in p.rating.contributions)
        assert abs(s - p.rating.total) < 0.5
        assert p.confidence.metric_reliability is not None

    video_meta = VideoMeta(path="<synthetic>", fps=25.0, width=1280, height=720,
                           duration_s=20.0)
    match = build_match_meta("demo_test", video_meta, ATTACK_MAP)
    events = EventsDoc(match_id="demo_test")
    write_outputs(tmp_path, match, players, events, tracks, heatmaps,
                  write_heatmaps=False)

    # 回读校验
    loaded = json.loads((tmp_path / "players.json").read_text(encoding="utf-8"))
    assert loaded["match_id"] == "demo_test"
    assert len(loaded["players"]) == 22
    assert (tmp_path / "tracks.parquet").exists()
    reloaded = PlayersDoc.model_validate(loaded)
    assert len(reloaded.players) == 22
