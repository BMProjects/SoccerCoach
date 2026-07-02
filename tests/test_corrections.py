import pandas as pd

from soccercoach.corrections import Corrections, apply_corrections


def _tracks():
    rows = []
    for tid, team, n in [(1, "A", 5), (2, "A", 5), (3, "B", 5), (9, "A", 2)]:
        for f in range(n):
            rows.append({"frame": f, "track_id": tid, "team": team,
                         "x_pitch": 0.0, "y_pitch": 0.0, "role": "player"})
    return pd.DataFrame(rows)


def test_merge_relabels_to_min_id():
    df = _tracks()
    corr = Corrections(match_id="m", merges=[[1, 2]])
    out = apply_corrections(df, corr)
    assert 2 not in out["track_id"].unique()
    assert (out["track_id"] == 1).sum() == 10  # 5 + 5


def test_team_override():
    df = _tracks()
    corr = Corrections(match_id="m", team_overrides={"3": "A"})
    out = apply_corrections(df, corr)
    assert set(out.loc[out["track_id"] == 3, "team"]) == {"A"}


def test_drop_removes_track():
    df = _tracks()
    corr = Corrections(match_id="m", drops=[9])
    out = apply_corrections(df, corr)
    assert 9 not in out["track_id"].unique()
    assert len(out) == 15


def test_override_follows_merge_target():
    # 覆盖被合并的 id，应作用到合并后的目标 id
    df = _tracks()
    corr = Corrections(match_id="m", merges=[[1, 2]], team_overrides={"2": "B"})
    out = apply_corrections(df, corr)
    assert set(out.loc[out["track_id"] == 1, "team"]) == {"B"}


def test_apply_does_not_mutate_input():
    df = _tracks()
    before = df["track_id"].tolist()
    apply_corrections(df, Corrections(match_id="m", merges=[[1, 2]]))
    assert df["track_id"].tolist() == before
