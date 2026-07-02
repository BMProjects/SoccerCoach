"""后处理 track 合并（缝合广播机位下断裂的轨迹碎片）。

把时空连续、同队的两段轨迹缝起来：B 在 A 结束后不久出现，且两端点在球场上的
距离与间隔时间下的可达位移一致。贪心链式合并，用并查集重标 track_id。
基于球场坐标（米），故须在 M5 映射之后调用。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _find(parent: dict[int, int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def merge_fragments(
    df: pd.DataFrame,
    fps: float,
    max_gap_s: float = 1.2,
    max_speed_ms: float = 9.0,
    slack_m: float = 3.0,
) -> tuple[pd.DataFrame, int]:
    """缝合轨迹碎片，返回 (重标 track_id 后的 df, 合并次数)。

    条件：后继 track 起点帧 > 前驱终点帧，间隔 <= max_gap_s，同队，且端点球场距离
    <= max_speed_ms * 间隔秒 + slack_m。贪心按可达性最近优先。
    """
    if df.empty:
        return df, 0

    max_gap_frames = max_gap_s * fps
    # 每 track 的起止帧、端点位置、队伍
    g = df.sort_values("frame").groupby("track_id")
    summary = {}
    for tid, grp in g:
        summary[int(tid)] = {
            "start": int(grp["frame"].iloc[0]),
            "end": int(grp["frame"].iloc[-1]),
            "start_xy": grp[["x_pitch", "y_pitch"]].iloc[0].to_numpy(),
            "end_xy": grp[["x_pitch", "y_pitch"]].iloc[-1].to_numpy(),
            "team": grp["team"].iloc[0],
        }

    parent = {t: t for t in summary}
    used_succ: set[int] = set()
    merges = 0

    # 按终点帧升序处理前驱
    for a in sorted(summary, key=lambda t: summary[t]["end"]):
        sa = summary[a]
        best, best_cost = None, np.inf
        for b in summary:
            sb = summary[b]
            if b in used_succ or _find(parent, b) == _find(parent, a):
                continue
            gap = sb["start"] - sa["end"]
            if gap <= 0 or gap > max_gap_frames or sb["team"] != sa["team"]:
                continue
            gap_t = gap / fps
            d = float(np.hypot(*(sb["start_xy"] - sa["end_xy"])))
            if d <= max_speed_ms * gap_t + slack_m and d < best_cost:
                best, best_cost = b, d
        if best is not None:
            parent[_find(parent, best)] = _find(parent, a)
            used_succ.add(best)
            merges += 1

    df = df.copy()
    df["track_id"] = df["track_id"].map(lambda t: _find(parent, int(t)))
    return df, merges
