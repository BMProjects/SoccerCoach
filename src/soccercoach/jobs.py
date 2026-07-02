"""后台分析任务的状态文件（解耦 UI 与计算，切页/刷新不丢结果）。

分析在独立子进程中运行（见 scripts/run_pipeline.py），进度写入
data/outputs/.jobs/<match_id>.json；前端只读该文件展示进度，互不阻塞。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

JOBS_DIR = Path("data/outputs/.jobs")


def _p(match_id: str) -> Path:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    return JOBS_DIR / f"{match_id}.json"


def write_status(match_id: str, **kw) -> None:
    kw["match_id"] = match_id
    kw["updated"] = time.time()
    _p(match_id).write_text(json.dumps(kw, ensure_ascii=False), encoding="utf-8")


def read_status(match_id: str) -> dict | None:
    p = _p(match_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def clear_status(match_id: str) -> None:
    _p(match_id).unlink(missing_ok=True)
