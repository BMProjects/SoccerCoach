"""导出数据契约的 JSON Schema 到 schemas/（审核补强 #3）。

    uv run python scripts/export_schemas.py
"""

from __future__ import annotations

import json
from pathlib import Path

from soccercoach.contracts import EventsDoc, MatchMeta, PlayersDoc, RunManifest

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas"

MODELS = {
    "match": MatchMeta,
    "players": PlayersDoc,
    "events": EventsDoc,
    "run_manifest": RunManifest,
}


def main() -> None:
    SCHEMA_DIR.mkdir(exist_ok=True)
    for name, model in MODELS.items():
        schema = model.model_json_schema()
        (SCHEMA_DIR / f"{name}.schema.json").write_text(
            json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[schema] {name}.schema.json")


if __name__ == "__main__":
    main()
