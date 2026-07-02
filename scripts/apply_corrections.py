"""应用人工校正并重建产出（可复现）。

    uv run python scripts/apply_corrections.py \
        --match-dir data/outputs/soccer_real_reid \
        --corrections data/outputs/soccer_real_reid/corrections.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from soccercoach.corrections import Corrections, rebuild_corrected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-dir", required=True)
    ap.add_argument("--corrections", help="corrections.json（默认取 match-dir 下的）")
    args = ap.parse_args()

    corr_path = Path(args.corrections or Path(args.match_dir) / "corrections.json")
    corr = Corrections.model_validate(json.loads(corr_path.read_text(encoding="utf-8")))
    out = rebuild_corrected(args.match_dir, corr)
    print(f"[done] 校正重建 -> {out}")


if __name__ == "__main__":
    main()
