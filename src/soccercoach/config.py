"""配置加载工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(name: str) -> dict[str, Any]:
    """按名称加载 configs/ 下的 yaml（name 不含扩展名）。"""
    return load_yaml(CONFIG_DIR / f"{name}.yaml")
