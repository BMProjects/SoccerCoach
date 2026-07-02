"""运行清单工具（审核补强 #9）：hash、代码版本、耗时收集。"""

from __future__ import annotations

import hashlib
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from .contracts import ModuleTiming, RunManifest


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while data := f.read(chunk):
            h.update(data)
    return h.hexdigest()


def code_version() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


class ManifestBuilder:
    """收集各模块耗时与警告/错误，最终产出 RunManifest。"""

    def __init__(self, match_id: str, input_video: str, pipeline_version: str = "0.1.0"):
        self._m = RunManifest(
            match_id=match_id,
            input_video=input_video,
            code_version=code_version(),
            pipeline_version=pipeline_version,
        )

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        ok, msg = True, None
        try:
            yield
        except Exception as e:  # 记录后继续抛出
            ok, msg = False, str(e)
            self._m.errors.append(f"{name}: {e}")
            raise
        finally:
            self._m.timings.append(
                ModuleTiming(module=name, seconds=round(time.perf_counter() - t0, 3),
                             ok=ok, message=msg)
            )

    def warn(self, msg: str) -> None:
        self._m.warnings.append(msg)

    def set_video_info(self, sha256: str | None, fps: float, resolution: str) -> None:
        self._m.input_sha256 = sha256
        self._m.fps = fps
        self._m.resolution = resolution

    def set_config(self, cfg: dict) -> None:
        self._m.config_snapshot = cfg

    def set_weights(self, weights: dict[str, str]) -> None:
        self._m.model_weights = weights

    def build(self) -> RunManifest:
        return self._m
