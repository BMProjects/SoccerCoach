"""M1 视频预处理：探测元数据、preflight 质量门槛、按目标 fps 取帧。

仅依赖 OpenCV（本机无 ffmpeg），不走 subprocess。
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass
class VideoProbe:
    path: str
    fps: float
    width: int
    height: int
    frame_count: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


def frame_step(src_fps: float, target_fps: float | None) -> int:
    """抽帧步长（整数）。target 为 None 时不抽帧。"""
    return max(1, round(src_fps / target_fps)) if target_fps else 1


def effective_fps(src_fps: float, target_fps: float | None) -> float:
    """整数抽帧后的实际帧率（用于正确的速度/距离换算）。"""
    return src_fps / frame_step(src_fps, target_fps)


def probe_video(path: str | Path) -> VideoProbe:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频: {path}")
    probe = VideoProbe(
        path=str(path),
        fps=float(cap.get(cv2.CAP_PROP_FPS)) or 25.0,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    return probe


def preflight(probe: VideoProbe, req: dict) -> tuple[bool, list[str], list[str]]:
    """输入质量门槛校验（审核补强 #1）。返回 (通过, 错误列表, 警告列表)。"""
    errors: list[str] = []
    warnings: list[str] = []

    if probe.width < req.get("min_width", 0) or probe.height < req.get("min_height", 0):
        errors.append(
            f"分辨率 {probe.width}x{probe.height} 低于要求 "
            f"{req.get('min_width')}x{req.get('min_height')}"
        )
    allowed_fps = req.get("allowed_fps", [])
    if allowed_fps and round(probe.fps) not in allowed_fps:
        errors.append(f"fps={probe.fps:.1f} 不在允许集合 {allowed_fps}")
    if probe.duration_s < req.get("min_duration_s", 0):
        errors.append(
            f"时长 {probe.duration_s:.1f}s 短于最短可用 {req.get('min_duration_s')}s"
        )

    warnings.append(
        "远景比例/镜头切换/球场线充分性需人工确认（当前 preflight 不做内容级检测）"
    )
    return (len(errors) == 0, errors, warnings)


def iter_frames(
    path: str | Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    target_fps: float | None = None,
) -> Iterator[tuple[int, cv2.typing.MatLike]]:
    """在 [start_s, end_s) 内按 target_fps 抽帧，产出 (输出帧序号, 图像)。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频: {path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    step = frame_step(src_fps, target_fps)

    start_idx = int(start_s * src_fps)
    end_idx = int(end_s * src_fps) if end_s is not None else int(1e12)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

    src_idx = start_idx
    out_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or src_idx >= end_idx:
            break
        if (src_idx - start_idx) % step == 0:
            yield out_idx, frame
            out_idx += 1
        src_idx += 1
    cap.release()
