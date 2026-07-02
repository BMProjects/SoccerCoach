"""TrackNet 足球检测（多帧时序小目标检测），作为 YOLO 之外的可选球检测后端。

TrackNet 用连续多帧堆叠输入，输出球位置热图，专治高速/模糊/小目标的球——比单帧
通用检测器更适合足球。架构与 TrackNetV3（qaz812345/TrackNetV3）一致，故可直接加载
其权重（`in_dim=3*seq` RGB 帧堆叠，`out_dim=seq` 每帧一张热图，输入 288×512）。

权重需开发者手动下载（见 README / 项目规划文档）；缺权重时给出明确报错。
本模块依赖 torch，仅在选用 tracknet 后端时由 runner 延迟导入。
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn


class _Conv2DBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, 3, padding="same", bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class _Double2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv_1 = _Conv2DBlock(in_dim, out_dim)
        self.conv_2 = _Conv2DBlock(out_dim, out_dim)

    def forward(self, x):
        return self.conv_2(self.conv_1(x))


class _Triple2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv_1 = _Conv2DBlock(in_dim, out_dim)
        self.conv_2 = _Conv2DBlock(out_dim, out_dim)
        self.conv_3 = _Conv2DBlock(out_dim, out_dim)

    def forward(self, x):
        return self.conv_3(self.conv_2(self.conv_1(x)))


class TrackNet(nn.Module):
    """TrackNetV3 U-Net（层名与官方权重一致，便于 load_state_dict）。"""

    def __init__(self, in_dim: int = 9, out_dim: int = 3):
        super().__init__()
        self.down_block_1 = _Double2DConv(in_dim, 64)
        self.down_block_2 = _Double2DConv(64, 128)
        self.down_block_3 = _Triple2DConv(128, 256)
        self.bottleneck = _Triple2DConv(256, 512)
        self.up_block_1 = _Triple2DConv(768, 256)
        self.up_block_2 = _Double2DConv(384, 128)
        self.up_block_3 = _Double2DConv(192, 64)
        self.predictor = nn.Conv2d(64, out_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = self.down_block_1(x)
        x = nn.MaxPool2d(2, 2)(x1)
        x2 = self.down_block_2(x)
        x = nn.MaxPool2d(2, 2)(x2)
        x3 = self.down_block_3(x)
        x = nn.MaxPool2d(2, 2)(x3)
        x = self.bottleneck(x)
        x = torch.cat([nn.Upsample(scale_factor=2)(x), x3], dim=1)
        x = self.up_block_1(x)
        x = torch.cat([nn.Upsample(scale_factor=2)(x), x2], dim=1)
        x = self.up_block_2(x)
        x = torch.cat([nn.Upsample(scale_factor=2)(x), x1], dim=1)
        x = self.up_block_3(x)
        return self.sigmoid(self.predictor(x))


def heatmap_peak(hm: np.ndarray, thresh: float) -> tuple[float, float, float] | None:
    """从热图取峰值点，返回 (x, y, conf)（热图坐标）；低于阈值返回 None。"""
    mx = float(hm.max())
    if mx < thresh:
        return None
    iy, ix = np.unravel_index(int(hm.argmax()), hm.shape)
    return float(ix), float(iy), mx


class TrackNetBallDetector:
    """滑动窗口喂 seq 帧 → 热图 → 球位置（原始帧坐标）。"""

    def __init__(self, weights: str, gray: bool = False, in_dim: int | None = None,
                 out_dim: int | None = None, input_hw: tuple[int, int] = (288, 512),
                 heatmap_thresh: float = 0.5, device: str | None = None):
        wp = Path(weights)
        if not wp.exists():
            raise FileNotFoundError(
                f"未找到 TrackNet 权重: {weights}\n"
                "请手动下载 TrackNetV3 权重（架构见 github.com/qaz812345/TrackNetV3），"
                "或使用足球训练版，放到该路径；也可在 configs/model.yaml 改 ball_backend: yolo。")
        ck = torch.load(wp, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        in_dim = in_dim or int(sd["down_block_1.conv_1.conv.weight"].shape[1])
        out_dim = out_dim or int(sd["predictor.weight"].shape[0])
        self.model = TrackNet(in_dim, out_dim)
        self.model.load_state_dict(sd)
        self.model.eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        ch = 1 if gray else 3
        self.seq = max(1, in_dim // ch)
        self.gray = gray
        self.H, self.W = input_hw
        self.thr = float(heatmap_thresh)
        self.buf: deque = deque(maxlen=self.seq)

    def _prep(self, frame):
        import cv2
        img = cv2.resize(frame, (self.W, self.H))
        if self.gray:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., None]
        else:
            img = img[:, :, ::-1]  # BGR->RGB
        return np.ascontiguousarray(img).astype(np.float32) / 255.0

    @torch.no_grad()
    def detect(self, frame) -> tuple[float, float, float] | None:
        """输入当前帧，返回 (x_img, y_img, conf) 于原始帧坐标；窗口未满或无球返回 None。"""
        h0, w0 = frame.shape[:2]
        self.buf.append(self._prep(frame))
        if len(self.buf) < self.seq:
            return None
        stack = np.concatenate(list(self.buf), axis=2)  # H,W,(seq*ch)
        x = torch.from_numpy(stack.transpose(2, 0, 1)[None]).to(self.device)
        out = self.model(x)[0]                          # (out_dim,H,W)
        hm = out[-1].detach().cpu().numpy()             # 当前帧对应热图
        peak = heatmap_peak(hm, self.thr)
        if peak is None:
            return None
        hx, hy, conf = peak
        return hx / self.W * w0, hy / self.H * h0, conf
