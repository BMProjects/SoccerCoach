import numpy as np
import pytest

torch = pytest.importorskip("torch")  # 无 torch（未装 [cv]）时跳过整个文件

from soccercoach.pipeline.tracknet import TrackNet, heatmap_peak  # noqa: E402


def test_tracknet_forward_shape():
    # TrackNetV3 标准配置：3 帧 RGB (in_dim=9) -> 3 张热图 (out_dim=3)，288x512
    model = TrackNet(in_dim=9, out_dim=3).eval()
    with torch.no_grad():
        out = model(torch.rand(1, 9, 288, 512))
    assert tuple(out.shape) == (1, 3, 288, 512)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0  # sigmoid


def test_tracknet_gray_in_dim3():
    model = TrackNet(in_dim=3, out_dim=3).eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 288, 512))
    assert out.shape[1] == 3


def test_heatmap_peak_locates_max():
    hm = np.zeros((288, 512), dtype=np.float32)
    hm[100, 200] = 0.9
    peak = heatmap_peak(hm, thresh=0.5)
    assert peak is not None
    x, y, conf = peak
    assert (x, y) == (200.0, 100.0) and abs(conf - 0.9) < 1e-6


def test_heatmap_peak_below_threshold():
    hm = np.full((10, 10), 0.2, dtype=np.float32)
    assert heatmap_peak(hm, thresh=0.5) is None
