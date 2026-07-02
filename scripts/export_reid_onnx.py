"""把足球专用 OSNet ReID（torchreid .pth.tar）导出为 ONNX，供 ultralytics AutoBackend。

直接按文件路径导入自包含的 torchreid osnet.py（绕开 torchreid 包 __init__ 的重依赖），
手动加载 state_dict。ONNX 输出 512-d 特征；ultralytics ReID(AutoBackend) 用方形 crop 喂入。

    uv run --extra cv python scripts/export_reid_onnx.py
"""

from __future__ import annotations

import glob
import importlib.util

import torch

SRC = "weights/football_osnet_x1_0.pth.tar"
DST = "weights/football_osnet.onnx"
NUM_CLASSES = 751
IMGSZ = 256  # ultralytics ReID 用方形 crop


def _load_osnet_module():
    path = glob.glob(".venv/**/torchreid/reid/models/osnet.py", recursive=True)[0]
    spec = importlib.util.spec_from_file_location("osnet_arch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    osnet = _load_osnet_module()
    model = osnet.osnet_x1_0(num_classes=NUM_CLASSES, pretrained=False)

    ck = torch.load(SRC, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"加载权重: missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    dummy = torch.randn(1, 3, IMGSZ, IMGSZ)
    with torch.no_grad():
        out = model(dummy)
    print(f"eval 前向输出维度: {tuple(out.shape)}")  # 期望 (1, 512)

    torch.onnx.export(
        model, dummy, DST,
        input_names=["images"], output_names=["embeddings"],
        dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
        opset_version=12, dynamo=False,
    )
    print(f"[done] 导出 {DST}")


if __name__ == "__main__":
    main()
