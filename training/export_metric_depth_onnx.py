#!/usr/bin/env python3
"""
Exportiert `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` als
statisches ONNX-Modell (`1x3x308x308`, Opset 17) für maximale Geschwindigkeit
mit `onnxruntime-directml` auf AMD RX 5700 XT (DirectX 12).
"""

import sys
import time
from pathlib import Path

sys.modules["accelerate"] = None  # Umgeht defektes pyOpenSSL/boto3 in accelerate

import numpy as np
import torch
from transformers.models.depth_anything.modeling_depth_anything import (
    DepthAnythingForDepthEstimation,
)


MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
OUT_DIR = Path("local_llm/models/depth_v2_metric_outdoor_small")
INPUT_SIZE = 308  # 22 * 14 (DINOv2 Patch-Größe), idealer Sweetspot für 15-30 Hz auf RX 5700 XT


class _MetricDepthWrapper(torch.nn.Module):
    def __init__(self, hf_model: torch.nn.Module) -> None:
        super().__init__()
        self.model = hf_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=pixel_values)
        return out.predicted_depth


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT_DIR / f"model_{INPUT_SIZE}.onnx"
    print(f"Lade {MODEL_ID} ...")
    hf_model = DepthAnythingForDepthEstimation.from_pretrained(MODEL_ID)
    hf_model.eval()
    wrapper = _MetricDepthWrapper(hf_model).eval()

    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
    print(f"Exportiere statisches ONNX nach {onnx_path} ...")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(onnx_path),
            input_names=["pixel_values"],
            output_names=["predicted_depth"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"ONNX exportiert ({onnx_path.stat().st_size / 1e6:.1f} MB).")

    # Schneller DirectML-Benchmark
    import onnxruntime as ort

    providers = ort.get_available_providers()
    print("Verfügbare ORT Provider:", providers)
    use_prov = ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in providers else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=use_prov)
    print("Aktive Session-Provider:", sess.get_providers())
    inp = np.random.randn(1, 3, INPUT_SIZE, INPUT_SIZE).astype(np.float32)
    # Warmup
    for _ in range(2):
        y = sess.run(None, {"pixel_values": inp})[0]
    times = []
    for _ in range(8):
        t0 = time.monotonic()
        y = sess.run(None, {"pixel_values": inp})[0]
        times.append((time.monotonic() - t0) * 1000.0)
    print(
        f"Benchmark ({use_prov[0]}): shape={y.shape}, min={y.min():.2f}m, max={y.max():.2f}m, "
        f"median={np.median(times):.1f} ms ({1000.0/np.median(times):.1f} FPS)"
    )


if __name__ == "__main__":
    main()
