#!/usr/bin/env python3
"""
Exportiert `nvidia/segformer-b0-finetuned-ade-512-512` (150 Outdoor-/Umgebungsklassen:
Straße, Gehweg, Gras/Boden, Bäume, Hecken, Häuser/Wände, Zäune, Masten, Wasser, Autos, Personen, Himmel)
als ultra-schnelles statisches ONNX-Modell für AMD RX 5700 XT DirectML (~8-15 ms!).
"""

import json
import sys
import time
from pathlib import Path

sys.modules["accelerate"] = None  # Umgeht defektes pyOpenSSL/boto3 in accelerate

import numpy as np
import torch
from transformers.models.segformer.modeling_segformer import SegformerForSemanticSegmentation


MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
OUT_DIR = Path("local_llm/models/segformer_b0_ade20k")
INPUT_SIZE = 512


class _SegFormerWrapper(torch.nn.Module):
    def __init__(self, m: torch.nn.Module) -> None:
        super().__init__()
        self.model = m

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).logits  # (1, 150, H/4, W/4)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT_DIR / f"segformer_b0_ade_{INPUT_SIZE}.onnx"
    meta_path = OUT_DIR / "id2label.json"

    print(f"Lade {MODEL_ID} ...")
    hf_model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
    hf_model.eval()
    id2label = {int(k): str(v) for k, v in hf_model.config.id2label.items()}
    meta_path.write_text(json.dumps(id2label, indent=2, ensure_ascii=False), encoding="utf-8")

    wrapper = _SegFormerWrapper(hf_model).eval()
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)

    print(f"Exportiere statisches ONNX ({INPUT_SIZE}x{INPUT_SIZE}) nach {onnx_path} ...")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(onnx_path),
            input_names=["pixel_values"],
            output_names=["logits"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"ONNX exportiert ({onnx_path.stat().st_size / 1e6:.1f} MB).")

    import onnxruntime as ort

    providers = ort.get_available_providers()
    use_prov = ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in providers else ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=use_prov)
    x = np.random.randn(1, 3, INPUT_SIZE, INPUT_SIZE).astype(np.float32)
    for _ in range(2):
        y = sess.run(None, {"pixel_values": x})[0]
    times = []
    for _ in range(10):
        t0 = time.monotonic()
        y = sess.run(None, {"pixel_values": x})[0]
        times.append((time.monotonic() - t0) * 1000.0)
    print(
        f"SegFormer-B0 Benchmark ({use_prov[0]}): logits={y.shape}, "
        f"median={np.median(times):.1f} ms ({1000.0/np.median(times):.1f} FPS)"
    )


if __name__ == "__main__":
    main()
