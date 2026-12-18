#!/usr/bin/env python3
"""
Exportiert `yolo11s-seg.pt` (oder ein eigenes trainiertes `yolo11s-p2-seg.pt`)
als statisches ONNX-Modell (`1x3x640x640`, Opset 17) für DirectML auf der AMD RX 5700 XT
und misst direkt die Live-GPU-Latenz.
"""

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11s-seg.pt", help="Eingangs-PT-Gewichte")
    ap.add_argument("--imgsz", type=int, default=640, help="Statische ONNX-Auflösung")
    ap.add_argument("--out", default="local_llm/models/yolo_seg/yolo11s-seg.onnx", help="Ziel-ONNX")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Lade {args.weights} ...")
    model = YOLO(args.weights)
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=False, simplify=False))
    shutil.copy2(exported, out_path)
    print(f"YOLO-seg ONNX gespeichert: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")

    import onnxruntime as ort

    providers = ort.get_available_providers()
    use_prov = ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in providers else ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(out_path), sess_options=opts, providers=use_prov)
    inp_name = sess.get_inputs()[0].name
    x = np.random.rand(1, 3, args.imgsz, args.imgsz).astype(np.float32)
    for _ in range(2):
        outs = sess.run(None, {inp_name: x})
    times = []
    for _ in range(10):
        t0 = time.monotonic()
        outs = sess.run(None, {inp_name: x})
        times.append((time.monotonic() - t0) * 1000.0)
    print(
        f"YOLO-seg Benchmark ({use_prov[0]}): outputs={[o.shape for o in outs]}, "
        f"median={np.median(times):.1f} ms ({1000.0/np.median(times):.1f} FPS)"
    )


if __name__ == "__main__":
    main()
