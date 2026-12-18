#!/usr/bin/env python3
"""
2-Stufen Hybrid-Training (85/15) + DirectML-ONNX-Export für `YOLO11s-p2-seg` (WP 1).

Empfohlene Ausführung auf Cloud-GPU (Google Colab Pro / Kaggle / RunPod RTX 4090 / A100):
  1) Phase 1 (Pretraining auf VisDrone + 5k-10k AirSimNH):
       python training/train_hybrid_p2_seg.py --data dataset/hybrid_p2_seg/hybrid_data.yaml --imgsz 1280 --epochs 80
  2) Phase 2 (Fine-Tuning auf 10-15% echten Mavic-Pro-Frames, lr0=0.001, close_mosaic=10):
       python training/train_hybrid_p2_seg.py --data dataset/hybrid_p2_seg/hybrid_data.yaml --real-data dataset/real_frames/data.yaml --imgsz 960
  3) Ergebnis `yolo11s-p2-seg.onnx` (statisch 640x640, Opset 17) nach
     `local_llm/models/yolo_seg/yolo11s-p2-seg.onnx` kopieren -> VisionTracker nutzt es automatisch auf RX 5700 XT!
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description="Hybrid-Training für YOLO11s-p2-seg + DirectML ONNX Export")
    ap.add_argument("--cfg", default="training/yolo11s-p2-seg.yaml", help="P2-Seg Architektur YAML")
    ap.add_argument("--pretrained", default="yolo11s-seg.pt", help="Transfer-Learning Startgewichte")
    ap.add_argument("--data", required=True, help="Hybrid data.yaml (VisDrone + AirSimNH)")
    ap.add_argument("--real-data", default="", help="Optional: Reale Mavic-Pro-Frames data.yaml für Phase-2 Fine-Tuning")
    ap.add_argument("--imgsz", type=int, default=960, help="Trainingsauflösung (960 oder 1280)")
    ap.add_argument("--epochs", type=int, default=60, help="Epochen Phase 1")
    ap.add_argument("--ft-epochs", type=int, default=25, help="Epochen Phase 2 (Real-Fine-Tuning)")
    ap.add_argument("--batch", type=int, default=8, help="Batch-Größe (je nach VRAM)")
    ap.add_argument("--export-imgsz", type=int, default=640, help="Statische Live-ONNX-Größe für RX 5700 XT DirectML")
    ap.add_argument("--out-onnx", default="local_llm/models/yolo_seg/yolo11s-p2-seg.onnx", help="Ziel-ONNX")
    args = ap.parse_args()

    # Phase 1: Pretraining auf VisDrone + AirSimNH Synthetik
    print(f"=== PHASE 1: P2-Seg Hybrid-Training ({args.cfg}, imgsz={args.imgsz}, epochs={args.epochs}) ===")
    model = YOLO(args.cfg).load(args.pretrained)
    res1 = model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        retina_masks=True,
        mosaic=1.0,
        close_mosaic=10,
        degrees=15.0,
        scale=0.5,
        hsv_h=0.02,
        hsv_s=0.6,
        hsv_v=0.4,
        project="runs/aerial_p2_seg",
        name="stage1_hybrid",
        exist_ok=True,
    )
    best_pt = Path(res1.save_dir) / "weights" / "best.pt"

    # Phase 2: Optionales Real-Domain Fine-Tuning (10-15% echte Drohnen-Frames, lr0=0.001, close_mosaic=10)
    if args.real_data and Path(args.real_data).exists():
        print(f"=== PHASE 2: Real-Frame Fine-Tuning ({args.real_data}, lr0=0.001, close_mosaic=10) ===")
        ft_model = YOLO(str(best_pt))
        res2 = ft_model.train(
            data=args.real_data,
            imgsz=args.imgsz,
            epochs=args.ft_epochs,
            batch=args.batch,
            lr0=0.001,
            lrf=0.05,
            retina_masks=True,
            close_mosaic=10,
            project="runs/aerial_p2_seg",
            name="stage2_real_ft",
            exist_ok=True,
        )
        best_pt = Path(res2.save_dir) / "weights" / "best.pt"

    # Phase 3: Statischer ONNX-Export (Opset 17, dynamic=False) für AMD RX 5700 XT DirectML
    print(f"=== PHASE 3: DirectML ONNX Export ({best_pt} -> {args.out_onnx}, imgsz={args.export_imgsz}) ===")
    final_model = YOLO(str(best_pt))
    exported = Path(
        final_model.export(
            format="onnx",
            imgsz=args.export_imgsz,
            opset=17,
            dynamic=False,
            simplify=False,
        )
    )
    out_onnx = Path(args.out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, out_onnx)
    print(f"FERTIG! Drop-In DirectML-Modell gespeichert: {out_onnx}")


if __name__ == "__main__":
    main()
