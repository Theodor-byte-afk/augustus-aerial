#!/usr/bin/env python3
"""
Prüft den Status deines Kaggle-GPU-Trainings und lädt bei Fertigstellung
automatisch `yolo11s-p2-seg.onnx` direkt in `local_llm/models/yolo_seg/yolo11s-p2-seg.onnx`
(für sofortige DirectML-GPU-Nutzung auf deiner AMD RX 5700 XT).
"""

import shutil
import subprocess
import sys
from pathlib import Path

KERNEL_SLUG_V5 = "theodordietzel/mavic-aerial-yolo11s-p2-seg-20-classes"
KERNEL_SLUG_V6 = "theodordietzel/mavic-aerial-yolo11m-seg-38-classes-v6"
KERNEL_SLUG = KERNEL_SLUG_V6 if "--v5" not in sys.argv else KERNEL_SLUG_V5
OUT_TMP = Path("dataset/kaggle_ready/output_pull")
DEST_ONNX = Path("local_llm/models/yolo_seg/yolo11s-p2-seg.onnx")
DEST_PT = Path("local_llm/models/yolo_seg/yolo11s-p2-seg.pt")


def main() -> None:
    st = subprocess.run(["kaggle", "kernels", "status", KERNEL_SLUG], capture_output=True, text=True)
    msg = (st.stdout + st.stderr).strip()
    print("Kaggle Kernel Status:", msg)
    if "complete" not in msg.lower():
        print("Training läuft noch (oder Fehler prüfen unter https://www.kaggle.com/code/" + KERNEL_SLUG + ").")
        sys.exit(0)

    OUT_TMP.mkdir(parents=True, exist_ok=True)
    print("Lade Trainings-Output von Kaggle herunter...")
    res = subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUT_TMP)], capture_output=True, text=True)
    print(res.stdout)
    if res.stderr:
        print(res.stderr)

    DEST_ONNX.parent.mkdir(parents=True, exist_ok=True)
    onnx_src = OUT_TMP / "yolo11m-aerial-38cls-seg.onnx"
    if not onnx_src.exists():
        onnx_src = OUT_TMP / "yolo11s-p2-seg.onnx"
    pt_src = OUT_TMP / "yolo11m-aerial-38cls-seg.pt"
    if not pt_src.exists():
        pt_src = OUT_TMP / "yolo11s-p2-seg.pt"
    for src, dst in ((onnx_src, DEST_ONNX), (pt_src, DEST_PT)):
        if src.exists():
            shutil.copy2(src, dst)
            print(f"INSTALLIERT: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")

    if DEST_ONNX.exists():
        print("\nFERTIG! Starte jetzt `brain_ui.py` neu -> VisionTracker nutzt dein eigenes 20-Klassen P2-Seg-Modell automatisch auf der RX 5700 XT!")


if __name__ == "__main__":
    main()
