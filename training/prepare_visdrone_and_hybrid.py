#!/usr/bin/env python3
"""
Hybrid-Datensatz-Builder (85/15 Split, WP 1 + Open-Source-Luftbilddatensätze):
Mischt alle Quellen sauber in ein einheitliches 20-Klassen YOLO-seg-Trainingsset:
  1. AirSimNH Synth-Frames (`generate_synth_dataset.py`)
  2. VisDrone-2019-DET (über SAM / GrabCut in echte Polygone gewandelt!)
  3. Beliebige bereits konvertierte Open-Source-Datensätze aus `open_datasets_converter.py`
     (UAVid, LoveDA, TU Graz Semantic Drone, TTPLA Strommasten, WAID Wildtiere)
  4. 10-15 % echte gelabelte Mavic-Pro-Frames (`dataset/real_frames/`)

Ausgabe: `dataset/hybrid_p2_seg/hybrid_data.yaml` + Klassenstatistik `class_stats.json`.
"""

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import List

from open_datasets_converter import convert_visdrone_with_masks
from sam_box_to_mask import BoxToPolygonConverter
from taxonomy import AERIAL_CLASSES


def copy_yolo_split(src_root: Path, dst_root: Path, prefix: str, stats: Counter) -> int:
    copied = 0
    for split in ("train", "val"):
        s_img = src_root / "images" / split
        s_lbl = src_root / "labels" / split
        if not s_img.exists():
            continue
        for img_p in s_img.glob("*.*"):
            lbl_p = s_lbl / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            name = f"{prefix}_{img_p.stem}"
            shutil.copy2(img_p, dst_root / "images" / split / f"{name}{img_p.suffix}")
            shutil.copy2(lbl_p, dst_root / "labels" / split / f"{name}.txt")
            for ln in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.strip().split()
                if parts:
                    cid = int(parts[0])
                    if 0 <= cid < len(AERIAL_CLASSES):
                        stats[AERIAL_CLASSES[cid]] += 1
            copied += 1
    return copied


def write_data_yaml(root: Path, filename: str = "hybrid_data.yaml") -> None:
    lines = [
        f"path: {root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(AERIAL_CLASSES)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(AERIAL_CLASSES)]
    (root / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Mischt AirSimNH + VisDrone (SAM/GrabCut) + Open-Source-Datensätze (UAVid/LoveDA/TTPLA/WAID) + Real Mavic Frames"
    )
    ap.add_argument("--synth", default="dataset/aerial_p2_seg_synth", help="AirSimNH Synth-Datensatz")
    ap.add_argument("--visdrone", default="dataset/raw/VisDrone2019-DET-train", help="Optionaler VisDrone-Ordner")
    ap.add_argument(
        "--extra-datasets",
        nargs="*",
        default=[
            "dataset/open_uavid",
            "dataset/open_loveda",
            "dataset/open_semantic_drone",
            "dataset/open_ttpla",
            "dataset/open_waid",
        ],
        help="Konvertierte Open-Source-Datensätze (aus open_datasets_converter.py)",
    )
    ap.add_argument("--real", default="dataset/real_frames", help="Echte gelabelte Mavic-Pro-Frames (10-15%)")
    ap.add_argument("--mask-backend", default="auto", choices=["auto", "sam", "fastsam", "grabcut", "rect"])
    ap.add_argument("--sam-weights", default="mobile_sam.pt")
    ap.add_argument("--out", default="dataset/hybrid_p2_seg", help="Ausgabe-Hybrid-Datensatz")
    args = ap.parse_args()

    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats: Counter = Counter()
    summary = {}

    summary["synth"] = copy_yolo_split(Path(args.synth), out, prefix="synth", stats=stats)

    vd_path = Path(args.visdrone)
    if vd_path.exists():
        masker = BoxToPolygonConverter(backend=args.mask_backend, weights=args.sam_weights)
        summary["visdrone"] = convert_visdrone_with_masks(vd_path, out, 3000, 0.12, random.Random(42), masker)
    else:
        summary["visdrone"] = 0

    for extra in args.extra_datasets:
        ep = Path(extra)
        if ep.exists():
            summary[ep.name] = copy_yolo_split(ep, out, prefix=ep.name, stats=stats)

    summary["real_mavic"] = copy_yolo_split(Path(args.real), out, prefix="real", stats=stats)

    write_data_yaml(out, "hybrid_data.yaml")
    report = {"sources": summary, "class_polygons": dict(stats.most_common())}
    (out / "class_stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Hybrid-Datensatz bereit in {out}:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Training starten mit: python training/train_hybrid_p2_seg.py --data {out / 'hybrid_data.yaml'}")


if __name__ == "__main__":
    main()
