#!/usr/bin/env python3
"""
Augustus Aerial – Training: Menschenmengen + Fahrzeuge aus der Luft
===================================================================

Ein Detektor, 8 Klassen:
  0 person   1 bicycle   2 car   3 van   4 truck   5 bus   6 motorcycle   7 head

Datenquellen (reine Forschungsdatensätze, keine gescrapten Aufnahmen):
  * VisDrone2019-DET  – Drohnenbilder, Personen + Fahrzeuge (lädt automatisch)
  * Synthetisch       – aus AirSim per augustus_simdata.py (Pfad per --synthetic)
  * CrowdHuman        – dichte Menschenmengen mit Kopf-Boxen (manuell hinzufügen,
                        z. B. als Kaggle-Dataset; Pfad per --crowdhuman)

Läuft auf Kaggle/Colab (GPU) oder jedem Rechner mit CUDA:
    pip install ultralytics
    python augustus_crowd_train.py prepare --crowdhuman /kaggle/input/crowdhuman
    python augustus_crowd_train.py train   --epochs 120 --imgsz 1280
    python augustus_crowd_train.py export          # -> ONNX für DirectML

Schnelltest ohne GPU/Download:
    python augustus_crowd_train.py selftest
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

CLASSES = ["person", "bicycle", "car", "van", "truck", "bus", "motorcycle", "head"]

# VisDrone-Klassen (Ultralytics-Konvertierung):
# 0 pedestrian 1 people 2 bicycle 3 car 4 van 5 truck 6 tricycle
# 7 awning-tricycle 8 bus 9 motor
VISDRONE_MAP = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 6, 7: 6, 8: 5, 9: 6}

OUT = Path("datasets/augustus_crowd")


# --------------------------------------------------------------------------- #
# Hilfsfunktionen
# --------------------------------------------------------------------------- #
def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _image_size(p: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(p) as im:
        return im.size  # (w, h)


def _clip_box(x, y, w, h, W, H):
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(W), x + w), min(float(H), y + h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return ((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H)


# --------------------------------------------------------------------------- #
# VisDrone
# --------------------------------------------------------------------------- #
def prepare_visdrone(visdrone_root: Path | None) -> int:
    """Labels von VisDrone (YOLO-Format) auf das gemeinsame Klassenschema umbiegen."""
    if visdrone_root is None:
        from ultralytics.data.utils import check_det_dataset

        info = check_det_dataset("VisDrone.yaml")  # lädt + konvertiert automatisch
        visdrone_root = Path(info["path"])
    n = 0
    for split_src, split_dst in [
        ("VisDrone2019-DET-train", "train"),
        ("VisDrone2019-DET-val", "val"),
    ]:
        img_dir = _find_dir(visdrone_root, split_src, "images")
        lbl_dir = _find_dir(visdrone_root, split_src, "labels")
        if img_dir is None or lbl_dir is None:
            print(f"[visdrone] {split_src} nicht gefunden – übersprungen")
            continue
        for img in sorted(img_dir.glob("*.jpg")):
            lbl = lbl_dir / (img.stem + ".txt")
            lines = []
            if lbl.exists():
                for row in lbl.read_text().splitlines():
                    parts = row.split()
                    if len(parts) != 5:
                        continue
                    c = VISDRONE_MAP.get(int(parts[0]))
                    if c is not None:
                        lines.append(" ".join([str(c)] + parts[1:]))
            stem = "vd_" + img.stem
            _link_or_copy(img, OUT / "images" / split_dst / f"{stem}.jpg")
            (OUT / "labels" / split_dst).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split_dst / f"{stem}.txt").write_text("\n".join(lines))
            n += 1
    print(f"[visdrone] {n} Bilder übernommen")
    return n


def _find_dir(root: Path, split: str, kind: str) -> Path | None:
    for cand in (root / split / kind, root / kind / split, root / split):
        if cand.is_dir() and any(cand.glob("*.jpg" if kind == "images" else "*.txt")):
            return cand
    return None


# --------------------------------------------------------------------------- #
# CrowdHuman (annotation_*.odgt + Images/)
# --------------------------------------------------------------------------- #
def prepare_crowdhuman(root: Path, max_images: int | None = None) -> int:
    images = {p.stem: p for p in root.rglob("*.jpg")}
    n = 0
    for odgt, split in [("annotation_train.odgt", "train"), ("annotation_val.odgt", "val")]:
        files = list(root.rglob(odgt))
        if not files:
            print(f"[crowdhuman] {odgt} fehlt – übersprungen")
            continue
        for k, line in enumerate(files[0].read_text().splitlines()):
            if max_images and k >= max_images:
                break
            rec = json.loads(line)
            img = images.get(rec["ID"])
            if img is None:
                continue
            W, H = _image_size(img)
            lines = []
            for gt in rec.get("gtboxes", []):
                if gt.get("tag") != "person":  # "mask" = Ignorierregionen
                    continue
                if gt.get("extra", {}).get("ignore", 0) == 0 and "fbox" in gt:
                    b = _clip_box(*gt["fbox"], W, H)
                    if b:
                        lines.append("0 %.6f %.6f %.6f %.6f" % b)
                if gt.get("head_attr", {}).get("ignore", 0) == 0 and "hbox" in gt:
                    b = _clip_box(*gt["hbox"], W, H)
                    if b:
                        lines.append("7 %.6f %.6f %.6f %.6f" % b)
            stem = "ch_" + rec["ID"].replace(",", "_")
            _link_or_copy(img, OUT / "images" / split / f"{stem}.jpg")
            (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            n += 1
    print(f"[crowdhuman] {n} Bilder übernommen")
    return n


def prepare_synthetic(root: Path) -> int:
    """Ausgabe von augustus_simdata.py (det/) übernehmen – gleiches Klassenschema."""
    n = 0
    for split in ("train", "val"):
        for img in sorted((root / "det" / "images" / split).glob("*.jpg")):
            lbl = root / "det" / "labels" / split / (img.stem + ".txt")
            _link_or_copy(img, OUT / "images" / split / img.name)
            (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split / (img.stem + ".txt")).write_text(lbl.read_text() if lbl.exists() else "")
            n += 1
    print(f"[synthetic] {n} Bilder übernommen")
    return n


def write_yaml() -> Path:
    y = OUT / "augustus_crowd.yaml"
    y.write_text(
        f"path: {OUT.resolve()}\ntrain: images/train\nval: images/val\n"
        + "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    )
    return y


# --------------------------------------------------------------------------- #
# Training / Export
# --------------------------------------------------------------------------- #
def train(args) -> None:
    from ultralytics import YOLO

    model = YOLO(args.model)
    res = model.train(
        data=str(write_yaml()),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project=str(Path("runs/augustus").resolve()),
        name=args.name,
        # Augmentierungen für Festival-/Nacht-/Drohnenbedingungen
        mosaic=1.0,
        close_mosaic=15,
        scale=0.7,          # wechselnde Flughöhe
        degrees=10.0,       # Drohnen-Roll/Yaw
        perspective=0.0005, # schräger Gimbal-Winkel
        flipud=0.5,         # Draufsicht: oben/unten egal
        fliplr=0.5,
        hsv_h=0.05,         # farbiges Bühnenlicht
        hsv_s=0.8,
        hsv_v=0.6,          # Dunkelheit / Strobo
        erasing=0.3,        # Verdeckung
        max_det=1000,       # dichte Mengen
        patience=30,
        workers=args.workers,
        plots=True,
    )
    save_dir = Path(model.trainer.save_dir)
    print("[train] Ergebnisse:", save_dir)
    return save_dir


def export(args) -> None:
    from ultralytics import YOLO

    w = Path(args.weights) if args.weights else Path("runs/augustus").resolve() / args.name / "weights" / "best.pt"
    model = YOLO(str(w))
    out = model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True, dynamic=False)
    meta = {"classes": CLASSES, "imgsz": args.imgsz, "onnx": str(out)}
    Path(out).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("[export]", out)


# --------------------------------------------------------------------------- #
# Selbsttest mit synthetischen Mini-Daten (keine Downloads außer Gewichten)
# --------------------------------------------------------------------------- #
def selftest(args) -> None:
    from PIL import Image, ImageDraw

    global OUT
    tmp = Path("selftest_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    OUT = tmp / "augustus_crowd"

    # Fake VisDrone im Ultralytics-Format
    vd = tmp / "VisDrone"
    for split in ("VisDrone2019-DET-train", "VisDrone2019-DET-val"):
        (vd / split / "images").mkdir(parents=True)
        (vd / split / "labels").mkdir(parents=True)
        for i in range(6):
            im = Image.new("RGB", (320, 240), (90, 90, 90))
            d = ImageDraw.Draw(im)
            d.rectangle([40, 40, 120, 90], fill=(200, 30, 30))   # "car"
            d.rectangle([200, 100, 210, 125], fill=(20, 20, 200))  # "pedestrian"
            im.save(vd / split / "images" / f"{i}.jpg")
            (vd / split / "labels" / f"{i}.txt").write_text(
                "3 0.25 0.27 0.25 0.21\n0 0.64 0.47 0.03 0.10\n6 0.5 0.5 0.05 0.05\n"
            )

    # Fake CrowdHuman
    ch = tmp / "CrowdHuman"
    (ch / "Images").mkdir(parents=True)
    for split in ("train", "val"):
        recs = []
        for i in range(4):
            iid = f"{split}{i},abc"
            im = Image.new("RGB", (300, 300), (30, 30, 30))
            ImageDraw.Draw(im).ellipse([100, 50, 140, 90], fill=(220, 180, 150))
            im.save(ch / "Images" / f"{iid}.jpg")
            recs.append(json.dumps({"ID": iid, "gtboxes": [
                {"tag": "person", "fbox": [90, 40, 80, 250], "hbox": [100, 50, 40, 40],
                 "head_attr": {"ignore": 0}, "extra": {"ignore": 0}},
                {"tag": "mask", "fbox": [0, 0, 10, 10]},
                {"tag": "person", "fbox": [-20, 10, 60, 100], "hbox": [5, 10, 20, 20],
                 "head_attr": {"ignore": 1}, "extra": {"ignore": 0}},
            ]}))
        (ch / f"annotation_{split}.odgt").write_text("\n".join(recs))

    assert prepare_visdrone(vd) == 12
    assert prepare_crowdhuman(ch) == 8

    lbl = (OUT / "labels/train/vd_0.txt").read_text().split("\n")
    assert lbl[0].startswith("2 ") and lbl[1].startswith("0 ") and lbl[2].startswith("6 "), lbl
    chl = (OUT / "labels/train/ch_train0_abc.txt").read_text().split("\n")
    assert [l[0] for l in chl] == ["0", "7", "0"], chl  # Person, Kopf, Person (Kopf ignoriert)
    assert all(0 <= float(v) <= 1 for l in chl for v in l.split()[1:])
    print("[selftest] Konvertierung OK")

    args.imgsz, args.epochs, args.batch, args.device = 320, 1, 4, "cpu"
    args.name, args.workers = "selftest", 0
    save_dir = train(args)
    args.weights = str(save_dir / "weights" / "last.pt")
    export(args)
    print("[selftest] Training + ONNX-Export OK")


# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "train", "export", "all", "selftest"])
    ap.add_argument("--visdrone", type=Path, default=None, help="bereits konvertiertes VisDrone (sonst Auto-Download)")
    ap.add_argument("--crowdhuman", type=Path, default=None, help="Ordner mit annotation_*.odgt und Bildern")
    ap.add_argument("--synthetic", type=Path, nargs="*", help="Ordner von augustus_simdata.py")
    ap.add_argument("--no-visdrone", action="store_true")
    ap.add_argument("--crowdhuman-max", type=int, default=None)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="crowd_v1")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args(argv)

    random.seed(0)
    if args.stage == "selftest":
        return selftest(args)
    if args.stage in ("prepare", "all"):
        if not args.no_visdrone:
            prepare_visdrone(args.visdrone)
        if args.crowdhuman:
            prepare_crowdhuman(args.crowdhuman, args.crowdhuman_max)
        for syn in args.synthetic or []:
            prepare_synthetic(syn)
        print("[prepare] YAML:", write_yaml())
    if args.stage in ("train", "all"):
        save_dir = train(args)
        args.weights = args.weights or str(save_dir / "weights" / "best.pt")
    if args.stage in ("export", "all"):
        export(args)


if __name__ == "__main__":
    main()
