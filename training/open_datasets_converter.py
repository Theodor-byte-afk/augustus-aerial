#!/usr/bin/env python3
"""
Universeller Konverter für freie Open-Source-Luftbilddatensätze -> unsere 20-Klassen YOLO-seg Taxonomie.

Unterstützte Datensätze:
  1. `uavid`          : UAVid Semantic Segmentation (echte 4K-Drohnenvideos, RGB-Masken)
                        -> building_roof, road_paved, tree_single, open_field, car, person
  2. `loveda`         : LoveDA Urban/Rural Aerial Segmentation (Graustufen-ID-Masken 1..7)
                        -> building_roof, road_paved, water_body, terrain_anomaly, forest_edge, open_field
  3. `semantic_drone` : TU Graz Semantic Drone Dataset (24 Klassen, RGB- oder ID-Masken)
                        -> road_paved, dirt_track, open_field, water_body, terrain_anomaly, tree_single,
                           building_roof, building_wall, fence_wall, power_pole, person, car, bicycle_motorcycle, wildlife_small
  4. `ttpla`          : Transmission Towers & Power Lines Aerial (LabelMe .json Polygone!)
                        -> pylon, power_pole (Strommasten & Freileitungen!)
  5. `visdrone`       : VisDrone-2019-DET (Boxen -> via SAM/GrabCut zu pixelgenauen Polygonen!)
                        -> person, car, van, truck, bicycle_motorcycle
  6. `waid`           : WAID / Wildlife Aerial YOLO-Boxen (Boxen -> SAM/GrabCut -> wildlife_large / wildlife_small)

Verwendung:
    python training/open_datasets_converter.py --dataset uavid --src dataset/raw/UAVid --out dataset/open_uavid
    python training/open_datasets_converter.py --dataset ttpla --src dataset/raw/TTPLA --out dataset/open_ttpla
    python training/open_datasets_converter.py --dataset visdrone --src dataset/raw/VisDrone2019-DET-train --out dataset/open_visdrone --mask-backend sam --sam-weights sam2_t.pt
"""

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from sam_box_to_mask import BoxToPolygonConverter
from taxonomy import AERIAL_CLASSES, CLASS_TO_ID, VISDRONE_TO_AERIAL

# --- 1) UAVid offizielle RGB-Farbtabelle -> unsere 20 Klassen ---
UAVID_RGB_TO_CLASS: Dict[Tuple[int, int, int], int] = {
    (128, 0, 0): CLASS_TO_ID["building_roof"],      # Building
    (128, 64, 128): CLASS_TO_ID["road_paved"],      # Road
    (0, 128, 0): CLASS_TO_ID["tree_single"],        # Tree
    (128, 128, 0): CLASS_TO_ID["open_field"],       # LowVegetation
    (64, 0, 128): CLASS_TO_ID["car"],               # Moving_Car
    (192, 0, 192): CLASS_TO_ID["car"],              # Static_Car
    (64, 64, 0): CLASS_TO_ID["person"],             # Human
}

# --- 2) LoveDA offizielle Klassen-IDs (1..7) -> unsere 20 Klassen ---
LOVEDA_ID_TO_CLASS: Dict[int, int] = {
    2: CLASS_TO_ID["building_roof"],    # Building
    3: CLASS_TO_ID["road_paved"],       # Road
    4: CLASS_TO_ID["water_body"],       # Water
    5: CLASS_TO_ID["terrain_anomaly"],  # Barren
    6: CLASS_TO_ID["forest_edge"],      # Forest
    7: CLASS_TO_ID["open_field"],       # Agricultural
}

# --- 3) TU Graz Semantic Drone Dataset (Klassen-IDs 0..23) -> unsere 20 Klassen ---
SEMANTIC_DRONE_ID_TO_CLASS: Dict[int, int] = {
    1: CLASS_TO_ID["road_paved"],          # paved-area
    2: CLASS_TO_ID["dirt_track"],          # dirt
    3: CLASS_TO_ID["open_field"],          # grass
    4: CLASS_TO_ID["dirt_track"],          # gravel
    5: CLASS_TO_ID["water_body"],          # water
    6: CLASS_TO_ID["terrain_anomaly"],     # rocks
    7: CLASS_TO_ID["water_body"],          # pool
    8: CLASS_TO_ID["open_field"],          # vegetation
    9: CLASS_TO_ID["building_roof"],       # roof
    10: CLASS_TO_ID["building_wall"],      # wall
    11: CLASS_TO_ID["building_wall"],      # window
    12: CLASS_TO_ID["building_wall"],      # door
    13: CLASS_TO_ID["fence_wall"],         # fence
    14: CLASS_TO_ID["power_pole"],         # fence-pole
    15: CLASS_TO_ID["person"],             # person
    16: CLASS_TO_ID["wildlife_small"],     # dog
    17: CLASS_TO_ID["car"],                # car
    18: CLASS_TO_ID["bicycle_motorcycle"], # bicycle
    19: CLASS_TO_ID["tree_single"],        # tree
    20: CLASS_TO_ID["tree_single"],        # bald-tree
}

# --- 4) TTPLA LabelMe Klassennamen -> pylon / power_pole ---
TTPLA_LABEL_TO_CLASS: Dict[str, int] = {
    "tower_lattice": CLASS_TO_ID["pylon"],
    "tower_tucohy": CLASS_TO_ID["pylon"],
    "tower_wooden": CLASS_TO_ID["power_pole"],
    "cable": CLASS_TO_ID["power_pole"],
    "void": -1,
}


def _extract_polygons_from_binary(
    mask_u8: np.ndarray, cls_id: int, min_area_px: int = 48, max_pts: int = 44
) -> List[Tuple[int, List[Tuple[float, float]]]]:
    h, w = mask_u8.shape[:2]
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[Tuple[int, List[Tuple[float, float]]]] = []
    for cnt in cnts:
        if cv2.contourArea(cnt) < min_area_px:
            continue
        eps = 0.005 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        if len(approx) > max_pts:
            idx = np.linspace(0, len(approx) - 1, max_pts, dtype=int)
            approx = approx[idx]
        pts = [(round(float(x) / w, 5), round(float(y) / h, 5)) for x, y in approx]
        out.append((cls_id, pts))
    return out


def _write_sample(
    out_root: Path,
    split: str,
    stem: str,
    img_bgr: np.ndarray,
    polys: List[Tuple[int, List[Tuple[float, float]]]],
    max_width: int = 1280,
) -> bool:
    if not polys:
        return False
    h, w = img_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img_bgr = cv2.resize(img_bgr, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_root / "images" / split / f"{stem}.jpg"), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    lines = []
    for cls_id, pts in polys:
        coords = " ".join(f"{x:.5f} {y:.5f}" for x, y in pts)
        lines.append(f"{cls_id} {coords}")
    (out_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def _prepare_out_dirs(out_root: Path) -> None:
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {out_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(AERIAL_CLASSES)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(AERIAL_CLASSES)]
    (out_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def convert_uavid(src: Path, out_root: Path, max_imgs: int, val_ratio: float, rng: random.Random) -> int:
    """Erwartet UAVid-Struktur: `**/Images/*.png` + zugehöriges `**/Labels/*.png`."""
    saved = 0
    for img_p in sorted(src.rglob("*.png")) + sorted(src.rglob("*.jpg")):
        if saved >= max_imgs:
            break
        if "label" in str(img_p.parent).lower():
            continue
        lbl_p = img_p.parent.parent / "Labels" / f"{img_p.stem}.png"
        if not lbl_p.exists():
            lbl_p = img_p.parent.parent / "labels" / f"{img_p.stem}.png"
        if not lbl_p.exists():
            continue
        img = cv2.imread(str(img_p))
        lbl_bgr = cv2.imread(str(lbl_p))
        if img is None or lbl_bgr is None:
            continue
        lbl_rgb = cv2.cvtColor(lbl_bgr, cv2.COLOR_BGR2RGB)
        polys: List[Tuple[int, List[Tuple[float, float]]]] = []
        for rgb_col, cls_id in UAVID_RGB_TO_CLASS.items():
            mask = np.all(lbl_rgb == np.array(rgb_col, dtype=np.uint8), axis=2).astype(np.uint8) * 255
            if np.any(mask):
                polys.extend(_extract_polygons_from_binary(mask, cls_id, min_area_px=64))
        split = "val" if rng.random() < val_ratio else "train"
        if _write_sample(out_root, split, f"uavid_{saved:06d}_{img_p.stem}", img, polys):
            saved += 1
    return saved


def convert_indexed_seg(
    src: Path,
    out_root: Path,
    id_map: Dict[int, int],
    prefix: str,
    max_imgs: int,
    val_ratio: float,
    rng: random.Random,
) -> int:
    """Konvertiert Graustufen-ID-Segmentierungsdatensätze (LoveDA & TU Graz Semantic Drone)."""
    saved = 0
    img_candidates = sorted(src.rglob("*.png")) + sorted(src.rglob("*.jpg"))
    for img_p in img_candidates:
        if saved >= max_imgs:
            break
        p_low = str(img_p.parent).lower()
        if any(tok in p_low for tok in ("mask", "label", "gt")):
            continue
        lbl_p = None
        for folder_name in ("masks_png", "label_images_semantic", "masks", "labels"):
            cand = img_p.parent.parent / folder_name / f"{img_p.stem}.png"
            if cand.exists():
                lbl_p = cand
                break
        if lbl_p is None:
            continue
        img = cv2.imread(str(img_p))
        lbl = cv2.imread(str(lbl_p), cv2.IMREAD_UNCHANGED)
        if img is None or lbl is None:
            continue
        if lbl.ndim == 3:
            lbl = lbl[:, :, 0]
        polys: List[Tuple[int, List[Tuple[float, float]]]] = []
        for raw_id in np.unique(lbl):
            cls_id = id_map.get(int(raw_id))
            if cls_id is None:
                continue
            mask = (lbl == raw_id).astype(np.uint8) * 255
            polys.extend(_extract_polygons_from_binary(mask, cls_id, min_area_px=64))
        split = "val" if rng.random() < val_ratio else "train"
        if _write_sample(out_root, split, f"{prefix}_{saved:06d}_{img_p.stem}", img, polys):
            saved += 1
    return saved


def convert_ttpla(src: Path, out_root: Path, max_imgs: int, val_ratio: float, rng: random.Random) -> int:
    """Konvertiert TTPLA (Strommasten & Freileitungen aus Drohnenperspektive, LabelMe JSON)."""
    saved = 0
    for json_p in sorted(src.rglob("*.json")):
        if saved >= max_imgs:
            break
        try:
            data = json.loads(json_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        shapes = data.get("shapes")
        if not isinstance(shapes, list):
            continue
        img_p = json_p.with_suffix(".jpg")
        if not img_p.exists():
            img_p = json_p.with_suffix(".png")
        if not img_p.exists() and data.get("imagePath"):
            img_p = json_p.parent / str(data["imagePath"])
        if not img_p.exists():
            continue
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        polys: List[Tuple[int, List[Tuple[float, float]]]] = []
        for sh in shapes:
            lbl = str(sh.get("label", "")).strip().lower()
            cls_id = TTPLA_LABEL_TO_CLASS.get(lbl, -1)
            if cls_id < 0:
                continue
            pts_raw = sh.get("points") or []
            if len(pts_raw) < 3:
                continue
            pts = [
                (round(max(0.0, min(1.0, float(x) / w)), 5), round(max(0.0, min(1.0, float(y) / h)), 5))
                for x, y in pts_raw
            ]
            polys.append((cls_id, pts))
        split = "val" if rng.random() < val_ratio else "train"
        if _write_sample(out_root, split, f"ttpla_{saved:06d}_{json_p.stem}", img, polys):
            saved += 1
    return saved


def convert_visdrone_with_masks(
    src: Path,
    out_root: Path,
    max_imgs: int,
    val_ratio: float,
    rng: random.Random,
    masker: BoxToPolygonConverter,
) -> int:
    """Konvertiert VisDrone-2019-DET Boxen über SAM / GrabCut in echte Objekt-Polygone."""
    img_dir = src / "images"
    ann_dir = src / "annotations"
    if not img_dir.exists() or not ann_dir.exists():
        return 0
    saved = 0
    for ann_p in sorted(ann_dir.glob("*.txt")):
        if saved >= max_imgs:
            break
        img_p = img_dir / f"{ann_p.stem}.jpg"
        if not img_p.exists():
            continue
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        boxes: List[Tuple[float, float, float, float]] = []
        cls_ids: List[int] = []
        for raw in ann_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = raw.strip().split(",")
            if len(parts) < 6:
                continue
            bx, by, bw, bh = map(float, parts[:4])
            score, cat = int(parts[4]), int(parts[5])
            if score == 0 or cat not in VISDRONE_TO_AERIAL or bw < 5 or bh < 5:
                continue
            boxes.append((bx, by, bx + bw, by + bh))
            cls_ids.append(VISDRONE_TO_AERIAL[cat])
        if not boxes:
            continue
        polys_pts = masker.convert_boxes(img, boxes)
        polys = list(zip(cls_ids, polys_pts))
        split = "val" if rng.random() < val_ratio else "train"
        if _write_sample(out_root, split, f"visdrone_{saved:06d}_{ann_p.stem}", img, polys):
            saved += 1
    return saved


def convert_waid_wildlife(
    src: Path,
    out_root: Path,
    max_imgs: int,
    val_ratio: float,
    rng: random.Random,
    masker: BoxToPolygonConverter,
) -> int:
    """Konvertiert WAID / YOLO-Wildtier-Boxen via SAM / GrabCut zu `wildlife_large` / `wildlife_small`."""
    saved = 0
    for lbl_p in sorted(src.rglob("*.txt")):
        if saved >= max_imgs or lbl_p.name in ("classes.txt", "README.txt"):
            continue
        img_p = None
        for ext in (".jpg", ".png", ".jpeg"):
            c1 = lbl_p.with_suffix(ext)
            c2 = lbl_p.parent.parent / "images" / lbl_p.parent.name / f"{lbl_p.stem}{ext}"
            c3 = lbl_p.parent.parent / "images" / f"{lbl_p.stem}{ext}"
            for c in (c1, c2, c3):
                if c.exists():
                    img_p = c
                    break
            if img_p:
                break
        if img_p is None:
            continue
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes: List[Tuple[float, float, float, float]] = []
        cls_ids: List[int] = []
        for raw in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = raw.strip().split()
            if len(parts) < 5:
                continue
            orig_c = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            x1, y1 = (cx - bw * 0.5) * w, (cy - bh * 0.5) * h
            x2, y2 = (cx + bw * 0.5) * w, (cy + bh * 0.5) * h
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            # WAID Klassen (sheep, cattle, seal, camelus, kiang, zebra) -> wildlife_large
            target_cls = CLASS_TO_ID["wildlife_large"] if orig_c >= 0 else CLASS_TO_ID["wildlife_small"]
            boxes.append((x1, y1, x2, y2))
            cls_ids.append(target_cls)
        if not boxes:
            continue
        polys = list(zip(cls_ids, masker.convert_boxes(img, boxes)))
        split = "val" if rng.random() < val_ratio else "train"
        if _write_sample(out_root, split, f"waid_{saved:06d}_{lbl_p.stem}", img, polys):
            saved += 1
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="Konvertiert Open-Source-Luftbilddatensätze in unsere 20-Klassen YOLO-seg Taxonomie")
    ap.add_argument("--dataset", required=True, choices=["uavid", "loveda", "semantic_drone", "ttpla", "visdrone", "waid"])
    ap.add_argument("--src", required=True, help="Quell-Ordner des entpackten Open-Source-Datensatzes")
    ap.add_argument("--out", required=True, help="Ziel-Ordner im 20-Klassen YOLO-seg Format")
    ap.add_argument("--max-imgs", type=int, default=3000)
    ap.add_argument("--val-ratio", type=float, default=0.12)
    ap.add_argument("--mask-backend", default="auto", choices=["auto", "sam", "fastsam", "grabcut", "rect"])
    ap.add_argument("--sam-weights", default="mobile_sam.pt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    src = Path(args.src)
    out_root = Path(args.out)
    _prepare_out_dirs(out_root)

    masker = BoxToPolygonConverter(backend=args.mask_backend, weights=args.sam_weights)
    if args.dataset == "uavid":
        n = convert_uavid(src, out_root, args.max_imgs, args.val_ratio, rng)
    elif args.dataset == "loveda":
        n = convert_indexed_seg(src, out_root, LOVEDA_ID_TO_CLASS, "loveda", args.max_imgs, args.val_ratio, rng)
    elif args.dataset == "semantic_drone":
        n = convert_indexed_seg(src, out_root, SEMANTIC_DRONE_ID_TO_CLASS, "semdrone", args.max_imgs, args.val_ratio, rng)
    elif args.dataset == "ttpla":
        n = convert_ttpla(src, out_root, args.max_imgs, args.val_ratio, rng)
    elif args.dataset == "visdrone":
        n = convert_visdrone_with_masks(src, out_root, args.max_imgs, args.val_ratio, rng, masker)
    else:
        n = convert_waid_wildlife(src, out_root, args.max_imgs, args.val_ratio, rng, masker)

    print(f"Konvertierung abgeschlossen ({args.dataset}, mask_backend={masker.active_backend}): {n} Bilder -> {out_root}")


if __name__ == "__main__":
    main()
