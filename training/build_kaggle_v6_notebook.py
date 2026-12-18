#!/usr/bin/env python3
"""
Erzeugt das Kaggle-GPU-Trainingsnotebook v6 für unser hochauflösendes
38-Klassen Luftbild- & Gebäudekontur-Modell (`YOLO11m-seg`, `imgsz=896`, `mask_ratio=2` -> 448×448 Masken).

Kombiniert 10 verifizierte Open-Source-Luftbild- & Architektur-Datensätze auf Kaggle:
1. WHU Aerial Imagery Building Segmentation (einzelne, messerscharfe Hausdach-Polygone)
2. OpenEarthMap (europäische/deutsche Städte wie Aachen, 0.25m GSD Dächer/Straßen/Bäume/Plätze)
3. Semantic Drone Dataset TU Graz (alle 22 feingranularen Drohnenklassen inkl. window, door, pool, ar_marker)
4. AeroScapes UAV Segmentation (3.269 reale Drohnen-Schrägbilder inkl. drone_uav, boat_ship, building, obstacle)
5. Irregular Facades IRFs (1.057 pixelgenaue Gebäudefassaden mit wall, window, door, fence)
6. UAVid (4K-Drohnenschrägansichten)
7. LoveDA (Urban/Rural Luftbild-Segmentierung)
8. iSAID YOLO11-Seg (15 scharfe Luftbild-Instanzklassen: trucks, cars, pools, bridges, tanks, sports fields, ships, planes)
9. TTPLA (Strommasten, Holzmasten & Freileitungen)
10. AirSim Synth Pack + reduziertes, ausgewogenes VisDrone (nur ~11% Anteil -> kein Missing-Label-Gift mehr!)

Exportiert am Ende direkt eine statische DirectML-ONNX-Datei (`imgsz=896`, opset=17) für die RX 5700 XT.
"""

import ast
import json
from pathlib import Path
from typing import List


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in text.strip().splitlines()],
    }


def _code(src: str) -> dict:
    cleaned = src.strip()
    py_only = "\n".join(
        ln for ln in cleaned.splitlines() if not ln.lstrip().startswith(("!", "%"))
    )
    ast.parse(py_only)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in cleaned.splitlines()],
    }


def main() -> None:
    cells: List[dict] = [
        _md(
            """
# Mavic Pro · High-Detail Aerial YOLO11m-Seg v6 (38 Klassen, 960px / 240×240 Kontur-Masken)

**Upgrades gegenüber v5:**
- **38 feingranulare Klassen** (0..19 100 % abwärtskompatibel + 18 neue Klassen: `window`, `door`, `swimming_pool`, `bush_hedge`, `bald_tree`, `gravel_surface`, `courtyard_plaza`, `power_line`, `landing_pad`, `obstacle_generic`, `boat_ship`, `drone_uav`, `bridge`, `storage_tank`, `sports_field`, `aircraft_heli`, `roundabout`, `harbor_dock`)
- **Messerscharfe Gebäudekonturen:** WHU Building (Einzelhäuser) + OpenEarthMap (europäische Städte) + Irregular Facades + Semantic Drone + UAVid + LoveDA + iSAID + AeroScapes + TTPLA
- **Kein Missing-Label-Gift mehr:** VisDrone-Anteil von 60 % auf ~11 % reduziert; ~89 % der Trainingsbilder haben vollständige Gebäude-/Dach-/Straßen-Polygone
- **Deutlich schärfere Konturen:** `yolo11m-seg.pt` (22M Parameter), Training & ONNX-Export bei **`imgsz=960`** (`240×240` native Proto-Masken statt `160×160`!), `overlap_mask=False`, `eps=0.002` Polygon-Präzision
            """
        ),
        _code(
            """
!pip install -q "ultralytics>=8.3.0" onnx

import gc, os, sys, json, math, time, random, shutil, zipfile, urllib.request
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("runs/kaggle_v6_local")
TMP_ROOT = Path("/tmp/mavic_v6") if Path("/kaggle/working").exists() else WORK
DATA_OUT = TMP_ROOT / "aerial_v6_38cls"
RAW_DL = TMP_ROOT / "raw_downloads"
for split in ("train", "val"):
    (DATA_OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (DATA_OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
RAW_DL.mkdir(parents=True, exist_ok=True)
            """
        ),
        _code(
            """
# === 38-Klassen Luftbild- & Architektur-Taxonomie (0..19 identisch zu v5!) ===
AERIAL_CLASSES = [
    # 0..7 Dynamisch
    "person", "car", "van", "truck", "tractor_machinery",
    "bicycle_motorcycle", "wildlife_large", "wildlife_small",
    # 8..14 Vertikale Kern-Hindernisse
    "building_roof", "building_wall", "power_pole", "pylon",
    "fence_wall", "tree_single", "forest_edge",
    # 15..19 Kernflächen
    "road_paved", "dirt_track", "open_field", "water_body", "terrain_anomaly",
    # 20..37 Feingranulare Architektur-, Infrastruktur- & Luftbild-Klassen (v6)
    "window", "door", "swimming_pool", "bush_hedge", "bald_tree",
    "gravel_surface", "courtyard_plaza", "power_line", "landing_pad", "obstacle_generic",
    "boat_ship", "drone_uav", "bridge", "storage_tank", "sports_field",
    "aircraft_heli", "roundabout", "harbor_dock",
]
CLASS_TO_ID = {n: i for i, n in enumerate(AERIAL_CLASSES)}
print(f"Taxonomie geladen: {len(AERIAL_CLASSES)} Klassen")

# --- Datensatz-Mappings ---
VISDRONE_TO_AERIAL = {
    1: CLASS_TO_ID["person"], 2: CLASS_TO_ID["person"],
    3: CLASS_TO_ID["bicycle_motorcycle"], 4: CLASS_TO_ID["car"],
    5: CLASS_TO_ID["van"], 6: CLASS_TO_ID["truck"],
    7: CLASS_TO_ID["bicycle_motorcycle"], 8: CLASS_TO_ID["bicycle_motorcycle"],
    9: CLASS_TO_ID["truck"], 10: CLASS_TO_ID["bicycle_motorcycle"],
}

# Semantic Drone TU Graz (volle 22 Klassen statt grob zusammengefasst!)
SEMANTIC_DRONE_ID_TO_CLASS = {
    1: CLASS_TO_ID["road_paved"],        # paved-area
    2: CLASS_TO_ID["dirt_track"],        # dirt
    3: CLASS_TO_ID["open_field"],        # grass
    4: CLASS_TO_ID["gravel_surface"],    # gravel
    5: CLASS_TO_ID["water_body"],        # water
    6: CLASS_TO_ID["terrain_anomaly"],   # rocks
    7: CLASS_TO_ID["swimming_pool"],     # pool
    8: CLASS_TO_ID["bush_hedge"],        # vegetation
    9: CLASS_TO_ID["building_roof"],     # roof
    10: CLASS_TO_ID["building_wall"],    # wall
    11: CLASS_TO_ID["window"],           # window
    12: CLASS_TO_ID["door"],             # door
    13: CLASS_TO_ID["fence_wall"],       # fence
    14: CLASS_TO_ID["power_pole"],       # fence-pole
    15: CLASS_TO_ID["person"],           # person
    16: CLASS_TO_ID["wildlife_small"],   # dog
    17: CLASS_TO_ID["car"],              # car
    18: CLASS_TO_ID["bicycle_motorcycle"], # bicycle
    19: CLASS_TO_ID["tree_single"],      # tree
    20: CLASS_TO_ID["bald_tree"],        # bald-tree
    21: CLASS_TO_ID["landing_pad"],      # ar-marker
    22: CLASS_TO_ID["obstacle_generic"], # obstacle
}

# AeroScapes UAV (1..10; 0=bg, 11=sky)
AEROSCAPES_ID_TO_CLASS = {
    1: CLASS_TO_ID["person"],
    2: CLASS_TO_ID["bicycle_motorcycle"],
    3: CLASS_TO_ID["car"],
    4: CLASS_TO_ID["drone_uav"],
    5: CLASS_TO_ID["boat_ship"],
    6: CLASS_TO_ID["wildlife_large"],
    7: CLASS_TO_ID["obstacle_generic"],
    8: CLASS_TO_ID["building_wall"],
    9: CLASS_TO_ID["bush_hedge"],
    10: CLASS_TO_ID["road_paved"],
}

# OpenEarthMap (1..8; 0=nodata)
OPENEARTHMAP_ID_TO_CLASS = {
    1: CLASS_TO_ID["terrain_anomaly"],   # bareland
    2: CLASS_TO_ID["bush_hedge"],        # rangeland
    3: CLASS_TO_ID["courtyard_plaza"],   # developed_space
    4: CLASS_TO_ID["road_paved"],        # road
    5: CLASS_TO_ID["tree_single"],       # tree
    6: CLASS_TO_ID["water_body"],        # water
    7: CLASS_TO_ID["open_field"],        # agriculture
    8: CLASS_TO_ID["building_roof"],     # building
}

# UAVid RGB
UAVID_RGB_TO_CLASS = {
    (128, 0, 0): CLASS_TO_ID["building_roof"],
    (128, 64, 128): CLASS_TO_ID["road_paved"],
    (0, 128, 0): CLASS_TO_ID["tree_single"],
    (128, 128, 0): CLASS_TO_ID["bush_hedge"],
    (64, 0, 128): CLASS_TO_ID["car"],
    (192, 0, 192): CLASS_TO_ID["car"],
    (64, 64, 0): CLASS_TO_ID["person"],
}

# LoveDA
LOVEDA_ID_TO_CLASS = {
    2: CLASS_TO_ID["building_roof"],
    3: CLASS_TO_ID["road_paved"],
    4: CLASS_TO_ID["water_body"],
    5: CLASS_TO_ID["terrain_anomaly"],
    6: CLASS_TO_ID["forest_edge"],
    7: CLASS_TO_ID["open_field"],
}

# Irregular Facades (IRFs) RGB (exakt laut read_me.txt!)
IRFS_RGB_TO_CLASS = {
    (128, 0, 128): CLASS_TO_ID["bush_hedge"],
    (128, 0, 0): CLASS_TO_ID["building_wall"],
    (0, 128, 0): CLASS_TO_ID["window"],
    (128, 128, 0): CLASS_TO_ID["door"],
    (0, 0, 128): CLASS_TO_ID["fence_wall"],
}

# iSAID YOLO11-Seg (0..15 exakt laut iSAIDYolo11Seg/data.yaml!)
ISAID_ID_TO_CLASS = {
    1: CLASS_TO_ID["boat_ship"],         # ship
    2: CLASS_TO_ID["storage_tank"],      # storage_tank
    3: CLASS_TO_ID["sports_field"],      # baseball_diamond
    4: CLASS_TO_ID["sports_field"],      # tennis_court
    5: CLASS_TO_ID["sports_field"],      # basketball_court
    6: CLASS_TO_ID["sports_field"],      # Ground_Track_Field
    7: CLASS_TO_ID["bridge"],            # Bridge
    8: CLASS_TO_ID["truck"],             # Large_Vehicle
    9: CLASS_TO_ID["car"],               # Small_Vehicle
    10: CLASS_TO_ID["aircraft_heli"],    # Helicopter
    11: CLASS_TO_ID["swimming_pool"],    # Swimming_pool
    12: CLASS_TO_ID["roundabout"],       # Roundabout
    13: CLASS_TO_ID["sports_field"],     # Soccer_ball_field
    14: CLASS_TO_ID["aircraft_heli"],    # plane
    15: CLASS_TO_ID["harbor_dock"],      # Harbor
}

# TTPLA
TTPLA_LABEL_TO_CLASS = {
    "tower_lattice": CLASS_TO_ID["pylon"],
    "tower_tucohy": CLASS_TO_ID["pylon"],
    "tower_wooden": CLASS_TO_ID["power_pole"],
    "cable": CLASS_TO_ID["power_line"],
}

def mask_to_polys(mask_u8, cls_id, min_area=42, max_pts=72, eps_frac=0.0022):
    \"\"\"Hochpräzise Kontur-Extraktion (eps=0.0022, bis 72 Punkte -> messerscharfe 90°-Hausecken!).\"\"\"
    h, w = mask_u8.shape[:2]
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        eps = eps_frac * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        if len(approx) > max_pts:
            approx = approx[np.linspace(0, len(approx) - 1, max_pts, dtype=int)]
        out.append((area, cls_id, [(round(float(x)/w, 5), round(float(y)/h, 5)) for x, y in approx]))
    return out

def write_sample(split, stem, img_bgr, polys, stats, max_w=1280, max_instances=55):
    \"\"\"Speichert Bild + top-55 größte/wichtigste Polygone (verhindert VRAM-Spikes bei overlap_mask=False).\"\"\"
    if not polys:
        return False
    # Unterstützt sowohl (area, cid, pts) als auch (cid, pts)
    norm_polys = []
    for p in polys:
        if len(p) == 3:
            norm_polys.append(p)
        else:
            cid, pts = p
            xs = [pt[0] for pt in pts]; ys = [pt[1] for pt in pts]
            a_est = (max(xs) - min(xs)) * (max(ys) - min(ys))
            norm_polys.append((a_est, cid, pts))
    if len(norm_polys) > max_instances:
        norm_polys.sort(key=lambda x: -x[0])
        norm_polys = norm_polys[:max_instances]

    h, w = img_bgr.shape[:2]
    if w > max_w:
        img_bgr = cv2.resize(img_bgr, (max_w, max(1, int(h * max_w / w))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(DATA_OUT / "images" / split / f"{stem}.jpg"), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    lines = []
    for _, cid, pts in norm_polys:
        stats[AERIAL_CLASSES[cid]] += 1
        lines.append(f"{cid} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in pts))
    (DATA_OUT / "labels" / split / f"{stem}.txt").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    return True

def remap_yolo_seg_file(lb_p, id_map, max_instances=55):
    \"\"\"Liest eine bestehende YOLO-seg .txt Datei und mappt Klassen-IDs verlustfrei in unsere 38-Klassen-Taxonomie.\"\"\"
    out = []
    for ln in lb_p.read_text(errors="ignore").splitlines():
        ps = ln.strip().split()
        if len(ps) < 7:
            continue
        try:
            old_id = int(float(ps[0]))
            new_id = id_map.get(old_id)
            if new_id is None:
                continue
            coords = [max(0.0, min(1.0, float(v))) for v in ps[1:]]
            if len(coords) % 2 != 0:
                coords = coords[:-1]
            if len(coords) < 6:
                continue
            pts = [(round(coords[i], 5), round(coords[i + 1], 5)) for i in range(0, len(coords), 2)]
            if len(pts) > 72:
                idxs = np.linspace(0, len(pts) - 1, 72, dtype=int)
                pts = [pts[k] for k in idxs]
            xs = [pt[0] for pt in pts]; ys = [pt[1] for pt in pts]
            area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            if area < 0.00008:
                continue
            out.append((area, new_id, pts))
        except Exception:
            continue
    if len(out) > max_instances:
        out.sort(key=lambda x: -x[0])
        out = out[:max_instances]
    return out
            """
        ),
        _code(
            """
# === Schritt 1: Reduziertes, sauberes VisDrone (750 Train / 150 Val -> nur ~11% Anteil!) ===
VISDRONE_URLS = {
    "train": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
    "val":   "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
}
vd_dirs = {}
for split_k, url in VISDRONE_URLS.items():
    target_dir = RAW_DL / f"VisDrone2019-DET-{split_k}"
    if not target_dir.exists():
        zpath = RAW_DL / f"vd_{split_k}.zip"
        print(f"Lade VisDrone {split_k} ...")
        urllib.request.urlretrieve(url, zpath)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(RAW_DL)
        zpath.unlink(missing_ok=True)
    if target_dir.exists():
        vd_dirs[split_k] = target_dir

from ultralytics import SAM
rng = random.Random(42)
stats = Counter()
source_counts = Counter()

sam_model = None
try:
    sam_model = SAM("mobile_sam.pt")
    print("MobileSAM auf GPU bereit für VisDrone Box->Polygon!")
except Exception as exc:
    print("MobileSAM Fallback:", exc)

def boxes_to_polys_gpu(img_bgr, boxes_xyxy):
    h, w = img_bgr.shape[:2]
    if sam_model is not None and len(boxes_xyxy) <= 40:
        try:
            res = sam_model.predict(img_bgr, bboxes=[list(b) for b in boxes_xyxy], verbose=False)
            if res and res[0].masks is not None:
                masks = res[0].masks.data.cpu().numpy()
                out = []
                for i, b in enumerate(boxes_xyxy):
                    pts = None
                    if i < len(masks):
                        m_u8 = (cv2.resize(masks[i], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8) * 255
                        ps = mask_to_polys(m_u8, 0, min_area=12, max_pts=28, eps_frac=0.004)
                        if ps:
                            pts = ps[0][2]
                    if pts is None:
                        x1, y1, x2, y2 = b
                        pts = [(round(x1/w,5),round(y1/h,5)),(round(x2/w,5),round(y1/h,5)),(round(x2/w,5),round(y2/h,5)),(round(x1/w,5),round(y2/h,5))]
                    out.append(pts)
                return out
        except Exception:
            pass
    return [[(round(x1/w,5),round(y1/h,5)),(round(x2/w,5),round(y1/h,5)),(round(x2/w,5),round(y2/h,5)),(round(x1/w,5),round(y2/h,5))] for x1,y1,x2,y2 in boxes_xyxy]

MAX_VD = {"train": 750, "val": 150}
for sp, vd_root in vd_dirs.items():
    ann_files = sorted((vd_root / "annotations").glob("*.txt"))
    rng.shuffle(ann_files)
    cnt = 0
    for ann_p in ann_files:
        if cnt >= MAX_VD[sp]:
            break
        img_p = vd_root / "images" / f"{ann_p.stem}.jpg"
        if not img_p.exists(): continue
        img = cv2.imread(str(img_p))
        if img is None: continue
        boxes, cids = [], []
        for ln in ann_p.read_text(errors="ignore").splitlines():
            p = ln.strip().split(",")
            if len(p) < 6: continue
            bx, by, bw, bh = map(float, p[:4])
            sc, cat = int(p[4]), int(p[5])
            if sc == 0 or cat not in VISDRONE_TO_AERIAL or bw < 6 or bh < 6: continue
            boxes.append((bx, by, bx + bw, by + bh))
            cids.append(VISDRONE_TO_AERIAL[cat])
        if not boxes: continue
        order = sorted(range(len(boxes)), key=lambda i: (boxes[i][2]-boxes[i][0])*(boxes[i][3]-boxes[i][1]), reverse=True)[:35]
        boxes = [boxes[i] for i in order]; cids = [cids[i] for i in order]
        polys = list(zip(cids, boxes_to_polys_gpu(img, boxes)))
        if write_sample(sp, f"vd_{sp}_{cnt:05d}", img, polys, stats):
            cnt += 1; source_counts[f"visdrone_{sp}"] += 1
    print(f"VisDrone {sp} fertig: {cnt}")

# SAM SOFORT wieder entladen (gibt >3 GiB VRAM frei!)
if sam_model is not None:
    try: sam_model.to("cpu")
    except Exception: pass
    del sam_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
            """
        ),
        _code(
            """
# === Schritt 2: Auto-Discovery & Konvertierung ALLER 10 Open-Source-Datensätze unter /kaggle/input ===
KAGGLE_IN = Path("/kaggle/input")
ds_roots = []
if KAGGLE_IN.exists():
    for entry in sorted(KAGGLE_IN.iterdir()):
        if not entry.is_dir(): continue
        if entry.name.lower() == "datasets":
            for owner_dir in sorted(entry.iterdir()):
                if owner_dir.is_dir():
                    for slug_dir in sorted(owner_dir.iterdir()):
                        if slug_dir.is_dir():
                            ds_roots.append(slug_dir)
        else:
            ds_roots.append(entry)

print(f"Gefundene Kaggle-Datasets ({len(ds_roots)}):")
for d in ds_roots:
    print("  -", d)

for ds_dir in ds_roots:
    name_l = ds_dir.name.lower()
    print(f"\\n>>> Verarbeite: {ds_dir.name}")

    # 1) WHU Aerial Building Segmentation (exakte Einzelhaus-Dachpolygone im YOLO-seg-Format!)
    if "whu" in name_l:
        cnt = 0
        for sp_in, sp_out, lim in (("train", "train", 1100), ("val", "val", 180)):
            im_dirs = list(ds_dir.rglob(f"images/{sp_in}"))
            if not im_dirs: continue
            im_dir = im_dirs[0]
            lb_dir = im_dir.parent.parent / "labels" / sp_in
            if not lb_dir.exists(): continue
            im_list = sorted(im_dir.glob("*.*"))
            rng.shuffle(im_list)
            sub_cnt = 0
            for im_p in im_list:
                if sub_cnt >= lim: break
                lb_p = lb_dir / f"{im_p.stem}.txt"
                if not lb_p.exists(): continue
                polys = remap_yolo_seg_file(lb_p, {0: CLASS_TO_ID["building_roof"]}, max_instances=55)
                if not polys: continue
                img = cv2.imread(str(im_p))
                if img is None: continue
                if write_sample(sp_out, f"whu_{sp_out}_{sub_cnt:05d}", img, polys, stats):
                    sub_cnt += 1; cnt += 1; source_counts[f"whu_{sp_out}"] += 1
        print(f"  WHU Building fertig: {cnt} Bilder")

    # 2) iSAID YOLO11-Seg (15 scharfe Luftbild-Instanzklassen!)
    elif "isaid" in name_l:
        cnt = 0
        for sp_in, sp_out, lim in (("train", "train", 950), ("val", "val", 160)):
            im_dirs = [p for p in ds_dir.rglob("images") if p.parent.name.lower() == sp_in]
            if not im_dirs: continue
            im_dir = im_dirs[0]
            lb_dir = im_dir.parent / "labels"
            if not lb_dir.exists(): continue
            im_list = sorted(im_dir.glob("*.*"))
            rng.shuffle(im_list)
            sub_cnt = 0
            for im_p in im_list:
                if sub_cnt >= lim: break
                lb_p = lb_dir / f"{im_p.stem}.txt"
                if not lb_p.exists(): continue
                polys = remap_yolo_seg_file(lb_p, ISAID_ID_TO_CLASS, max_instances=55)
                if not polys: continue
                img = cv2.imread(str(im_p))
                if img is None: continue
                if write_sample(sp_out, f"isaid_{sp_out}_{sub_cnt:05d}", img, polys, stats):
                    sub_cnt += 1; cnt += 1; source_counts[f"isaid_{sp_out}"] += 1
        print(f"  iSAID fertig: {cnt} Bilder")

    # 3) OpenEarthMap (europäische/deutsche Städte wie Aachen, 0.25m GSD!)
    elif "openearthmap" in name_l:
        lbl_map = {}
        for lp in ds_dir.rglob("*.tif"):
            if "label" in str(lp.parent).lower() or "mask" in str(lp.parent).lower():
                lbl_map[lp.stem] = lp
        for lp in ds_dir.rglob("*.png"):
            if "label" in str(lp.parent).lower() or "mask" in str(lp.parent).lower():
                lbl_map[lp.stem] = lp
        im_cands = [p for p in ds_dir.rglob("*.tif") if "image" in str(p.parent).lower() and p.stem in lbl_map]
        if not im_cands:
            im_cands = [p for p in ds_dir.rglob("*.png") if "image" in str(p.parent).lower() and p.stem in lbl_map]
        rng.shuffle(im_cands)
        cnt = 0
        for im_p in im_cands[:1050]:
            img = cv2.imread(str(im_p))
            lbl = cv2.imread(str(lbl_map[im_p.stem]), cv2.IMREAD_UNCHANGED)
            if img is None or lbl is None: continue
            if lbl.ndim == 3: lbl = lbl[:, :, 0]
            polys = []
            for rid in np.unique(lbl):
                cid = OPENEARTHMAP_ID_TO_CLASS.get(int(rid))
                if cid is not None:
                    polys.extend(mask_to_polys((lbl == rid).astype(np.uint8) * 255, cid, min_area=64, max_pts=72, eps_frac=0.002))
            sp = "val" if ("val" in str(im_p.parent).lower() or rng.random() < 0.12) else "train"
            if write_sample(sp, f"oem_{cnt:05d}", img, polys, stats):
                cnt += 1; source_counts["openearthmap"] += 1
        print(f"  OpenEarthMap fertig: {cnt} Bilder (Labels gefunden: {len(lbl_map)})")

    # 4) AeroScapes UAV (reale Drohnen-Schrägbilder!)
    elif "aeroscapes" in name_l:
        mask_map = {}
        for mp in ds_dir.rglob("*.png"):
            pl = str(mp.parent).lower()
            if "segmentationclass" in pl and "visual" not in pl:
                mask_map[mp.stem] = mp
        im_cands = [p for p in ds_dir.rglob("*.jpg") if "jpegimages" in str(p.parent).lower() and p.stem in mask_map]
        rng.shuffle(im_cands)
        cnt = 0
        for im_p in im_cands[:950]:
            img = cv2.imread(str(im_p))
            lbl = cv2.imread(str(mask_map[im_p.stem]), cv2.IMREAD_UNCHANGED)
            if img is None or lbl is None: continue
            if lbl.ndim == 3: lbl = lbl[:, :, 0]
            polys = []
            for rid in np.unique(lbl):
                cid = AEROSCAPES_ID_TO_CLASS.get(int(rid))
                if cid is not None:
                    polys.extend(mask_to_polys((lbl == rid).astype(np.uint8) * 255, cid, min_area=60, max_pts=64, eps_frac=0.0025))
            sp = "val" if rng.random() < 0.12 else "train"
            if write_sample(sp, f"aero_{cnt:05d}", img, polys, stats):
                cnt += 1; source_counts["aeroscapes"] += 1
        print(f"  AeroScapes fertig: {cnt} Bilder (Masken gefunden: {len(mask_map)})")

    # 5) Irregular Facades (IRFs) — messerscharfe Gebäudefassaden, Fenster, Türen, Zäune!
    elif "facade" in name_l or "irfs" in name_l:
        im_cands = sorted(ds_dir.rglob("*.jpg"))
        rng.shuffle(im_cands)
        cnt = 0
        for im_p in im_cands[:520]:
            lb_p = im_p.with_suffix(".png")
            if not lb_p.exists(): continue
            img = cv2.imread(str(im_p))
            lb_bgr = cv2.imread(str(lb_p))
            if img is None or lb_bgr is None: continue
            lb_rgb = cv2.cvtColor(lb_bgr, cv2.COLOR_BGR2RGB)
            polys = []
            for col, cid in IRFS_RGB_TO_CLASS.items():
                m = np.all(lb_rgb == np.array(col, dtype=np.uint8), axis=2).astype(np.uint8) * 255
                if np.any(m):
                    polys.extend(mask_to_polys(m, cid, min_area=55, max_pts=72, eps_frac=0.002))
            sp = "val" if rng.random() < 0.12 else "train"
            if write_sample(sp, f"facade_{cnt:05d}", img, polys, stats):
                cnt += 1; source_counts["facades"] += 1
        print(f"  Irregular Facades fertig: {cnt} Bilder")

    # 6) Semantic Drone Dataset (TU Graz) — ALLE 400 hochauflösenden Bilder mit vollen 22 Klassen!
    elif "semantic" in name_l and "drone" in name_l:
        mask_map = {}
        for mp in ds_dir.rglob("*.png"):
            pl = str(mp).lower()
            if "label_images_semantic" in pl or ("semantic" in pl and "mask" in pl):
                mask_map[mp.stem] = mp
        cnt = 0
        for im_p in sorted(ds_dir.rglob("*.jpg")) + sorted(ds_dir.rglob("*.png")):
            pl = str(im_p).lower()
            if any(t in pl for t in ("mask", "label", "rgb_color")): continue
            lb_p = mask_map.get(im_p.stem)
            if lb_p is None: continue
            img = cv2.imread(str(im_p))
            lbl = cv2.imread(str(lb_p), cv2.IMREAD_UNCHANGED)
            if img is None or lbl is None: continue
            if lbl.ndim == 3: lbl = lbl[:, :, 0]
            polys = []
            for rid in np.unique(lbl):
                cid = SEMANTIC_DRONE_ID_TO_CLASS.get(int(rid))
                if cid is not None:
                    polys.extend(mask_to_polys((lbl == rid).astype(np.uint8) * 255, cid, min_area=64, max_pts=72, eps_frac=0.002))
            sp = "val" if rng.random() < 0.12 else "train"
            if write_sample(sp, f"semdrone_{cnt:05d}", img, polys, stats):
                cnt += 1; source_counts["semantic_drone"] += 1
        print(f"  Semantic Drone fertig: {cnt} Bilder")

    # 7) LoveDA (Urban & Rural Luftbilder)
    elif "loveda" in name_l:
        cand_imgs = [p for p in sorted(ds_dir.rglob("*.png")) if "images_png" in str(p.parent).lower()]
        rng.shuffle(cand_imgs)
        cnt = 0
        for im_p in cand_imgs[:650]:
            lb_p = im_p.parent.parent / "masks_png" / im_p.name
            if not lb_p.exists(): continue
            img = cv2.imread(str(im_p))
            lbl = cv2.imread(str(lb_p), cv2.IMREAD_UNCHANGED)
            if img is None or lbl is None: continue
            if lbl.ndim == 3: lbl = lbl[:, :, 0]
            polys = []
            for rid in np.unique(lbl):
                cid = LOVEDA_ID_TO_CLASS.get(int(rid))
                if cid is not None:
                    polys.extend(mask_to_polys((lbl == rid).astype(np.uint8) * 255, cid, min_area=64, max_pts=72, eps_frac=0.0022))
            sp = "val" if rng.random() < 0.12 else "train"
            if write_sample(sp, f"loveda_{cnt:05d}", img, polys, stats):
                cnt += 1; source_counts["loveda"] += 1
        print(f"  LoveDA fertig: {cnt} Bilder")

    # 8) UAVid (4K-Drohnenbilder)
    elif "uavid" in name_l:
        cand_imgs = [p for p in sorted(ds_dir.rglob("*.png")) if "images" in str(p.parent).lower() and "label" not in str(p.parent).lower()]
        rng.shuffle(cand_imgs)
        cnt = 0
        for im_p in cand_imgs[:400]:
            lb_p = im_p.parent.parent / "Labels" / im_p.name
            if not lb_p.exists(): continue
            img = cv2.imread(str(im_p))
            lb_bgr = cv2.imread(str(lb_p))
            if img is None or lb_bgr is None: continue
            lb_rgb = cv2.cvtColor(lb_bgr, cv2.COLOR_BGR2RGB)
            polys = []
            for col, cid in UAVID_RGB_TO_CLASS.items():
                m = np.all(lb_rgb == np.array(col, dtype=np.uint8), axis=2).astype(np.uint8) * 255
                if np.any(m):
                    polys.extend(mask_to_polys(m, cid, min_area=64, max_pts=72, eps_frac=0.0022))
            sp = "val" if rng.random() < 0.12 else "train"
            if write_sample(sp, f"uavid_{cnt:05d}", img, polys, stats):
                cnt += 1; source_counts["uavid"] += 1
        print(f"  UAVid fertig: {cnt} Bilder")

    # 9) TTPLA (Strommasten & Freileitungen)
    elif "ttpla" in name_l:
        cnt = 0
        # Unterstützt sowohl LabelMe JSON als auch YOLO .txt
        for jp in sorted(ds_dir.rglob("*.json"))[:1200]:
            try: d = json.loads(jp.read_text(encoding="utf-8"))
            except Exception: continue
            if not isinstance(d.get("shapes"), list): continue
            im_p = jp.with_suffix(".jpg")
            if not im_p.exists(): im_p = jp.with_suffix(".png")
            if not im_p.exists(): continue
            img = cv2.imread(str(im_p))
            if img is None: continue
            h, w = img.shape[:2]
            polys = []
            for sh in d["shapes"]:
                cid = TTPLA_LABEL_TO_CLASS.get(str(sh.get("label","")).lower())
                pts = sh.get("points") or []
                if cid is not None and len(pts) >= 3:
                    polys.append((cid, [(round(max(0,min(1,float(x)/w)),5), round(max(0,min(1,float(y)/h)),5)) for x,y in pts]))
            sp = "val" if rng.random() < 0.12 else "train"
            if write_sample(sp, f"ttpla_{cnt:05d}", img, polys, stats):
                cnt += 1; source_counts["ttpla"] += 1
        print(f"  TTPLA fertig: {cnt} Bilder")

    # 10) Unser eigenes AirSim Synth Pack (IDs 0..19 -> 1:1 kompatibel!)
    elif "airsim" in name_l or any(ds_dir.rglob("images/train")):
        cnt = 0
        id_map_0_19 = {i: i for i in range(20)}
        for tr_dir in ds_dir.rglob("images/train"):
            base = tr_dir.parent.parent
            for sp in ("train", "val"):
                s_im = base / "images" / sp
                s_lb = base / "labels" / sp
                if not s_im.exists(): continue
                for im_p in s_im.glob("*.*"):
                    lb_p = s_lb / f"{im_p.stem}.txt"
                    if not lb_p.exists(): continue
                    polys = remap_yolo_seg_file(lb_p, id_map_0_19, max_instances=55)
                    if not polys: continue
                    img = cv2.imread(str(im_p))
                    if img is None: continue
                    if write_sample(sp, f"airsim_{sp}_{cnt:05d}", img, polys, stats):
                        cnt += 1; source_counts[f"airsim_{sp}"] += 1
        print(f"  AirSim fertig: {cnt} Bilder")

# data.yaml schreiben
yaml_lines = [
    f"path: {DATA_OUT.resolve().as_posix()}",
    "train: images/train",
    "val: images/val",
    f"nc: {len(AERIAL_CLASSES)}",
    "names:",
] + [f"  {i}: {n}" for i, n in enumerate(AERIAL_CLASSES)]
(DATA_OUT / "data.yaml").write_text("\\n".join(yaml_lines) + "\\n", encoding="utf-8")

n_tr = len(list((DATA_OUT / "images" / "train").glob("*.jpg")))
n_va = len(list((DATA_OUT / "images" / "val").glob("*.jpg")))
print(f"\\n=== HYBRID-DATENSATZ v6 FERTIG: {n_tr} Train / {n_va} Val ({len(stats)} aktive Klassen) ===")
print("Quellen (Bilder):", dict(source_counts))
print("Polygone pro Klasse:", dict(stats.most_common()))
            """
        ),
        _code(
            """
# === Schritt 3: High-Detail YOLO11m-Seg Training (imgsz=960, native 240×240 Masken, overlap_mask=False!) ===
from ultralytics import YOLO

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

n_gpus = torch.cuda.device_count()
dev = list(range(n_gpus)) if n_gpus > 1 else (0 if n_gpus == 1 else "cpu")
# 4 pro T4-GPU (8 gesamt bei T4x2) -> sicher unter 11 GB VRAM bei yolo11m-seg + imgsz=960 + overlap_mask=False!
batch_sz = 4 * max(1, n_gpus)
print(f"Starte YOLO11m-seg Training: device={dev}, batch={batch_sz}, imgsz=960, mask_ratio=4 (240x240 native Masken!), epochs=55")

model = YOLO("yolo11m-seg.pt")
run_dir = TMP_ROOT / "runs" / "aerial_v6_38cls"
model.train(
    data=str(DATA_OUT / "data.yaml"),
    imgsz=960,
    epochs=55,
    batch=batch_sz,
    device=dev,
    mask_ratio=4,
    overlap_mask=False,
    retina_masks=True,
    cos_lr=True,
    lr0=0.008,
    lrf=0.01,
    mosaic=0.85,
    close_mosaic=12,
    copy_paste=0.2,
    degrees=15.0,
    scale=0.5,
    hsv_h=0.02,
    hsv_s=0.6,
    hsv_v=0.4,
    max_det=300,
    workers=4,
    project=str(TMP_ROOT / "runs"),
    name="aerial_v6_38cls",
    exist_ok=True,
)

best_pt = run_dir / "weights" / "best.pt"
if not best_pt.exists():
    best_pt = run_dir / "weights" / "last.pt"
assert best_pt.exists(), f"Kein Checkpoint gefunden in {run_dir}"
out_pt = WORK / "yolo11m-aerial-38cls-seg.pt"
shutil.copy2(best_pt, out_pt)
print(f"Bestes PT gespeichert: {out_pt} ({out_pt.stat().st_size / 1e6:.1f} MB)")
            """
        ),
        _code(
            """
# === Schritt 4: Statischer High-Res DirectML-ONNX-Export (imgsz=960, 240×240 Masken, opset=17) ===
final_m = YOLO(str(WORK / "yolo11m-aerial-38cls-seg.pt"))
exported = Path(final_m.export(format="onnx", imgsz=960, opset=17, dynamic=False, simplify=False))
out_onnx = WORK / "yolo11s-p2-seg.onnx"  # Drop-In-Dateiname für VisionTracker!
if exported.resolve() != out_onnx.resolve():
    shutil.copy2(exported, out_onnx)
# Zusätzlich unter klarem v6-Namen sichern
out_onnx_v6 = WORK / "yolo11m-aerial-38cls-seg.onnx"
if out_onnx.resolve() != out_onnx_v6.resolve():
    shutil.copy2(out_onnx, out_onnx_v6)
print(f"FERTIG! High-Detail 38-Klassen ONNX exportiert: {out_onnx_v6.name} ({out_onnx_v6.stat().st_size / 1e6:.1f} MB)")
            """
        ),
    ]

    out_dir = Path("dataset/kaggle_ready/push_kernel_v6")
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / "kaggle_train_aerial_v6_38cls.ipynb"
    nb_copy = Path("training/kaggle_train_aerial_v6_38cls.ipynb")

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_json = json.dumps(nb, indent=2, ensure_ascii=False)
    nb_path.write_text(nb_json, encoding="utf-8")
    nb_copy.write_text(nb_json, encoding="utf-8")

    # Kernel-Metadaten für sauberen eigenen Kaggle-v6-Kernel mit allen 10 verifizierten Open-Source-Datensätzen!
    meta = {
        "id": "theodordietzel/mavic-aerial-yolo11m-seg-38-classes-v6",
        "title": "Mavic Aerial YOLO11m Seg 38 Classes v6",
        "code_file": "kaggle_train_aerial_v6_38cls.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [
            "theodordietzel/mavic-airsim-aerial-p2-seg",
            "bulentsiyah/semantic-drone-dataset",
            "vincentadiasor/whu-aerial-imagery-dataset-segmentation",
            "aletbm/global-land-cover-mapping-openearthmap",
            "kooaslansefat/uav-segmentation-aeroscapes",
            "liushuyuu/irregular-facades-irfs",
            "awsaf49/uavid-semantic-segmentation-dataset",
            "mohammedjaveed/loveda-dataset",
            "redzapdos123/isaid-dataset-yolo11-seg-format",
            "fabriziotempo/ttpla-new-classes",
        ],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Notebook v6 syntaxgeprüft & erzeugt:", nb_path)
    print("Metadaten geschrieben:", meta_path)


if __name__ == "__main__":
    main()
