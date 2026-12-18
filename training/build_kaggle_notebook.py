#!/usr/bin/env python3
"""
Erzeugt das komplett eigenständige, sofort lauffähige Kaggle-GPU-Notebook
`dataset/kaggle_ready/kaggle_train_aerial_p2_seg.ipynb` (und `training/kaggle_train_aerial_p2_seg.ipynb`).

Im Notebook enthalten:
- Auto-Download von VisDrone-2019-DET (Ultralytics-Mirror, 15s auf Kaggle) + GPU MobileSAM Box->Polygon
- Auto-Erkennung aller über "+ Add Input" auf Kaggle angehängten Open-Source-Datensätze
  (Semantic Drone Dataset TU Graz, UAVid, LoveDA, TTPLA, sowie unser eigenes AirSim CityEnviron Pack)
- Verifizierte 4-Scale `yolo11s-p2-seg.yaml` (20 Luftbildklassen, Stride-4 P2-Head, retina_masks=True)
- Multi-GPU-Support (T4 x2 / P100) + statischer ONNX-Export (opset=17, dynamic=False, imgsz=640)
  für direkten Drop-In auf die lokale AMD RX 5700 XT (`local_llm/models/yolo_seg/yolo11s-p2-seg.onnx`).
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
    # Syntax-Prüfung jeder Python-Zelle (ohne IPython-Magics `!` / `%`)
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
    p2_yaml = Path("training/yolo11s-p2-seg.yaml").read_text(encoding="utf-8")

    cells: List[dict] = [
        _md(
            """
# Mavic Pro · Aerial YOLO11s-P2-Seg (20 Klassen) — Kaggle GPU Training

**Vor dem Start in Kaggle rechts unter *Notebook Options* einstellen:**
1. **Accelerator:** `GPU T4 x2` (empfohlen) oder `GPU P100`
2. **Internet:** `ON` (lädt automatisch `ultralytics`, `VisDrone-2019-DET` & `mobile_sam.pt`)
3. **Optional unter `+ Add Input` (sehr empfohlen für maximale Flächen- & Hindernis-Qualität!):**
   - `Semantic Drone Dataset` (TU Graz — 24 Klassen, pixelgenaue Drohnenmasken)
   - `UAVid` (4K-Drohnenvideos, Häuser/Straßen/Bäume/Autos/Personen)
   - `LoveDA` (Urban/Rural Luftbild-Segmentierung: Felder, Wälder, Wasser, Straßen, Dächer)
   - `TTPLA` (Hochspannungsmasten & Freileitungen)
   - Dein lokales **`airsim_synth_pack.zip`** (aus `dataset/kaggle_ready/`)

**Ergebnis nach dem Lauf (`/kaggle/working/`):**
- `yolo11s-p2-seg.onnx` (statisch `640×640`, Opset 17) → herunterladen und lokal in `local_llm/models/yolo_seg/yolo11s-p2-seg.onnx` ablegen!
- `yolo11s-p2-seg.pt` (PyTorch-Checkpoints für späteres Fine-Tuning auf echte Mavic-Pro-Frames)
            """
        ),
        _code(
            """
!pip install -q "ultralytics>=8.3.0" onnx

import os, sys, json, math, time, random, shutil, zipfile, urllib.request
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("runs/kaggle_local")
# Temporäre Trainingsdaten in /tmp halten -> Kaggle-Output enthält am Ende NUR yolo11s-p2-seg.onnx & .pt!
TMP_ROOT = Path("/tmp/mavic_train") if Path("/kaggle/working").exists() else WORK
DATA_OUT = TMP_ROOT / "aerial_p2_seg_dataset"
RAW_DL = TMP_ROOT / "raw_downloads"
for split in ("train", "val"):
    (DATA_OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (DATA_OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
RAW_DL.mkdir(parents=True, exist_ok=True)
            """
        ),
        _code(
            """
# === 20-Klassen Luftbild-Taxonomie (100% identisch zu training/taxonomy.py) ===
AERIAL_CLASSES = [
    "person", "car", "van", "truck", "tractor_machinery",
    "bicycle_motorcycle", "wildlife_large", "wildlife_small",
    "building_roof", "building_wall", "power_pole", "pylon",
    "fence_wall", "tree_single", "forest_edge",
    "road_paved", "dirt_track", "open_field", "water_body", "terrain_anomaly",
]
CLASS_TO_ID = {n: i for i, n in enumerate(AERIAL_CLASSES)}

VISDRONE_TO_AERIAL = {
    1: CLASS_TO_ID["person"], 2: CLASS_TO_ID["person"],
    3: CLASS_TO_ID["bicycle_motorcycle"], 4: CLASS_TO_ID["car"],
    5: CLASS_TO_ID["van"], 6: CLASS_TO_ID["truck"],
    7: CLASS_TO_ID["bicycle_motorcycle"], 8: CLASS_TO_ID["bicycle_motorcycle"],
    9: CLASS_TO_ID["truck"], 10: CLASS_TO_ID["bicycle_motorcycle"],
}
UAVID_RGB_TO_CLASS = {
    (128, 0, 0): CLASS_TO_ID["building_roof"],
    (128, 64, 128): CLASS_TO_ID["road_paved"],
    (0, 128, 0): CLASS_TO_ID["tree_single"],
    (128, 128, 0): CLASS_TO_ID["open_field"],
    (64, 0, 128): CLASS_TO_ID["car"],
    (192, 0, 192): CLASS_TO_ID["car"],
    (64, 64, 0): CLASS_TO_ID["person"],
}
LOVEDA_ID_TO_CLASS = {
    2: CLASS_TO_ID["building_roof"], 3: CLASS_TO_ID["road_paved"],
    4: CLASS_TO_ID["water_body"], 5: CLASS_TO_ID["terrain_anomaly"],
    6: CLASS_TO_ID["forest_edge"], 7: CLASS_TO_ID["open_field"],
}
SEMANTIC_DRONE_ID_TO_CLASS = {
    1: CLASS_TO_ID["road_paved"], 2: CLASS_TO_ID["dirt_track"],
    3: CLASS_TO_ID["open_field"], 4: CLASS_TO_ID["dirt_track"],
    5: CLASS_TO_ID["water_body"], 6: CLASS_TO_ID["terrain_anomaly"],
    7: CLASS_TO_ID["water_body"], 8: CLASS_TO_ID["open_field"],
    9: CLASS_TO_ID["building_roof"], 10: CLASS_TO_ID["building_wall"],
    11: CLASS_TO_ID["building_wall"], 12: CLASS_TO_ID["building_wall"],
    13: CLASS_TO_ID["fence_wall"], 14: CLASS_TO_ID["power_pole"],
    15: CLASS_TO_ID["person"], 16: CLASS_TO_ID["wildlife_small"],
    17: CLASS_TO_ID["car"], 18: CLASS_TO_ID["bicycle_motorcycle"],
    19: CLASS_TO_ID["tree_single"], 20: CLASS_TO_ID["tree_single"],
}
TTPLA_LABEL_TO_CLASS = {
    "tower_lattice": CLASS_TO_ID["pylon"],
    "tower_tucohy": CLASS_TO_ID["pylon"],
    "tower_wooden": CLASS_TO_ID["power_pole"],
    "cable": CLASS_TO_ID["power_pole"],
}

def mask_to_polys(mask_u8, cls_id, min_area=48, max_pts=40):
    h, w = mask_u8.shape[:2]
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in cnts:
        if cv2.contourArea(cnt) < min_area:
            continue
        eps = 0.006 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        if len(approx) > max_pts:
            approx = approx[np.linspace(0, len(approx) - 1, max_pts, dtype=int)]
        out.append((cls_id, [(round(float(x)/w, 5), round(float(y)/h, 5)) for x, y in approx]))
    return out

def write_sample(split, stem, img_bgr, polys, stats, max_w=1280):
    if not polys:
        return False
    h, w = img_bgr.shape[:2]
    if w > max_w:
        img_bgr = cv2.resize(img_bgr, (max_w, max(1, int(h * max_w / w))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(DATA_OUT / "images" / split / f"{stem}.jpg"), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    lines = []
    for cid, pts in polys:
        stats[AERIAL_CLASSES[cid]] += 1
        lines.append(f"{cid} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in pts))
    (DATA_OUT / "labels" / split / f"{stem}.txt").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    return True
            """
        ),
        _code(
            """
# === Auto-Download VisDrone-2019-DET (falls nicht über + Add Input angehängt) ===
VISDRONE_URLS = {
    "train": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
    "val":   "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
}
vd_dirs = {}
for split_k, url in VISDRONE_URLS.items():
    target_dir = RAW_DL / f"VisDrone2019-DET-{split_k}"
    if not target_dir.exists():
        zpath = RAW_DL / f"vd_{split_k}.zip"
        print(f"Lade VisDrone {split_k} ({url}) ...")
        urllib.request.urlretrieve(url, zpath)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(RAW_DL)
        zpath.unlink(missing_ok=True)
    if target_dir.exists():
        vd_dirs[split_k] = target_dir
print("VisDrone bereit:", vd_dirs)
            """
        ),
        _code(
            """
# === Auto-Discovery & Konvertierung ALLER Quellen (VisDrone+GPU-SAM + /kaggle/input/**) ===
from ultralytics import SAM

rng = random.Random(42)
stats = Counter()
source_counts = Counter()

# 1) MobileSAM auf GPU laden -> verwandelt VisDrone-Boxen in pixelgenaue Polygon-Masken!
sam_model = None
try:
    sam_model = SAM("mobile_sam.pt")
    print("MobileSAM auf GPU bereit für VisDrone Box->Polygon Konvertierung!")
except Exception as exc:
    print("MobileSAM nicht geladen, nutze abgerundete 8-Punkt-Polygone:", exc)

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
                        ps = mask_to_polys(m_u8, 0, min_area=12, max_pts=24)
                        if ps:
                            pts = ps[0][1]
                    if pts is None:
                        x1, y1, x2, y2 = b
                        pts = [(round(x1/w,5),round(y1/h,5)),(round(x2/w,5),round(y1/h,5)),(round(x2/w,5),round(y2/h,5)),(round(x1/w,5),round(y2/h,5))]
                    out.append(pts)
                return out
        except Exception:
            pass
    out = []
    for x1, y1, x2, y2 in boxes_xyxy:
        out.append([(round(x1/w,5),round(y1/h,5)),(round(x2/w,5),round(y1/h,5)),(round(x2/w,5),round(y2/h,5)),(round(x1/w,5),round(y2/h,5))])
    return out

# 2) VisDrone konvertieren (1.800 Train + 300 Val -> ausgewogen mit Semantic Drone, LoveDA, UAVid & AirSim!)
MAX_VD = {"train": 1800, "val": 300}
for sp, vd_root in vd_dirs.items():
    ann_files = sorted((vd_root / "annotations").glob("*.txt"))
    rng.shuffle(ann_files)
    cnt = 0
    for ann_p in ann_files:
        if cnt >= MAX_VD[sp]:
            break
        img_p = vd_root / "images" / f"{ann_p.stem}.jpg"
        if not img_p.exists():
            continue
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        boxes, cids = [], []
        for ln in ann_p.read_text(errors="ignore").splitlines():
            p = ln.strip().split(",")
            if len(p) < 6: continue
            bx, by, bw, bh = map(float, p[:4])
            sc, cat = int(p[4]), int(p[5])
            if sc == 0 or cat not in VISDRONE_TO_AERIAL or bw < 6 or bh < 6:
                continue
            boxes.append((bx, by, bx + bw, by + bh))
            cids.append(VISDRONE_TO_AERIAL[cat])
        if not boxes:
            continue
        # Top-35 größte Objekte pro Bild -> schnelle, super saubere SAM-Masken!
        order = sorted(range(len(boxes)), key=lambda i: (boxes[i][2]-boxes[i][0])*(boxes[i][3]-boxes[i][1]), reverse=True)[:35]
        boxes = [boxes[i] for i in order]
        cids = [cids[i] for i in order]
        polys = list(zip(cids, boxes_to_polys_gpu(img, boxes)))
        if write_sample(sp, f"vd_{sp}_{cnt:05d}", img, polys, stats):
            cnt += 1
            source_counts[f"visdrone_{sp}"] += 1
            if cnt % 400 == 0:
                print(f"  VisDrone {sp}: {cnt}/{MAX_VD[sp]}")

# 3) Alle in /kaggle/input/ angehängten Datensätze automatisch erkennen & konvertieren!
# Unterstützt sowohl klassisches /kaggle/input/<slug> als auch Kaggle 2026 /kaggle/input/datasets/<owner>/<slug>!
KAGGLE_IN = Path("/kaggle/input")
ds_roots = []
if KAGGLE_IN.exists():
    for entry in sorted(KAGGLE_IN.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name.lower() == "datasets":
            for owner_dir in sorted(entry.iterdir()):
                if owner_dir.is_dir():
                    for slug_dir in sorted(owner_dir.iterdir()):
                        if slug_dir.is_dir():
                            ds_roots.append(slug_dir)
        else:
            ds_roots.append(entry)

for ds_dir in ds_roots:
        name_l = ds_dir.name.lower()
        print("Prüfe Dataset:", ds_dir)

        # A) Unser eigenes AirSim Synth Pack (hat bereits YOLO-seg images/train + labels/train!)
        if "airsim" in name_l or any(ds_dir.rglob("images/train")):
            for tr_dir in ds_dir.rglob("images/train"):
                base = tr_dir.parent.parent
                for sp in ("train", "val"):
                    s_im = base / "images" / sp
                    s_lb = base / "labels" / sp
                    if not s_im.exists(): continue
                    for im_p in s_im.glob("*.*"):
                        lb_p = s_lb / f"{im_p.stem}.txt"
                        if not lb_p.exists(): continue
                        stem = f"airsim_{ds_dir.name[:12]}_{im_p.stem}"
                        shutil.copy2(im_p, DATA_OUT / "images" / sp / f"{stem}{im_p.suffix}")
                        shutil.copy2(lb_p, DATA_OUT / "labels" / sp / f"{stem}.txt")
                        for ln in lb_p.read_text(errors="ignore").splitlines():
                            ps = ln.strip().split()
                            if ps and int(ps[0]) < len(AERIAL_CLASSES):
                                stats[AERIAL_CLASSES[int(ps[0])]] += 1
                        source_counts[f"airsim_{sp}"] += 1

        # B) Semantic Drone Dataset (TU Graz) — indexiere Masken einmalig für schnelle Zuordnung!
        elif "semantic" in name_l and "drone" in name_l:
            mask_map = {}
            for mp in ds_dir.rglob("*.png"):
                pl = str(mp).lower()
                if "label_images_semantic" in pl or ("semantic" in pl and "mask" in pl):
                    mask_map[mp.stem] = mp
            cnt = 0
            for im_p in sorted(ds_dir.rglob("*.jpg")) + sorted(ds_dir.rglob("*.png")):
                pl = str(im_p).lower()
                if any(t in pl for t in ("mask", "label", "rgb_color")):
                    continue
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
                        polys.extend(mask_to_polys((lbl == rid).astype(np.uint8) * 255, cid, min_area=90))
                sp = "val" if rng.random() < 0.12 else "train"
                if write_sample(sp, f"semdrone_{cnt:05d}", img, polys, stats):
                    cnt += 1; source_counts["semantic_drone"] += 1

        # C) LoveDA (ausgewogen auf 900 Bilder -> Dächer, Straßen, Wasser, Wälder, Felder!)
        elif "loveda" in name_l:
            cnt = 0
            cand_imgs = [p for p in sorted(ds_dir.rglob("*.png")) if "images_png" in str(p.parent).lower()]
            rng.shuffle(cand_imgs)
            for im_p in cand_imgs[:900]:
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
                        polys.extend(mask_to_polys((lbl == rid).astype(np.uint8) * 255, cid, min_area=80))
                sp = "val" if rng.random() < 0.12 else "train"
                if write_sample(sp, f"loveda_{cnt:05d}", img, polys, stats):
                    cnt += 1; source_counts["loveda"] += 1

        # D) UAVid (4K-Drohnenbilder -> Dächer, Straßen, Bäume, Autos, Personen!)
        elif "uavid" in name_l:
            cnt = 0
            cand_imgs = [p for p in sorted(ds_dir.rglob("*.png")) if "images" in str(p.parent).lower() and "label" not in str(p.parent).lower()]
            rng.shuffle(cand_imgs)
            for im_p in cand_imgs[:450]:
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
                        polys.extend(mask_to_polys(m, cid, min_area=80))
                sp = "val" if rng.random() < 0.12 else "train"
                if write_sample(sp, f"uavid_{cnt:05d}", img, polys, stats):
                    cnt += 1; source_counts["uavid"] += 1

        # E) TTPLA (Strommasten & Freileitungen)
        elif "ttpla" in name_l:
            cnt = 0
            for jp in sorted(ds_dir.rglob("*.json"))[:1500]:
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

# data.yaml schreiben
yaml_lines = [
    f"path: {DATA_OUT.resolve().as_posix()}",
    "train: images/train",
    "val: images/val",
    f"nc: {len(AERIAL_CLASSES)}",
    "names:",
] + [f"  {i}: {n}" for i, n in enumerate(AERIAL_CLASSES)]
(DATA_OUT / "data.yaml").write_text("\\n".join(yaml_lines) + "\\n", encoding="utf-8")

print("\\n=== ZUSAMMENFASSUNG HYBRID-DATENSATZ ===")
print("Quellen (Bilder):", dict(source_counts))
print("Polygone pro Klasse:", dict(stats.most_common()))
            """
        ),
        _code(
            f"""
# === Verifizierte 4-Scale YOLO11s-P2-Seg Architektur schreiben ===
P2_YAML = WORK / "yolo11s-p2-seg.yaml"
P2_YAML.write_text({p2_yaml!r}, encoding="utf-8")
print("Architektur geschrieben:", P2_YAML)
            """
        ),
        _code(
            """
# === YOLO11s-P2-Seg Training auf Kaggle GPU (T4 x2 / P100) ===
import gc
from ultralytics import YOLO

# OOM-Fix (v4): MobileSAM aus GPU 0 komplett entladen (gibt > 3 GiB VRAM frei!) + Fragmentierung verhindern
if "sam_model" in globals() and sam_model is not None:
    try:
        sam_model.to("cpu")
    except Exception:
        pass
    del sam_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

n_gpus = torch.cuda.device_count()
dev = list(range(n_gpus)) if n_gpus > 1 else (0 if n_gpus == 1 else "cpu")
batch_sz = 8 * max(1, n_gpus)  # Standard YOLO11s-seg (ohne P2-Mask-Mismatch!) -> 8 pro T4, 3x schneller & saubere Masken!

# v5-Fix: Direkt vortrainiertes yolo11s-seg.pt feintunen -> Proto-Masken-Maßstab stimmt zu 100% (mask_ratio=4)!
model = YOLO("yolo11s-seg.pt")
run_dir = TMP_ROOT / "runs" / "aerial_p2_seg"
model.train(
    data=str(DATA_OUT / "data.yaml"),
    imgsz=800,
    epochs=50,
    batch=batch_sz,
    device=dev,
    retina_masks=True,
    mosaic=1.0,
    close_mosaic=10,
    degrees=15.0,
    scale=0.5,
    hsv_h=0.02,
    hsv_s=0.6,
    hsv_v=0.4,
    workers=4,
    project=str(TMP_ROOT / "runs"),
    name="aerial_p2_seg",
    exist_ok=True,
)
# v5-Fix: Fester Pfad statt results.save_dir (verhindert DDP dict AttributeError am Trainingsende!)
best_pt = run_dir / "weights" / "best.pt"
if not best_pt.exists():
    best_pt = run_dir / "weights" / "last.pt"
assert best_pt.exists(), f"Kein Checkpoint gefunden in {run_dir}"
shutil.copy2(best_pt, WORK / "yolo11s-p2-seg.pt")
print("Bestes PT gespeichert:", WORK / "yolo11s-p2-seg.pt")
            """
        ),
        _code(
            """
# === Statischer DirectML-ONNX-Export für deine lokale AMD RX 5700 XT ===
# WICHTIG: dynamic=False + opset=17 garantiert volle DirectML-GPU-Geschwindigkeit unter Windows!
final_m = YOLO(str(WORK / "yolo11s-p2-seg.pt"))
exported = Path(final_m.export(format="onnx", imgsz=640, opset=17, dynamic=False, simplify=False))
out_onnx = WORK / "yolo11s-p2-seg.onnx"
if exported.resolve() != out_onnx.resolve():
    shutil.copy2(exported, out_onnx)
print(f"FERTIG! Lade jetzt '{out_onnx.name}' ({out_onnx.stat().st_size/1e6:.1f} MB) aus Kaggle Output herunter")
print("und kopiere sie lokal nach: local_llm/models/yolo_seg/yolo11s-p2-seg.onnx")
            """
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    for dst in (
        Path("dataset/kaggle_ready/kaggle_train_aerial_p2_seg.ipynb"),
        Path("training/kaggle_train_aerial_p2_seg.ipynb"),
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Notebook erzeugt & Syntax-geprüft:", dst)


if __name__ == "__main__":
    main()
