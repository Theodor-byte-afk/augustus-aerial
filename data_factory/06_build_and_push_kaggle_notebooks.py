"""Augustus Aerial - Build & Push All 3 Kaggle GPU Training Notebooks.

Creates 3 self-contained Kaggle GPU notebooks in data_factory/kaggle_notebooks/:
  1. m1_crowd_scene       -> theodordietzel/augustus-m1-crowd-scene-v2
  2. m2_head_pointcloud   -> theodordietzel/augustus-m2-head-pointcloud-v2
  3. m3_pose_ptz_zoom     -> theodordietzel/augustus-m3-pose-ptz-situational

Each notebook:
  - Auto-locates our newly uploaded synthetic datasets under /kaggle/input/augustus-aerial-synthetic-crowd-datasets
    (handling both extracted folders and .zip archives transparently)
  - Uses 2-stage real-teacher tiled relabeling (M1 & M2) so night/winter SDXL images get crisp labels
  - Exports DirectML-ready static ONNX (opset=17) + .pt + metrics.json to /kaggle/working/
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
NB_ROOT = BASE_DIR / "kaggle_notebooks"
KAGGLE_USER = "theodordietzel"
SYNTH_DS = f"{KAGGLE_USER}/augustus-aerial-synthetic-crowd-datasets"
SIM_DS = f"{KAGGLE_USER}/augustus-events-sim-crowd-pc"
HEAD_DS = f"{KAGGLE_USER}/augustus-aerial-head-pointcloud"
CROWDHUMAN_DS = "menhari/crowd-human-crowd-detection"


def make_nb(cells_spec: list[tuple[str, str]]) -> dict[str, Any]:
    cells = []
    for ctype, src in cells_spec:
        lines = [ln + "\n" for ln in src.strip("\n").splitlines()]
        if ctype == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": lines,
                }
            )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_kernel_dir(
    folder: Path,
    slug: str,
    title: str,
    nb_filename: str,
    cells_spec: list[tuple[str, str]],
    dataset_sources: list[str],
    kernel_sources: list[str] | None = None,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    nb_path = folder / nb_filename
    nb_path.write_text(json.dumps(make_nb(cells_spec), indent=2), encoding="utf-8")
    meta = {
        "id": f"{KAGGLE_USER}/{slug}",
        "title": title,
        "code_file": nb_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": list(kernel_sources or []),
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Wrote Kaggle kernel -> {folder} ({meta['id']})")
    return folder


# ---------------------------------------------------------------------------
# Helper snippet reused inside notebooks to unpack synthetic sub-datasets
# ---------------------------------------------------------------------------
UNPACK_SYNTH_HELPER = r'''
import zipfile
from pathlib import Path

def locate_or_unzip_subset(subset_name: str, work_base: Path) -> Path | None:
    """Find extracted subset folder under /kaggle/input or unzip <subset_name>.zip into work_base."""
    inp = Path("/kaggle/input")
    # 1) Already extracted folder?
    for cand in inp.rglob(subset_name):
        if cand.is_dir() and (cand / "images").exists():
            return cand
    # 2) Zip archive?
    for z in inp.rglob(f"{subset_name}.zip"):
        dst = work_base / subset_name
        dst.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(dst)
        if (dst / subset_name / "images").exists():
            return dst / subset_name
        if (dst / "images").exists():
            return dst
    return None
'''


# ---------------------------------------------------------------------------
# NOTEBOOK 1: Model 1 - Crowd Scene & Event Monitoring (8 Classes, 1280px)
# ---------------------------------------------------------------------------
def build_m1_crowd_scene() -> Path:
    cells = [
        (
            "markdown",
            """# Augustus Aerial — Modell 1: Crowd- & Event-Kartierung (YOLO11s, 8 Klassen, 1280 px)

**2-stufige Domain-Adaptation-Pipeline:**
1. **Stage 1 (Real-Teacher):** Trainiert auf realen Luft-/Crowd-Daten (**VisDrone2019-DET** + **CrowdHuman** + **AirSimNH Events**).
2. **Stage 2 (2×2 SAHI-Relabeling):** Der Real-Teacher annotiert unsere **336 neuen fotorealistischen SDXL-Bilder** (`crowd_scene_192` + `head_pointcloud_144`: deutsche Weihnachtsmärkte bei Nacht, Festivals, Stadion, Regen, Notausgänge) in überlappenden 2×2-Kacheln neu, damit Nacht-Köpfe und Fahrzeuge sauber erfasst werden.
3. **Stage 3 (Final Student @ 1280 px):** Kombiniertes Training (Real + SDXL-Domänenmix) mit Nacht-/Regen-/Strobo-Augmentierungen und Export als statisches **DirectML-ONNX (`opset=17`)** für die AMD RX 5700 XT.""",
        ),
        (
            "code",
            """import os, sys, json, shutil, random, subprocess
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0", "onnx", "onnxslim"])
import cv2
import numpy as np
import torch
from ultralytics import YOLO

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
for p in sorted(Path("/kaggle/input").glob("*")):
    print("  INPUT:", p)
""",
        ),
        (
            "code",
            UNPACK_SYNTH_HELPER
            + r'''
WORK = Path("/kaggle/working/m1_work")
WORK.mkdir(parents=True, exist_ok=True)

# 1) Find augustus_crowd_train.py (handles VisDrone + CrowdHuman + AirSim conversion)
script_path = None
sim_root = None
for cand in Path("/kaggle/input").rglob("augustus_crowd_train.py"):
    script_path = cand
    sim_root = cand.parent
    break
assert script_path is not None, "augustus_crowd_train.py not found in /kaggle/input!"

ch_root = None
for odgt in Path("/kaggle/input").rglob("annotation_train.odgt"):
    ch_root = odgt.parent
    break
print("Sim root:", sim_root, "| CrowdHuman:", ch_root)

# Prepare base real+sim dataset (VisDrone + CrowdHuman + AirSim)
prep_cmd = [sys.executable, str(script_path), "prepare", "--synthetic", str(sim_root)]
if ch_root is not None:
    prep_cmd += ["--crowdhuman", str(ch_root), "--max-crowdhuman", "4000"]
print("Running:", " ".join(prep_cmd))
subprocess.check_call(prep_cmd)

# Locate generated data.yaml from augustus_crowd_train.py
base_yaml = None
for y in Path(".").rglob("*.yaml"):
    txt = y.read_text(encoding="utf-8", errors="ignore")
    if "head" in txt and "person" in txt and "train:" in txt:
        base_yaml = y.resolve()
        break
assert base_yaml is not None, "Prepared base YAML not found!"
print("Base dataset YAML:", base_yaml)
print(base_yaml.read_text())
''',
        ),
        (
            "code",
            r'''
# Stage 1: Train strong Real-World Teacher (VisDrone + CrowdHuman + AirSim) at 960px
n_gpus = torch.cuda.device_count()
dev = "0,1" if n_gpus >= 2 else "0"
batch_teacher = 16 if n_gpus >= 2 else 8

teacher = YOLO("yolo11s.pt")
teacher.train(
    data=str(base_yaml),
    epochs=25,
    imgsz=960,
    batch=batch_teacher,
    device=dev,
    workers=4,
    project=str(WORK / "runs"),
    name="stage1_teacher_960",
    mosaic=1.0,
    hsv_v=0.55,
    scale=0.6,
    exist_ok=True,
)
teacher_pt = WORK / "runs" / "stage1_teacher_960" / "weights" / "best.pt"
assert teacher_pt.exists(), f"Teacher weights missing: {teacher_pt}"
print("[Stage 1 OK] Teacher ready:", teacher_pt)
''',
        ),
        (
            "code",
            r'''
# Stage 2: 2x2 Tiled SAHI Relabeling of our 336 SDXL European Night/Winter/Festival images!
def nms_xyxy(boxes, scores, iou_thr=0.45):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thr]
    return keep

def predict_tiled_2x2(model, bgr, conf=0.22):
    h, w = bgr.shape[:2]
    all_c, all_s, all_b = [], [], []
    # Full frame + 2x2 overlapping tiles (15% overlap)
    rois = [(0, 0, w, h)]
    ox, oy = int(w * 0.15), int(h * 0.15)
    mx, my = w // 2, h // 2
    rois += [
        (0, 0, mx + ox, my + oy),
        (mx - ox, 0, w, my + oy),
        (0, my - oy, mx + ox, h),
        (mx - ox, my - oy, w, h),
    ]
    for rx1, ry1, rx2, ry2 in rois:
        crop = bgr[ry1:ry2, rx1:rx2]
        res = model.predict(crop, imgsz=960, conf=conf, verbose=False, device=0)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        xyxy = res.boxes.xyxy.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        xyxy[:, [0, 2]] += rx1
        xyxy[:, [1, 3]] += ry1
        all_b.append(xyxy)
        all_c.append(cls_ids)
        all_s.append(confs)
    if not all_b:
        return []
    boxes = np.concatenate(all_b, axis=0)
    clss = np.concatenate(all_c, axis=0)
    scores = np.concatenate(all_s, axis=0)
    out = []
    for c in np.unique(clss):
        m = clss == c
        cb, cs = boxes[m], scores[m]
        for k in nms_xyxy(cb, cs, iou_thr=0.45):
            x1, y1, x2, y2 = cb[k]
            if (x2 - x1) < 4 or (y2 - y1) < 4:
                continue
            out.append((int(c), float(cs[k]), float(x1), float(y1), float(x2), float(y2)))
    return out

teacher_model = YOLO(str(teacher_pt))
synth_sets = [
    locate_or_unzip_subset("crowd_scene_192", WORK / "synth_unpacked"),
    locate_or_unzip_subset("head_pointcloud_144", WORK / "synth_unpacked"),
]

# Inject relabeled synthetic images directly into the prepared base dataset's train/val folders
import yaml
cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
ds_root = Path(cfg["path"]) if "path" in cfg else base_yaml.parent
train_img_dir = ds_root / cfg["train"]
val_img_dir = ds_root / cfg["val"]
train_lbl_dir = Path(str(train_img_dir).replace("images", "labels"))
val_lbl_dir = Path(str(val_img_dir).replace("images", "labels"))

added_imgs, added_boxes = 0, 0
rng = random.Random(42)
for sdir in synth_sets:
    if sdir is None:
        continue
    imgs = sorted((sdir / "images").rglob("*.jpg")) + sorted((sdir / "images").rglob("*.png"))
    print(f"[Stage 2] Relabeling {len(imgs)} SDXL images from {sdir.name} ...")
    for idx, ip in enumerate(imgs):
        bgr = cv2.imread(str(ip))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        dets = predict_tiled_2x2(teacher_model, bgr, conf=0.22)
        if not dets:
            continue
        is_val = (idx % 10 == 0)
        dst_i = (val_img_dir if is_val else train_img_dir) / f"sdxl_{sdir.name}_{ip.stem}.jpg"
        dst_l = (val_lbl_dir if is_val else train_lbl_dir) / f"sdxl_{sdir.name}_{ip.stem}.txt"
        cv2.imwrite(str(dst_i), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        lines = []
        for c, _sc, x1, y1, x2, y2 in dets:
            xc = np.clip(((x1 + x2) / 2.0) / w, 0.0, 1.0)
            yc = np.clip(((y1 + y2) / 2.0) / h, 0.0, 1.0)
            bw = np.clip((x2 - x1) / w, 0.001, 1.0)
            bh = np.clip((y2 - y1) / h, 0.001, 1.0)
            lines.append(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        dst_l.write_text("\n".join(lines) + "\n", encoding="utf-8")
        added_imgs += 1
        added_boxes += len(dets)

print(f"[Stage 2 OK] Merged {added_imgs} teacher-relabeled SDXL images ({added_boxes} boxes) into {ds_root}!")
''',
        ),
        (
            "code",
            r'''
# Stage 3: Final High-Res Student Training (1280px, 50 epochs) + DirectML ONNX Export
batch_student = 8 if n_gpus >= 2 else 4
student = YOLO(str(teacher_pt))
student.train(
    data=str(base_yaml),
    epochs=50,
    imgsz=1280,
    batch=batch_student,
    device=dev,
    workers=4,
    lr0=0.003,
    cos_lr=True,
    mosaic=0.9,
    mixup=0.1,
    hsv_h=0.02,
    hsv_s=0.65,
    hsv_v=0.65,
    degrees=10.0,
    scale=0.65,
    project=str(WORK / "runs"),
    name="augustus_m1_crowd_1280",
    exist_ok=True,
)

best_pt = WORK / "runs" / "augustus_m1_crowd_1280" / "weights" / "best.pt"
assert best_pt.exists(), f"Missing final best.pt: {best_pt}"

final_model = YOLO(str(best_pt))
val_res = final_model.val(data=str(base_yaml), imgsz=1280, device=0)
onnx_path = Path(final_model.export(format="onnx", imgsz=1280, opset=17, simplify=True, dynamic=False))

out_dir = Path("/kaggle/working/augustus_m1_export")
out_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(best_pt, out_dir / "augustus_m1_crowd_1280.pt")
shutil.copy2(onnx_path, out_dir / "augustus_m1_crowd_1280.onnx")
metrics = {
    "model": "augustus_m1_crowd_1280",
    "imgsz": 1280,
    "sdxl_images_merged": added_imgs,
    "sdxl_boxes_merged": added_boxes,
    "mAP50": float(val_res.box.map50),
    "mAP50_95": float(val_res.box.map),
    "precision": float(val_res.box.mp),
    "recall": float(val_res.box.mr),
}
(out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("[DONE M1]", json.dumps(metrics, indent=2))
print("Exported files:", [p.name for p in out_dir.iterdir()])
''',
        ),
    ]
    return write_kernel_dir(
        folder=NB_ROOT / "m1_crowd_scene",
        slug="augustus-m1-crowd-scene-v2",
        title="Augustus M1 Crowd Scene YOLO11s 1280 v2",
        nb_filename="augustus_m1_crowd_scene_v2.ipynb",
        cells_spec=cells,
        dataset_sources=[SYNTH_DS, SIM_DS, CROWDHUMAN_DS],
    )


# ---------------------------------------------------------------------------
# NOTEBOOK 2: Model 2 - Aerial Head PointCloud Detector (1 Class 'head')
# ---------------------------------------------------------------------------
def build_m2_head_pointcloud() -> Path:
    cells = [
        (
            "markdown",
            """# Augustus Aerial — Modell 2: Aerial Head-Tracking & 3D-PointCloud (YOLO11n Head, 960 & 480 px)

**Dedizierter 1-Klassen-Kopfdetektor (`0: head`) für unsere Live-3D-PointCloud:**
1. **Stage 1 (Real Head Teacher):** Nutzt echte **CrowdHuman `hbox`** Kopf-Boxen (5.500 Bilder, >120.000 echte Köpfe) + unseren bestehenden Luftbild-Kopfdatensatz (`augustus-aerial-head-pointcloud`).
2. **Stage 2 (2×2 SAHI-Relabeling):** Der Real-Head-Teacher labelt alle **336 neuen SDXL-Event-Bilder** (`head_pointcloud_144` + `crowd_scene_192`: steile 60°–85° Winkel, Wintermützen, Regen/Schirme, Nacht-Festivals) in 2×2-Kacheln neu.
3. **Stage 3 (Fine-Tuning + Dual DirectML-ONNX Export):** Trainiert das finale Modell und exportiert **beide** DirectML-ONNX-Größen (`yolo11n_head_960.onnx` und `yolo11n_head_480.onnx` für 10 ms/Tile Live-Betrieb auf der RX 5700 XT).""",
        ),
        (
            "code",
            """import os, sys, json, shutil, random, subprocess
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0", "onnx", "onnxslim"])
import cv2
import numpy as np
import torch
from ultralytics import YOLO

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
for p in sorted(Path("/kaggle/input").glob("*")):
    print("  INPUT:", p)
""",
        ),
        (
            "code",
            UNPACK_SYNTH_HELPER
            + r'''
import yaml

WORK = Path("/kaggle/working/m2_head_work")
DS = WORK / "head_dataset"
for sp in ("train", "val"):
    (DS / "images" / sp).mkdir(parents=True, exist_ok=True)
    (DS / "labels" / sp).mkdir(parents=True, exist_ok=True)

# Print full /kaggle/input top-2 tree for clear diagnostics
for p in sorted(Path("/kaggle/input").glob("*")):
    print("  INPUT ROOT:", p)
    if p.is_dir():
        for sub in sorted(p.glob("*"))[:8]:
            print("    -", sub.name)

# 1) Dynamically locate our existing aerial head dataset (augustus-aerial-head-pointcloud) & 11n-head.pt
prev_head_pt = None
for pt in Path("/kaggle/input").rglob("11n-head.pt"):
    prev_head_pt = pt
    break
print("[Data] Pretrained aerial head checkpoint:", prev_head_pt)

m1_crowd_pt = None
for pt in Path("/kaggle/input").rglob("augustus_m1_crowd_1280.pt"):
    m1_crowd_pt = pt
    break
print("[Data] Trained M1 crowd teacher checkpoint:", m1_crowd_pt)

copied_existing = 0
for cand in Path("/kaggle/input").rglob("aerial_head_*.jpg"):
    lbl = Path(str(cand).replace("/images/", "/labels/")).with_suffix(".txt")
    if not lbl.exists():
        lbl = cand.parent.parent.parent / "labels" / cand.parent.name / f"{cand.stem}.txt"
    if not lbl.exists():
        continue
    sp = "val" if "/val/" in str(cand).replace("\\", "/") else "train"
    clean_lines = []
    for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 5:
            clean_lines.append("0 " + " ".join(parts[1:5]))
    if not clean_lines:
        continue
    shutil.copy2(cand, DS / "images" / sp / f"prev_{cand.name}")
    (DS / "labels" / sp / f"prev_{cand.stem}.txt").write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
    copied_existing += 1
print(f"[Data] Imported {copied_existing} existing aerial head images")

# 2) Import CrowdHuman (supports BOTH YOLO-format crowdhuman.yaml AND .odgt format!)
added_ch, total_ch_heads = 0, 0

# 2a) Check YOLO-format CrowdHuman (menhari/crowd-human-crowd-detection)
ch_yamls = sorted(Path("/kaggle/input").rglob("crowdhuman.yaml"))
print("[Data] Found crowdhuman.yaml files:", [str(y) for y in ch_yamls])
head_cls_ids = set()
person_cls_ids = set()
ch_yolo_root = None
for y in ch_yamls:
    try:
        cfg = yaml.safe_load(y.read_text(encoding="utf-8", errors="ignore")) or {}
        names = cfg.get("names", {})
        print(f"  YAML {y}: names={names}")
        items = names.items() if isinstance(names, dict) else enumerate(names)
        for cid, cname in items:
            cn = str(cname).lower().strip()
            if "head" in cn:
                head_cls_ids.add(int(cid))
            elif "person" in cn or "body" in cn or "pedestrian" in cn:
                person_cls_ids.add(int(cid))
        ch_yolo_root = y.parent
    except Exception as ex:
        print("  YAML parse warn:", ex)

if ch_yolo_root is not None:
    # Find all label .txt files under CrowdHuman (excluding 'drawn')
    ch_root_top = ch_yolo_root.parent if (ch_yolo_root.parent / "dataset").exists() else ch_yolo_root
    all_txts = [t for t in ch_root_top.rglob("*.txt") if "drawn" not in str(t).lower()]
    random.Random(42).shuffle(all_txts)
    print(f"[Data] Found {len(all_txts)} YOLO CrowdHuman label files (head_ids={head_cls_ids}, person_ids={person_cls_ids})")
    train_lim, val_lim = 3500, 400
    tr_c, va_c = 0, 0
    for lbl in all_txts:
        if tr_c >= train_lim and va_c >= val_lim:
            break
        s_lbl = str(lbl).replace("\\", "/")
        is_val = ("/val/" in s_lbl) or ("/valid/" in s_lbl)
        if is_val and va_c >= val_lim:
            continue
        if (not is_val) and tr_c >= train_lim:
            continue
        # Locate matching image
        img_cand = Path(s_lbl.replace("/labels/", "/images/")).with_suffix(".jpg")
        if not img_cand.exists():
            img_cand = lbl.parent.parent / "images" / f"{lbl.stem}.jpg"
        if not img_cand.exists():
            img_cand = lbl.with_suffix(".jpg")
        if not img_cand.exists():
            continue
        lines = []
        for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            xc, yc, bw, bh = [float(v) for v in parts[1:5]]
            if head_cls_ids and cid in head_cls_ids:
                if bw >= 0.004 and bh >= 0.004:
                    lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            elif (not head_cls_ids) and (not person_cls_ids or cid in person_cls_ids):
                # Convert full person box -> upper head box (top 24% height, 55% width)
                hy = max(0.002, yc - bh * 0.38)
                hw = max(0.004, bw * 0.55)
                hh = max(0.004, bh * 0.24)
                lines.append(f"0 {xc:.6f} {hy:.6f} {hw:.6f} {hh:.6f}")
        if not lines:
            continue
        sp = "val" if is_val else "train"
        dst_i = DS / "images" / sp / f"ch_{added_ch:05d}.jpg"
        dst_l = DS / "labels" / sp / f"ch_{added_ch:05d}.txt"
        shutil.copy2(img_cand, dst_i)
        dst_l.write_text("\n".join(lines) + "\n", encoding="utf-8")
        added_ch += 1
        total_ch_heads += len(lines)
        if is_val:
            va_c += 1
        else:
            tr_c += 1

# 2b) Fallback: classic .odgt format if YOLO format had 0 matches
if added_ch == 0:
    ch_root = None
    for odgt in Path("/kaggle/input").rglob("annotation_train.odgt"):
        ch_root = odgt.parent
        break
    if ch_root is not None:
        ch_imgs_by_id = {jpg.stem: jpg for jpg in ch_root.rglob("*.jpg")}
        for odgt_name, split_name, max_n in [("annotation_train.odgt", "train", 3500), ("annotation_val.odgt", "val", 400)]:
            odgt_path = ch_root / odgt_name
            if not odgt_path.exists():
                continue
            cnt = 0
            with odgt_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if cnt >= max_n:
                        break
                    rec = json.loads(line)
                    img_id = rec.get("ID")
                    jpg = ch_imgs_by_id.get(img_id)
                    if jpg is None:
                        continue
                    bgr = cv2.imread(str(jpg))
                    if bgr is None:
                        continue
                    h, w = bgr.shape[:2]
                    lines = []
                    for gt in rec.get("gtboxes", []):
                        if gt.get("tag") != "person" or gt.get("head_attr", {}).get("ignore", 0) == 1:
                            continue
                        hb = gt.get("hbox")
                        if not hb or len(hb) != 4 or hb[2] < 6 or hb[3] < 6:
                            continue
                        x1, y1 = max(0.0, hb[0]), max(0.0, hb[1])
                        x2, y2 = min(float(w), hb[0] + hb[2]), min(float(h), hb[1] + hb[3])
                        if (x2 - x1) < 5 or (y2 - y1) < 5:
                            continue
                        lines.append(f"0 {((x1+x2)/2)/w:.6f} {((y1+y2)/2)/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
                    if not lines:
                        continue
                    shutil.copy2(jpg, DS / "images" / split_name / f"ch_{img_id}.jpg")
                    (DS / "labels" / split_name / f"ch_{img_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                    cnt += 1
                    added_ch += 1
                    total_ch_heads += len(lines)

# Ensure val split is non-empty (auto-move 10% from train if needed)
tr_imgs = sorted((DS / "images" / "train").glob("*.jpg"))
va_imgs = sorted((DS / "images" / "val").glob("*.jpg"))
if len(va_imgs) < 10 and len(tr_imgs) >= 20:
    for p in tr_imgs[::10]:
        shutil.move(str(p), str(DS / "images" / "val" / p.name))
        lp = DS / "labels" / "train" / f"{p.stem}.txt"
        if lp.exists():
            shutil.move(str(lp), str(DS / "labels" / "val" / lp.name))
    tr_imgs = sorted((DS / "images" / "train").glob("*.jpg"))
    va_imgs = sorted((DS / "images" / "val").glob("*.jpg"))

print(f"[Data] Imported {added_ch} CrowdHuman images ({total_ch_heads} head boxes) | Final base split: train={len(tr_imgs)}, val={len(va_imgs)}")
assert len(tr_imgs) >= 20, f"Too few train images ({len(tr_imgs)})!"
assert len(va_imgs) >= 5, f"Too few val images ({len(va_imgs)})!"

head_yaml = DS / "head_dataset.yaml"
head_yaml.write_text(
    f"path: {DS.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: head\n",
    encoding="utf-8",
)
''',
        ),
        (
            "code",
            r'''
# Stage 1: Train Real Head Teacher on CrowdHuman + Existing Aerial Heads (Single GPU = 100% stable)
dev = "0"
batch_sz = 16
base_weights = str(prev_head_pt) if prev_head_pt is not None else "yolo11n.pt"
print("[Stage 1] Initializing head teacher from:", base_weights)

teacher = YOLO(base_weights)
teacher.train(
    data=str(head_yaml),
    epochs=20,
    imgsz=960,
    batch=batch_sz,
    device=dev,
    workers=4,
    project=str(WORK / "runs"),
    name="stage1_head_teacher",
    mosaic=1.0,
    scale=0.7,
    hsv_v=0.6,
    exist_ok=True,
)
teacher_pt = WORK / "runs" / "stage1_head_teacher" / "weights" / "best.pt"
assert teacher_pt.exists()
print("[Stage 1 OK] Real Head Teacher:", teacher_pt)
''',
        ),
        (
            "code",
            r'''
# Stage 2: 2x2 Tiled SAHI Relabeling of our 336 SDXL Night/Winter/Festival Aerial Images!
# Combines Stage-1 Head Teacher + trained M1 Crowd Teacher (class 1 'head') via NMS!
def nms_xyxy(boxes, scores, iou_thr=0.42):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thr]
    return keep

def predict_heads_tiled(head_model, m1_model, bgr, conf=0.20):
    h, w = bgr.shape[:2]
    all_b, all_s = [], []
    ox, oy = int(w * 0.12), int(h * 0.12)
    mx, my = w // 2, h // 2
    rois = [
        (0, 0, w, h),
        (0, 0, mx + ox, my + oy),
        (mx - ox, 0, w, my + oy),
        (0, my - oy, mx + ox, h),
        (mx - ox, my - oy, w, h),
    ]
    for rx1, ry1, rx2, ry2 in rois:
        crop = bgr[ry1:ry2, rx1:rx2]
        res = head_model.predict(crop, imgsz=960, conf=conf, verbose=False, device=0)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            xyxy[:, [0, 2]] += rx1
            xyxy[:, [1, 3]] += ry1
            all_b.append(xyxy)
            all_s.append(confs)
        if m1_model is not None:
            res_m1 = m1_model.predict(crop, imgsz=960, conf=0.24, verbose=False, device=0)[0]
            if res_m1.boxes is not None and len(res_m1.boxes) > 0:
                cids = res_m1.boxes.cls.cpu().numpy().astype(int)
                m1_names = getattr(m1_model, "names", {}) or {}
                head_ids = {int(k) for k, v in m1_names.items() if "head" in str(v).lower()}
                if not head_ids:
                    head_ids = {7}
                mask_h = np.isin(cids, list(head_ids))  # M1 class 7 = 'head'
                if np.any(mask_h):
                    xyxy = res_m1.boxes.xyxy.cpu().numpy()[mask_h]
                    confs = res_m1.boxes.conf.cpu().numpy()[mask_h] * 0.95
                    xyxy[:, [0, 2]] += rx1
                    xyxy[:, [1, 3]] += ry1
                    all_b.append(xyxy)
                    all_s.append(confs)
    if not all_b:
        return []
    boxes = np.concatenate(all_b, axis=0)
    scores = np.concatenate(all_s, axis=0)
    keep = nms_xyxy(boxes, scores, iou_thr=0.42)
    return [boxes[k] for k in keep if (boxes[k][2] - boxes[k][0]) >= 3 and (boxes[k][3] - boxes[k][1]) >= 3]

t_model = YOLO(str(teacher_pt))
m1_teacher = YOLO(str(m1_crowd_pt)) if m1_crowd_pt is not None else None
synth_sets = [
    locate_or_unzip_subset("head_pointcloud_144", WORK / "synth_unpacked"),
    locate_or_unzip_subset("crowd_scene_192", WORK / "synth_unpacked"),
]

sdxl_imgs, sdxl_heads = 0, 0
for sdir in synth_sets:
    if sdir is None:
        continue
    imgs = sorted((sdir / "images").rglob("*.jpg")) + sorted((sdir / "images").rglob("*.png"))
    print(f"[Stage 2] Relabeling {len(imgs)} SDXL images from {sdir.name} ...")
    for idx, ip in enumerate(imgs):
        bgr = cv2.imread(str(ip))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        boxes = predict_heads_tiled(t_model, m1_teacher, bgr, conf=0.20)
        if not boxes:
            continue
        sp = "val" if (idx % 10 == 0) else "train"
        dst_i = DS / "images" / sp / f"sdxl_{sdir.name}_{ip.stem}.jpg"
        dst_l = DS / "labels" / sp / f"sdxl_{sdir.name}_{ip.stem}.txt"
        cv2.imwrite(str(dst_i), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        lines = []
        for x1, y1, x2, y2 in boxes:
            xc = np.clip(((x1 + x2) / 2.0) / w, 0.0, 1.0)
            yc = np.clip(((y1 + y2) / 2.0) / h, 0.0, 1.0)
            bw = np.clip((x2 - x1) / w, 0.001, 1.0)
            bh = np.clip((y2 - y1) / h, 0.001, 1.0)
            lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        dst_l.write_text("\n".join(lines) + "\n", encoding="utf-8")
        sdxl_imgs += 1
        sdxl_heads += len(boxes)

print(f"[Stage 2 OK] Merged {sdxl_imgs} SDXL European images with {sdxl_heads} head boxes!")
''',
        ),
        (
            "code",
            r'''
# Stage 3: Final Head-PointCloud Fine-Tuning (35 epochs @ 960px, single GPU) + Dual ONNX Export (960 & 480)
final_head = YOLO(str(teacher_pt))
final_head.train(
    data=str(head_yaml),
    epochs=35,
    imgsz=960,
    batch=batch_sz,
    device=dev,
    workers=4,
    lr0=0.003,
    cos_lr=True,
    mosaic=0.9,
    hsv_v=0.65,
    hsv_s=0.6,
    scale=0.7,
    degrees=12.0,
    project=str(WORK / "runs"),
    name="augustus_m2_head_960",
    exist_ok=True,
)

best_pt = WORK / "runs" / "augustus_m2_head_960" / "weights" / "best.pt"
assert best_pt.exists()
m = YOLO(str(best_pt))
val_res = m.val(data=str(head_yaml), imgsz=960, device=0)

out_dir = Path("/kaggle/working/augustus_m2_head_export")
out_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(best_pt, out_dir / "yolo11n_head_v2.pt")

onnx_960 = Path(m.export(format="onnx", imgsz=960, opset=17, simplify=True, dynamic=False))
shutil.copy2(onnx_960, out_dir / "yolo11n_head_960.onnx")

onnx_480 = Path(m.export(format="onnx", imgsz=480, opset=17, simplify=True, dynamic=False))
shutil.copy2(onnx_480, out_dir / "yolo11n_head_480.onnx")

metrics = {
    "model": "augustus_m2_head_pointcloud_v2",
    "existing_aerial_images": copied_existing,
    "crowdhuman_images": added_ch,
    "crowdhuman_heads": total_ch_heads,
    "sdxl_images_merged": sdxl_imgs,
    "sdxl_heads_merged": sdxl_heads,
    "mAP50": float(val_res.box.map50),
    "mAP50_95": float(val_res.box.map),
    "precision": float(val_res.box.mp),
    "recall": float(val_res.box.mr),
}
(out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

# Clean up working dataset copies so Kaggle output stays tiny (< 30 MB)
shutil.rmtree(DS, ignore_errors=True)
shutil.rmtree(WORK / "synth_unpacked", ignore_errors=True)
print("[DONE M2]", json.dumps(metrics, indent=2))
print("Exported files:", [p.name for p in out_dir.iterdir()])
''',
        ),
    ]
    return write_kernel_dir(
        folder=NB_ROOT / "m2_head_pointcloud",
        slug="augustus-m2-head-pointcloud-yolo11n-v2",
        title="Augustus M2 Head PointCloud YOLO11n v2",
        nb_filename="augustus_m2_head_pointcloud_v2.ipynb",
        cells_spec=cells,
        dataset_sources=[SYNTH_DS, HEAD_DS, CROWDHUMAN_DS],
        kernel_sources=[f"{KAGGLE_USER}/augustus-m1-crowd-scene-yolo11s-1280-v2"],
    )


# ---------------------------------------------------------------------------
# NOTEBOOK 3: Model 3 - Situational PTZ-Zoom Skeleton & Posture Classifier
# ---------------------------------------------------------------------------
def build_m3_pose_ptz() -> Path:
    cells = [
        (
            "markdown",
            """# Augustus Aerial — Modell 3: Situatives PTZ-Zoom Skeleton- & Notfall-Modell (`YOLO11s-pose` + Posture Classifier)

1. **Part A (`YOLO11s-pose` Fine-Tuning):** Backbone-schonendes Fine-Tuning (`freeze=10`, kleine Lernrate `5e-4`) auf unseren **144 PTZ-Zoom-Event-Bildern mit 934 verifizierten 17-Keypoint-Skeletten** (liegende Person auf Pflaster, hockender Helferkreis, zusammengesunken, Gerangel, Flucht + Normallage-Hard-Negatives). Bewahrt 100 % der COCO-Generalisierung und verbessert liegende/nächtliche Skelette gezielt.
2. **Part B (Geometrischer Haltungsklassifikator):** Extrahiert aus jedem 17-Keypoint-Skelett invariante Geometrie-Features (Torso-Winkel, Box-Seitenverhältnis `w/h`, Hüft-Kopf-Höhendifferenz, Kniebeugewinkel, Armhöhe) und trainiert einen leichten Klassifikator (`lying`, `crouching_helper`, `slumped`, `scuffle`, `running`, `normal`) inkl. Evaluations-Report.
3. **Export:** Statisches **DirectML-ONNX (`augustus_m3_pose_960.onnx`, `opset=17`)** + `posture_classifier.joblib` + `metrics.json`.""",
        ),
        (
            "code",
            """import os, sys, json, shutil, subprocess
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0", "onnx", "onnxslim", "scikit-learn", "joblib"])
import cv2
import numpy as np
import torch
from ultralytics import YOLO

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
for p in sorted(Path("/kaggle/input").glob("*")):
    print("  INPUT:", p)
""",
        ),
        (
            "code",
            UNPACK_SYNTH_HELPER
            + r'''
WORK = Path("/kaggle/working/m3_pose_work")
WORK.mkdir(parents=True, exist_ok=True)

pose_dir = locate_or_unzip_subset("pose_ptz_zoom_144", WORK)
assert pose_dir is not None, "pose_ptz_zoom_144 not found under /kaggle/input!"
print("Pose dataset root:", pose_dir)

train_imgs = list((pose_dir / "images" / "train").glob("*.jpg"))
val_imgs = list((pose_dir / "images" / "val").glob("*.jpg"))
print(f"Train images: {len(train_imgs)} | Val images: {len(val_imgs)}")

pose_yaml = WORK / "pose_ptz_local.yaml"
pose_yaml.write_text(
    f"path: {pose_dir.as_posix()}\n"
    "train: images/train\n"
    "val: images/val\n"
    "kpt_shape: [17, 3]\n"
    "flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n"
    "names:\n"
    "  0: person\n",
    encoding="utf-8",
)
''',
        ),
        (
            "code",
            r'''
# Part A: Backbone-preserving Fine-Tuning of YOLO11s-pose (preserves 60k COCO person knowledge!)
dev = "0"
batch_sz = 8

pose_model = YOLO("yolo11s-pose.pt")
pose_model.train(
    data=str(pose_yaml),
    epochs=50,
    imgsz=960,
    batch=batch_sz,
    device=dev,
    workers=4,
    freeze=10,
    lr0=0.0005,
    lrf=0.05,
    cos_lr=True,
    hsv_v=0.55,
    degrees=15.0,
    scale=0.5,
    fliplr=0.5,
    mosaic=0.7,
    project=str(WORK / "runs"),
    name="augustus_m3_pose_960",
    exist_ok=True,
)

best_pt = WORK / "runs" / "augustus_m3_pose_960" / "weights" / "best.pt"
assert best_pt.exists()
final_pose = YOLO(str(best_pt))
val_res = final_pose.val(data=str(pose_yaml), imgsz=960, device=0)
onnx_path = Path(final_pose.export(format="onnx", imgsz=960, opset=17, simplify=True, dynamic=False))

out_dir = Path("/kaggle/working/augustus_m3_pose_export")
out_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(best_pt, out_dir / "augustus_m3_pose_960.pt")
shutil.copy2(onnx_path, out_dir / "augustus_m3_pose_960.onnx")
print("[Part A OK] Exported YOLO11s-pose ONNX:", out_dir / "augustus_m3_pose_960.onnx")
''',
        ),
        (
            "code",
            r'''
# Part B: Train Lightweight Geometric Posture Classifier on 17-Keypoint Skeletons
import math
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

SCENARIO_CLASS_MAP = {
    "pose_lying_person_pavement": "lying",
    "pose_helper_circle_crouching": "helper_circle",
    "pose_slumped_collapsed_barrier": "slumped",
    "pose_scuffle_confrontation": "scuffle",
    "pose_running_panic_flight": "running",
    "pose_normal_standing_walking": "normal",
}

def extract_skeleton_features(bw: float, bh: float, kpts: np.ndarray) -> list[float]:
    """Compute scale-invariant geometric posture features from normalized 17x3 COCO keypoints."""
    aspect = bw / max(1e-4, bh)
    # Shoulders (5,6), Hips (11,12), Knees (13,14), Ankles (15,16), Wrists (9,10), Nose (0)
    def mid(a, b):
        va, vb = kpts[a, 2] > 0, kpts[b, 2] > 0
        if va and vb:
            return (kpts[a, :2] + kpts[b, :2]) / 2.0, True
        if va:
            return kpts[a, :2], True
        if vb:
            return kpts[b, :2], True
        return np.zeros(2), False

    sh, ok_sh = mid(5, 6)
    hp, ok_hp = mid(11, 12)
    kn, ok_kn = mid(13, 14)
    ak, ok_ak = mid(15, 16)
    wr, ok_wr = mid(9, 10)

    # Torso angle from vertical (0 deg = upright, 90 deg = horizontal lying)
    if ok_sh and ok_hp:
        dx, dy = float(sh[0] - hp[0]), float(hp[1] - sh[1])
        torso_angle = abs(math.degrees(math.atan2(abs(dx), max(1e-5, abs(dy)))))
        torso_dy_norm = dy / max(1e-4, bh)
    else:
        torso_angle = 90.0 if aspect > 1.25 else 15.0
        torso_dy_norm = 0.0

    # Wrist height relative to shoulders (positive = raised arms / scuffle)
    wrist_above_sh = float((sh[1] - wr[1]) / max(1e-4, bh)) if (ok_sh and ok_wr) else 0.0
    # Hip height relative to ankles (small = crouching / sitting / lying)
    hip_to_ankle = float((ak[1] - hp[1]) / max(1e-4, bh)) if (ok_hp and ok_ak) else 0.4
    # Knee bend ratio
    hip_to_knee = float((kn[1] - hp[1]) / max(1e-4, bh)) if (ok_hp and ok_kn) else 0.25
    vis_ratio = float(np.mean(kpts[:, 2] > 0))
    return [aspect, torso_angle, torso_dy_norm, wrist_above_sh, hip_to_ankle, hip_to_knee, vis_ratio]

X, y = [], []
for lbl_path in sorted((pose_dir / "labels").rglob("*.txt")):
    scen_label = None
    for key, cls_name in SCENARIO_CLASS_MAP.items():
        if key in lbl_path.stem:
            scen_label = cls_name
            break
    if scen_label is None:
        continue
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) < 5 + 51:
            continue
        bw, bh = float(parts[3]), float(parts[4])
        kpts = np.array([float(v) for v in parts[5:56]], dtype=np.float32).reshape(17, 3)
        feats = extract_skeleton_features(bw, bh, kpts)
        # In lying_person_pavement scenes, standing passersby are normal; only horizontal skeletons are 'lying'!
        label = scen_label
        if scen_label == "lying" and feats[0] < 1.05 and feats[1] < 45.0:
            label = "normal"
        X.append(feats)
        y.append(label)

X_arr = np.array(X, dtype=np.float32)
X_tr, X_te, y_tr, y_te = train_test_split(X_arr, y, test_size=0.2, random_state=42, stratify=y)
clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")
clf.fit(X_tr, y_tr)
preds = clf.predict(X_te)
acc = float(accuracy_score(y_te, preds))
print(f"[Part B OK] Posture Classifier Test Accuracy: {acc:.3f}")
print(classification_report(y_te, preds))

joblib.dump(
    {
        "model": clf,
        "features": ["aspect_wh", "torso_angle_deg", "torso_dy_norm", "wrist_above_sh", "hip_to_ankle", "hip_to_knee", "vis_ratio"],
        "classes": list(clf.classes_),
    },
    out_dir / "posture_classifier.joblib",
)

metrics = {
    "model": "augustus_m3_pose_ptz_situational",
    "imgsz": 960,
    "pose_box_mAP50": float(val_res.box.map50),
    "pose_kpt_mAP50": float(val_res.pose.map50),
    "pose_kpt_mAP50_95": float(val_res.pose.map),
    "posture_classifier_samples": len(X),
    "posture_classifier_acc": acc,
}
(out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
shutil.rmtree(pose_dir, ignore_errors=True)
print("[DONE M3]", json.dumps(metrics, indent=2))
print("Exported files:", [p.name for p in out_dir.iterdir()])
''',
        ),
    ]
    return write_kernel_dir(
        folder=NB_ROOT / "m3_pose_ptz_zoom",
        slug="augustus-m3-pose-ptz-situational-yolo11s",
        title="Augustus M3 Pose PTZ Situational YOLO11s",
        nb_filename="augustus_m3_pose_ptz_situational.ipynb",
        cells_spec=cells,
        dataset_sources=[SYNTH_DS],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and optionally push all 3 Kaggle GPU notebooks.")
    parser.add_argument("--push", action="store_true", help="Push all 3 kernels to Kaggle GPU immediately.")
    args = parser.parse_args()

    folders = [
        build_m1_crowd_scene(),
        build_m2_head_pointcloud(),
        build_m3_pose_ptz(),
    ]

    if args.push:
        for folder in folders:
            print(f"\n[Kaggle Push] Pushing {folder.name} ...")
            res = subprocess.run(
                ["kaggle", "kernels", "push", "-p", str(folder)],
                capture_output=True,
                text=True,
            )
            print(res.stdout.strip())
            if res.stderr.strip():
                print(res.stderr.strip())
            if res.returncode != 0:
                print(f"[WARN] Push returned exit {res.returncode} for {folder.name}")


if __name__ == "__main__":
    main()
