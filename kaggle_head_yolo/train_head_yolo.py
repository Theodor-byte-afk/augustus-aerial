import os, sys, glob, shutil, zipfile, random, urllib.request
from pathlib import Path

os.system("pip install -q ultralytics onnx onnxslim")

import cv2
from ultralytics import YOLO

WORK = Path("/kaggle/working/head_mix")
for s in ("images/train", "images/val", "labels/train", "labels/val"):
    (WORK / s).mkdir(parents=True, exist_ok=True)

# 1) Find our uploaded aerial head dataset (handles nested Kaggle input paths cleanly)
in_root = Path("/kaggle/input")
src_yaml = list(in_root.rglob("dataset.yaml"))
assert src_yaml, f"dataset.yaml not found under {in_root}!"
DS_DIR = src_yaml[0].parent
PRETRAINED = DS_DIR / "11n-head.pt"
print("Using dataset:", DS_DIR, "pretrained:", PRETRAINED.exists())

# Copy all synthetic aerial head frames (handles Kaggle zip nesting automatically!)
all_sim_imgs = sorted(DS_DIR.rglob("*.jpg"))
all_sim_lbls = {p.stem: p for p in DS_DIR.rglob("*.txt") if p.name != "dataset-metadata.json"}
sim_train_imgs = [im for im in all_sim_imgs if "val" not in im.parts]
sim_val_imgs = [im for im in all_sim_imgs if "val" in im.parts]
if not sim_val_imgs and len(sim_train_imgs) > 10:
    sim_val_imgs = sim_train_imgs[::8]
    sim_train_imgs = [im for i, im in enumerate(sim_train_imgs) if i % 8 != 0]

for rep in range(3):
    for im in sim_train_imgs:
        stem = f"sim_r{rep}_{im.stem}"
        shutil.copy2(im, WORK / "images/train" / f"{stem}.jpg")
        lbl = all_sim_lbls.get(im.stem)
        if lbl and lbl.exists():
            shutil.copy2(lbl, WORK / "labels/train" / f"{stem}.txt")
        else:
            (WORK / "labels/train" / f"{stem}.txt").write_text("", encoding="utf-8")
for im in sim_val_imgs:
    shutil.copy2(im, WORK / "images/val" / f"sim_{im.stem}.jpg")
    lbl = all_sim_lbls.get(im.stem)
    if lbl and lbl.exists():
        shutil.copy2(lbl, WORK / "labels/val" / f"sim_{im.stem}.txt")
    else:
        (WORK / "labels/val" / f"sim_{im.stem}.txt").write_text("", encoding="utf-8")

print(f"Copied aerial sim: train={len(sim_train_imgs)*3}, val={len(sim_val_imgs)}")

# 2) Mix in real-world aerial drone heads from VisDrone2019-DET (top 24% of real pedestrian/people boxes -> real Mavic Pro generalization!)
try:
    vd_zip = Path("/kaggle/working/VisDrone2019-DET-val.zip")
    vd_url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip"
    if not vd_zip.exists():
        print("Downloading VisDrone2019-DET-val for real aerial heads...")
        urllib.request.urlretrieve(vd_url, vd_zip)
    vd_dir = Path("/kaggle/working/vd_val")
    with zipfile.ZipFile(vd_zip, "r") as zf:
        zf.extractall(vd_dir)
    vd_imgs = sorted(vd_dir.rglob("*.jpg"))
    random.Random(42).shuffle(vd_imgs)
    added_vd = 0
    for im_p in vd_imgs[:360]:
        ann_p = im_p.parent.parent / "annotations" / f"{im_p.stem}.txt"
        if not ann_p.exists():
            continue
        im = cv2.imread(str(im_p))
        if im is None:
            continue
        H, W = im.shape[:2]
        head_lines = []
        for line in ann_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            bx, by, bw, bh, score, cat = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
            if score == 0 or cat not in (1, 2):  # 1=pedestrian, 2=people
                continue
            if bw < 6 or bh < 10:
                continue
            # Top 26% of pedestrian box = real aerial head!
            hb = max(5.0, bh * 0.26)
            hw = max(5.0, min(bw * 0.72, hb * 1.15))
            cx = (bx + bw * 0.5) / W
            cy = (by + hb * 0.52) / H
            head_lines.append(f"0 {max(0.0,min(1.0,cx)):.6f} {max(0.0,min(1.0,cy)):.6f} {max(0.004,min(0.25,hw/W)):.6f} {max(0.005,min(0.25,hb/H)):.6f}")
        if len(head_lines) < 2:
            continue
        split = "val" if (added_vd % 9 == 0) else "train"
        shutil.copy2(im_p, WORK / "images" / split / f"vd_{im_p.stem}.jpg")
        (WORK / "labels" / split / f"vd_{im_p.stem}.txt").write_text("\n".join(head_lines), encoding="utf-8")
        added_vd += 1
    print(f"Added real VisDrone aerial head frames: {added_vd}")
except Exception as e:
    print("VisDrone optional mix skipped:", e)

yaml_p = WORK / "head_mix.yaml"
yaml_p.write_text(f"path: {WORK}\ntrain: images/train\nval: images/val\nnames:\n  0: head\n", encoding="utf-8")

# 3) Fine-tune 1-class YOLO11n-head @ 960px (fast & sharp on tiny aerial heads!)
base_model = str(PRETRAINED) if PRETRAINED.exists() else "yolo11n.pt"
model = YOLO(base_model)
model.train(
    data=str(yaml_p),
    epochs=55,
    imgsz=960,
    batch=16,
    device=0,
    workers=2,
    patience=18,
    mosaic=1.0,
    scale=0.55,
    degrees=15.0,
    hsv_v=0.45,
    fliplr=0.5,
    cls=1.2,
    project="/kaggle/working/runs",
    name="augustus_head_960",
    exist_ok=True,
)

best_pt = Path("/kaggle/working/runs/augustus_head_960/weights/best.pt")
shutil.copy2(best_pt, "/kaggle/working/yolo11n_head_best.pt")

# 4) Export BOTH 960px (full-frame sharp) and 640px (ultra-fast ROI-Zoom) ONNX (opset=12 for DirectML!)
best_m = YOLO(str(best_pt))
o960 = best_m.export(format="onnx", imgsz=960, opset=12, simplify=True, dynamic=False)
shutil.copy2(o960, "/kaggle/working/yolo11n_head_960.onnx")
o640 = best_m.export(format="onnx", imgsz=640, opset=12, simplify=True, dynamic=False)
shutil.copy2(o640, "/kaggle/working/yolo11n_head_640.onnx")
print("EXPORT COMPLETE:", os.listdir("/kaggle/working"))
