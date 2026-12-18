"""Augustus Aerial - Auto-Prelabel & Package Generated Images into YOLO Dataset.

Runs our local DirectML ONNX models:
  1. augustus_crowd_1280.onnx (8 classes: person, head, car, van, truck, bus, bicycle, motorcycle)
  2. yolo11n_head_960.onnx    (dedicated dense aerial head detector, fused via NMS into class 1 'head')

Outputs a clean Ultralytics YOLO dataset ready for CVAT/Roboflow review or direct fine-tuning:
  data_factory/dataset_v1/
    dataset.yaml
    images/{train,val}/*.jpg
    labels/{train,val}/*.txt
    qa_previews/*.jpg
    stats.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

CROWD_ONNX = PROJECT_ROOT / "local_llm" / "models" / "augustus_crowd" / "augustus_crowd_1280.onnx"
HEAD_ONNX = PROJECT_ROOT / "local_llm" / "models" / "head_yolo" / "yolo11n_head_960.onnx"

CLASS_NAMES = [
    "person",
    "head",
    "car",
    "van",
    "truck",
    "bus",
    "bicycle",
    "motorcycle",
]

CLASS_COLORS = [
    (60, 220, 80),    # person (green)
    (232, 213, 63),   # head (cyan-ish)
    (255, 160, 40),   # car (blue-orange)
    (255, 120, 40),   # van
    (80, 120, 255),   # truck
    (180, 80, 255),   # bus
    (80, 220, 255),   # bicycle
    (255, 80, 180),   # motorcycle
]


def load_ort(path: Path) -> ort.InferenceSession:
    provs = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(path), providers=provs or ["CPUExecutionProvider"])
    print(f"[ORT] {path.name} -> {sess.get_providers()[0]}")
    return sess


def letterbox(bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    h, w = bgr.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy : dy + nh, dx : dx + nw] = resized
    return canvas, scale, dx, dy


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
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


def run_yolo_onnx(
    sess: ort.InferenceSession,
    bgr: np.ndarray,
    conf_thr: float = 0.28,
    iou_thr: float = 0.45,
    force_cls: int | None = None,
) -> list[tuple[int, float, float, float, float, float]]:
    """Return list of (cls_id, conf, x1, y1, x2, y2) in original image pixel coordinates."""
    inp = sess.get_inputs()[0]
    in_size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
    h0, w0 = bgr.shape[:2]

    lb, scale, dx, dy = letterbox(bgr, in_size)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[None, ...]

    raw = sess.run(None, {inp.name: tensor})[0]
    pred = np.squeeze(raw)
    if pred.ndim != 2:
        return []
    # YOLOv8/11 ONNX output shape is (4 + num_classes, num_anchors) -> transpose to (N, 4+C)
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T

    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    cls_scores = pred[:, 4:]
    if cls_scores.shape[1] == 1:
        cls_ids = np.zeros(len(pred), dtype=np.int32)
        confs = cls_scores[:, 0]
    else:
        cls_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
        confs = cls_scores[np.arange(len(pred)), cls_ids]

    mask = confs >= conf_thr
    if not np.any(mask):
        return []

    cx, cy, bw, bh = cx[mask], cy[mask], bw[mask], bh[mask]
    cls_ids, confs = cls_ids[mask], confs[mask]

    x1 = np.clip((cx - bw / 2.0 - dx) / scale, 0.0, w0 - 1.0)
    y1 = np.clip((cy - bh / 2.0 - dy) / scale, 0.0, h0 - 1.0)
    x2 = np.clip((cx + bw / 2.0 - dx) / scale, 0.0, w0 - 1.0)
    y2 = np.clip((cy + bh / 2.0 - dy) / scale, 0.0, h0 - 1.0)

    dets: list[tuple[int, float, float, float, float, float]] = []
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    for c in np.unique(cls_ids):
        cm = cls_ids == c
        c_boxes = boxes[cm]
        c_confs = confs[cm]
        keep = nms_boxes(c_boxes, c_confs, iou_thr=iou_thr)
        out_c = force_cls if force_cls is not None else int(c)
        if out_c >= len(CLASS_NAMES):
            continue
        for k in keep:
            bx1, by1, bx2, by2 = c_boxes[k]
            if (bx2 - bx1) < 3.0 or (by2 - by1) < 3.0:
                continue
            dets.append((out_c, float(c_confs[k]), float(bx1), float(by1), float(bx2), float(by2)))
    return dets


def fuse_heads(
    crowd_dets: list[tuple[int, float, float, float, float, float]],
    head_dets: list[tuple[int, float, float, float, float, float]],
) -> list[tuple[int, float, float, float, float, float]]:
    non_heads = [d for d in crowd_dets if d[0] != 1]
    all_heads = [d for d in crowd_dets if d[0] == 1] + head_dets
    if not all_heads:
        return non_heads
    h_boxes = np.array([[d[2], d[3], d[4], d[5]] for d in all_heads], dtype=np.float32)
    h_confs = np.array([d[1] for d in all_heads], dtype=np.float32)
    keep = nms_boxes(h_boxes, h_confs, iou_thr=0.45)
    fused_heads = [all_heads[k] for k in keep]
    return non_heads + fused_heads


def draw_qa_preview(
    bgr: np.ndarray, dets: list[tuple[int, float, float, float, float, float]], title: str
) -> np.ndarray:
    vis = bgr.copy()
    for cls_id, conf, x1, y1, x2, y2 in dets:
        col = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 1 if cls_id == 1 else 2)
        if cls_id != 1:
            cv2.putText(
                vis,
                f"{CLASS_NAMES[cls_id]} {conf:.2f}",
                (int(x1), max(12, int(y1) - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                col,
                1,
                cv2.LINE_AA,
            )
    counts: dict[str, int] = {}
    for d in dets:
        nm = CLASS_NAMES[d[0]]
        counts[nm] = counts.get(nm, 0) + 1
    summary = " | ".join(f"{k}:{v}" for k, v in sorted(counts.items())) or "no detections"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (15, 18, 24), -1)
    cv2.putText(
        vis,
        f"{title}  [{summary}]",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (232, 237, 242),
        1,
        cv2.LINE_AA,
    )
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-prelabel generated images into a YOLO dataset.")
    parser.add_argument("--images-dir", type=Path, default=BASE_DIR / "output" / "images")
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR / "dataset_v1")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--conf-crowd", type=float, default=0.28)
    parser.add_argument("--conf-head", type=float, default=0.22)
    parser.add_argument("--qa-count", type=int, default=12)
    args = parser.parse_args()

    imgs = sorted(
        p for p in args.images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not imgs:
        raise RuntimeError(f"No images found in {args.images_dir}")

    crowd_sess = load_ort(CROWD_ONNX) if CROWD_ONNX.exists() else None
    head_sess = load_ort(HEAD_ONNX) if HEAD_ONNX.exists() else None
    if crowd_sess is None and head_sess is None:
        raise RuntimeError("No local YOLO ONNX models found for pre-labeling!")

    for split in ("train", "val"):
        (args.out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    qa_dir = args.out_dir / "qa_previews"
    qa_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    indices = list(range(len(imgs)))
    rng.shuffle(indices)
    n_val = max(1, int(round(len(imgs) * args.val_ratio)))
    val_set = set(indices[:n_val])

    class_totals: dict[str, int] = {name: 0 for name in CLASS_NAMES}
    per_image_stats: list[dict[str, Any]] = []
    qa_step = max(1, len(imgs) // max(1, args.qa_count))

    for i, img_path in enumerate(imgs):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]

        crowd_dets = run_yolo_onnx(crowd_sess, bgr, conf_thr=args.conf_crowd) if crowd_sess else []
        head_dets = run_yolo_onnx(head_sess, bgr, conf_thr=args.conf_head, force_cls=1) if head_sess else []
        dets = fuse_heads(crowd_dets, head_dets)

        split = "val" if i in val_set else "train"
        dst_img = args.out_dir / "images" / split / f"{img_path.stem}.jpg"
        dst_lbl = args.out_dir / "labels" / split / f"{img_path.stem}.txt"
        cv2.imwrite(str(dst_img), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

        lines: list[str] = []
        img_counts: dict[str, int] = {}
        for cls_id, _conf, x1, y1, x2, y2 in dets:
            xc = ((x1 + x2) / 2.0) / w
            yc = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            cname = CLASS_NAMES[cls_id]
            class_totals[cname] += 1
            img_counts[cname] = img_counts.get(cname, 0) + 1
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        per_image_stats.append(
            {"file": dst_img.name, "split": split, "total_boxes": len(dets), "counts": img_counts}
        )
        if i % qa_step == 0:
            vis = draw_qa_preview(bgr, dets, img_path.stem[:42])
            cv2.imwrite(str(qa_dir / f"qa_{i:03d}_{img_path.stem[:36]}.jpg"), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    yaml_text = (
        f"path: {args.out_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "".join(f"  {idx}: {name}\n" for idx, name in enumerate(CLASS_NAMES))
    )
    (args.out_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    summary = {
        "total_images": len(per_image_stats),
        "train_images": sum(1 for x in per_image_stats if x["split"] == "train"),
        "val_images": sum(1 for x in per_image_stats if x["split"] == "val"),
        "total_annotations": sum(class_totals.values()),
        "class_totals": class_totals,
        "images": per_image_stats,
    }
    (args.out_dir / "stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Built YOLO dataset -> {args.out_dir}")
    print(f"     Train: {summary['train_images']} | Val: {summary['val_images']} | Total boxes: {summary['total_annotations']}")
    for k, v in class_totals.items():
        if v > 0:
            print(f"     - {k}: {v}")


if __name__ == "__main__":
    main()
