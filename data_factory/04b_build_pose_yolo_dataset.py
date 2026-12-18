"""Augustus Aerial - Auto-Prelabel PTZ-Zoom Pose Images into YOLO-Pose Format (17 COCO Keypoints).

Runs Ultralytics YOLO11-Pose (runs inside the main Cockpit venv where ultralytics is installed)
on data_factory/output_pose/images/ and writes:
  data_factory/dataset_pose_v1/
    dataset.yaml       (kpt_shape: [17, 3], 6 action/posture scenario classes or single person pose)
    images/{train,val}/*.jpg
    labels/{train,val}/*.txt   (YOLO-Pose format: cls xc yc w h x1 y1 v1 ... x17 y17 v17)
    qa_previews/*.jpg          (drawn skeletons + boxes)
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
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def draw_pose_qa(bgr: np.ndarray, res, title: str) -> np.ndarray:
    vis = bgr.copy()
    n_det = 0
    if res.boxes is not None and len(res.boxes) > 0:
        n_det = len(res.boxes)
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        kpts_xy = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
        kpts_cf = (
            res.keypoints.conf.cpu().numpy()
            if (res.keypoints is not None and res.keypoints.conf is not None)
            else None
        )
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (63, 213, 232), 2)
            cv2.putText(
                vis,
                f"person {confs[i]:.2f}",
                (int(x1), max(12, int(y1) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (63, 213, 232),
                1,
                cv2.LINE_AA,
            )
            if kpts_xy is not None:
                pts = kpts_xy[i]
                cfs = kpts_cf[i] if kpts_cf is not None else np.ones(len(pts))
                for a, b in SKELETON_EDGES:
                    if cfs[a] > 0.35 and cfs[b] > 0.35:
                        pa = (int(pts[a][0]), int(pts[a][1]))
                        pb = (int(pts[b][0]), int(pts[b][1]))
                        if pa[0] > 0 and pa[1] > 0 and pb[0] > 0 and pb[1] > 0:
                            cv2.line(vis, pa, pb, (80, 235, 120), 2, cv2.LINE_AA)
                for j, (px, py) in enumerate(pts):
                    if cfs[j] > 0.35 and px > 0 and py > 0:
                        cv2.circle(vis, (int(px), int(py)), 3, (0, 180, 255), -1)

    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (15, 18, 24), -1)
    cv2.putText(
        vis,
        f"{title}  [pose_persons:{n_det}]",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (232, 237, 242),
        1,
        cv2.LINE_AA,
    )
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-prelabel PTZ-zoom pose images using YOLO11-Pose.")
    parser.add_argument("--images-dir", type=Path, default=BASE_DIR / "output_pose" / "images")
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR / "dataset_pose_v1")
    parser.add_argument("--model", default="yolo11s-pose.pt", help="Ultralytics YOLO-Pose weights.")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--qa-count", type=int, default=12)
    args = parser.parse_args()

    imgs = sorted(
        p for p in args.images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not imgs:
        raise RuntimeError(f"No images found in {args.images_dir}")

    print(f"[Pose] Loading {args.model} ...")
    model = YOLO(args.model)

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

    total_persons = 0
    per_image: list[dict[str, Any]] = []
    qa_step = max(1, len(imgs) // max(1, args.qa_count))

    for i, img_path in enumerate(imgs):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        res = model.predict(bgr, conf=args.conf, imgsz=960, verbose=False)[0]

        split = "val" if i in val_set else "train"
        dst_img = args.out_dir / "images" / split / f"{img_path.stem}.jpg"
        dst_lbl = args.out_dir / "labels" / split / f"{img_path.stem}.txt"
        cv2.imwrite(str(dst_img), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

        lines: list[str] = []
        n_persons = 0
        if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
            xywhn = res.boxes.xywhn.cpu().numpy()
            kpt_xyn = res.keypoints.xyn.cpu().numpy()
            kpt_cf = (
                res.keypoints.conf.cpu().numpy()
                if res.keypoints.conf is not None
                else np.ones((len(xywhn), 17), dtype=np.float32)
            )
            for idx_p in range(len(xywhn)):
                xc, yc, bw, bh = xywhn[idx_p]
                parts = [f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"]
                for j in range(17):
                    kx, ky = float(kpt_xyn[idx_p][j][0]), float(kpt_xyn[idx_p][j][1])
                    kc = float(kpt_cf[idx_p][j])
                    if kc >= 0.35 and 0.0 < kx < 1.0 and 0.0 < ky < 1.0:
                        vis_flag = 2
                    else:
                        kx, ky, vis_flag = 0.0, 0.0, 0
                    parts.append(f"{kx:.6f} {ky:.6f} {vis_flag}")
                lines.append(" ".join(parts))
                n_persons += 1

        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        total_persons += n_persons
        per_image.append({"file": dst_img.name, "split": split, "pose_persons": n_persons})

        if i % qa_step == 0:
            vis = draw_pose_qa(bgr, res, img_path.stem[:42])
            cv2.imwrite(str(qa_dir / f"qa_{i:03d}_{img_path.stem[:36]}.jpg"), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    yaml_text = (
        f"path: {args.out_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "kpt_shape: [17, 3]\n"
        "flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n"
        "names:\n"
        "  0: person\n"
    )
    (args.out_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    summary = {
        "total_images": len(per_image),
        "train_images": sum(1 for x in per_image if x["split"] == "train"),
        "val_images": sum(1 for x in per_image if x["split"] == "val"),
        "total_pose_persons": total_persons,
        "images": per_image,
    }
    (args.out_dir / "stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[OK] Built YOLO-Pose dataset -> {args.out_dir} "
        f"| Train: {summary['train_images']} | Val: {summary['val_images']} | Pose skeletons: {total_persons}"
    )


if __name__ == "__main__":
    main()
