"""Augustus Aerial - Monitor Kaggle GPU Runs, Auto-Push M3 When Slot Frees & Pull Trained ONNX Models.

Usage:
  python data_factory/07_kaggle_finish_m3_and_pull_models.py --status
  python data_factory/07_kaggle_finish_m3_and_pull_models.py --push-m3
  python data_factory/07_kaggle_finish_m3_and_pull_models.py --pull-all
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
M3_DIR = BASE_DIR / "kaggle_notebooks" / "m3_pose_ptz_zoom"
OUT_ROOT = BASE_DIR / "trained_models"

KERNELS = {
    "M1_crowd_scene": "theodordietzel/augustus-m1-crowd-scene-yolo11s-1280-v2",
    "M2_head_pointcloud": "theodordietzel/augustus-m2-head-pointcloud-yolo11n-v2",
    "M3_pose_ptz": "theodordietzel/augustus-m3-pose-ptz-situational-yolo11s",
}


def get_status(slug: str) -> str:
    res = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True, text=True)
    return (res.stdout or res.stderr).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Kaggle runs, push M3, and pull trained ONNX weights.")
    parser.add_argument("--status", action="store_true", help="Print status of M1, M2, M3.")
    parser.add_argument("--push-m3", action="store_true", help="Push M3 notebook to Kaggle GPU.")
    parser.add_argument("--pull-all", action="store_true", help="Download outputs of all completed kernels.")
    args = parser.parse_args()

    if args.push_m3:
        res = subprocess.run(["kaggle", "kernels", "push", "-p", str(M3_DIR)], capture_output=True, text=True)
        print(res.stdout.strip())
        if res.stderr.strip():
            print(res.stderr.strip())

    statuses = {}
    for name, slug in KERNELS.items():
        st = get_status(slug)
        statuses[name] = st
        print(f"[{name}] {st}")

    if args.pull_all:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        for name, slug in KERNELS.items():
            if "COMPLETE" not in statuses[name].upper():
                print(f"[SKIP] {name} not COMPLETE yet.")
                continue
            dst = OUT_ROOT / name
            dst.mkdir(parents=True, exist_ok=True)
            print(f"[PULL] Downloading {name} -> {dst} ...")
            res = subprocess.run(["kaggle", "kernels", "output", slug, "-p", str(dst)], capture_output=True, text=True)
            print(res.stdout.strip())
            if res.stderr.strip():
                print(res.stderr.strip())


if __name__ == "__main__":
    main()
