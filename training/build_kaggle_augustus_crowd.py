#!/usr/bin/env python3
"""
Erstellt das Kaggle-GPU-Trainingspaket für das Augustus Crowd + PointCloud YOLO-Modell
(Weihnachtsmärkte, Fußballstadien & Großveranstaltungen, 8 Klassen, imgsz=1280).

Kombiniert:
  1. Unseren frisch generierten synthetischen AirSim-Event-Datensatz
     (Weihnachtsmarkt bei Nacht/Schnee, Stadion-Zugang, Demo-Korridor — YOLO det/ + seg/ + .ply)
  2. VisDrone2019-DET (automatisch via Ultralytics — Drohnenperspektive Personen & Fahrzeuge)
  3. CrowdHuman (Kaggle-Dataset `menhari/crowd-human-crowd-detection` — dichte Menschenmengen + Köpfe `head`)
  4. Spezielle Nacht-/Wetter-/Strobo-/Höhen-Augmentierungen aus Claudes `augustus_crowd_train.py`
  5. DirectML-ONNX-Export (opset 17, statisch 1280×1280 für AMD RX 5700 XT)

Aufruf:
  python training/build_kaggle_augustus_crowd.py --push-dataset --push-kernel
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYNTH_DIR = ROOT / "dataset" / "augustus_events_sim"
DS_STAGING = ROOT / "dataset" / "kaggle_ready" / "augustus_events_sim_ds"
KERNEL_DIR = ROOT / "dataset" / "kaggle_ready" / "push_kernel_augustus_crowd"

DATASET_SLUG = "theodordietzel/augustus-events-sim-crowd-pc"
KERNEL_SLUG = "theodordietzel/augustus-crowd-yolo11s-p2-1280"
KERNEL_TITLE = "Augustus Crowd YOLO11s P2 1280"


def stage_kaggle_dataset() -> Path:
    """Packt den generierten AirSim-Event-Datensatz (det/ + seg/ + sample pointclouds + meta) für Kaggle."""
    if not (SYNTH_DIR / "det" / "images").exists():
        raise FileNotFoundError(f"Synthetischer Datensatz fehlt unter {SYNTH_DIR}")
    if DS_STAGING.exists():
        shutil.rmtree(DS_STAGING)
    DS_STAGING.mkdir(parents=True, exist_ok=True)

    # det/ und seg/labels + meta.jsonl + sample pointclouds (max 15 PLYs damit Upload blitzschnell bleibt!)
    shutil.copytree(SYNTH_DIR / "det", DS_STAGING / "det")
    shutil.copytree(SYNTH_DIR / "seg" / "labels", DS_STAGING / "seg" / "labels")
    if (SYNTH_DIR / "meta.jsonl").exists():
        shutil.copy2(SYNTH_DIR / "meta.jsonl", DS_STAGING / "meta.jsonl")
    # Kopiere Claudes Trainings-Skript direkt mit ins Dataset!
    shutil.copy2(ROOT / "training" / "augustus_crowd_train.py", DS_STAGING / "augustus_crowd_train.py")
    shutil.copy2(ROOT / "training" / "yolo11s-p2-seg.yaml", DS_STAGING / "yolo11s-p2-seg.yaml")

    pc_out = DS_STAGING / "pointclouds_sample"
    pc_out.mkdir(exist_ok=True)
    for ply in sorted((SYNTH_DIR / "pointclouds").glob("*.ply"))[:12]:
        shutil.copy2(ply, pc_out / ply.name)

    meta = {
        "title": "Augustus Events Sim Crowd and PointCloud",
        "id": DATASET_SLUG,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (DS_STAGING / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[stage] Kaggle-Dataset bereit in {DS_STAGING}")
    return DS_STAGING


def build_notebook() -> Path:
    """Erstellt das Kaggle-GPU-Notebook für Augustus Crowd YOLO (1280 px, VisDrone + CrowdHuman + AirSim Events)."""
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Augustus Aerial — Crowd & Event Monitoring YOLO11s (`1280 px`, 8 Klassen)\n",
                "Trainiert auf **VisDrone2019-DET** + **CrowdHuman (inkl. `head`)** + **AirSimNH Event-Simulation (Weihnachtsmarkt bei Nacht/Schnee, Stadion-Zugang, Demo-Korridor)**.\n",
                "Exportiert direkt ein statisches **DirectML-ONNX (`opset=17`)** für die lokale RX 5700 XT + 3D-PointCloud-Überwachung.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os, subprocess, sys, json, shutil\n",
                "from pathlib import Path\n",
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics>=8.3.0', 'onnx', 'onnxslim'])\n",
                "import torch\n",
                "print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())\n",
                "for p in sorted(Path('/kaggle/input').glob('*')):\n",
                "    print('  INPUT:', p)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from pathlib import Path\n",
                "import subprocess, sys\n",
                "\n",
                "# 1) Synthetischen Event-Datensatz + augustus_crowd_train.py finden\n",
                "synth_root = None\n",
                "script_path = None\n",
                "for cand in Path('/kaggle/input').rglob('augustus_crowd_train.py'):\n",
                "    script_path = cand\n",
                "    synth_root = cand.parent\n",
                "    break\n",
                "assert script_path is not None, 'augustus_crowd_train.py nicht in /kaggle/input gefunden!'\n",
                "print('Synthetischer Datensatz:', synth_root)\n",
                "\n",
                "# 2) CrowdHuman-Verzeichnis finden (optional, falls gemountet)\n",
                "ch_root = None\n",
                "for odgt in Path('/kaggle/input').rglob('annotation_train.odgt'):\n",
                "    ch_root = odgt.parent\n",
                "    break\n",
                "print('CrowdHuman gefunden:', ch_root)\n",
                "\n",
                "# 3) Kombinierten Datensatz bauen (VisDrone + AirSim Events + CrowdHuman Köpfe)\n",
                "prep_cmd = [sys.executable, str(script_path), 'prepare', '--synthetic', str(synth_root)]\n",
                "if ch_root is not None:\n",
                "    prep_cmd += ['--crowdhuman', str(ch_root), '--max-crowdhuman', '4500']\n",
                "print('Running:', ' '.join(prep_cmd))\n",
                "subprocess.check_call(prep_cmd)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import subprocess, sys, torch\n",
                "from pathlib import Path\n",
                "\n",
                "n_gpus = torch.cuda.device_count()\n",
                "dev = '0,1' if n_gpus >= 2 else '0'\n",
                "batch = 8 if n_gpus >= 2 else 4\n",
                "\n",
                "train_cmd = [\n",
                "    sys.executable, str(script_path), 'train',\n",
                "    '--model', 'yolo11s.pt',\n",
                "    '--imgsz', '1280',\n",
                "    '--epochs', '80',\n",
                "    '--batch', str(batch),\n",
                "    '--device', dev,\n",
                "    '--workers', '4',\n",
                "    '--name', 'augustus_crowd_1280',\n",
                "]\n",
                "print('Training:', ' '.join(train_cmd))\n",
                "subprocess.check_call(train_cmd)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import shutil, subprocess, sys\n",
                "from pathlib import Path\n",
                "\n",
                "# DirectML-ONNX-Export (statisch 1280x1280, opset 17)\n",
                "best_pt = Path('runs/augustus/augustus_crowd_1280/weights/best.pt')\n",
                "assert best_pt.exists(), f'best.pt fehlt: {best_pt}'\n",
                "subprocess.check_call([\n",
                "    sys.executable, str(script_path), 'export',\n",
                "    '--weights', str(best_pt),\n",
                "    '--imgsz', '1280',\n",
                "])\n",
                "out_dir = Path('/kaggle/working/augustus_crowd_export')\n",
                "out_dir.mkdir(exist_ok=True)\n",
                "for ext in ('.pt', '.onnx', '.json'):\n",
                "    src = best_pt.with_suffix(ext)\n",
                "    if src.exists():\n",
                "        shutil.copy2(src, out_dir / f'augustus_crowd_1280{ext}')\n",
                "print('Export fertig:', list(out_dir.glob('*')))\n",
            ],
        },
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
    nb_path = KERNEL_DIR / "augustus_crowd_1280.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    kmeta = {
        "id": KERNEL_SLUG,
        "title": KERNEL_TITLE,
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [
            DATASET_SLUG,
            "menhari/crowd-human-crowd-detection",
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2), encoding="utf-8")
    print(f"[notebook] Kaggle-Kernel erstellt in {KERNEL_DIR}")
    return nb_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-dataset", action="store_true")
    ap.add_argument("--push-kernel", action="store_true")
    args = ap.parse_args()

    stage_kaggle_dataset()
    build_notebook()

    if args.push_dataset:
        # Erst versionieren, falls Dataset schon existiert, sonst neu anlegen
        res = subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(DS_STAGING), "-m", "Update AirSimNH events crowd + pointcloud dataset", "--dir-mode", "zip"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print("[kaggle] Neues Dataset anlegen...")
            subprocess.run(["kaggle", "datasets", "create", "-p", str(DS_STAGING), "--dir-mode", "zip"], check=True)
        else:
            print(res.stdout)

    if args.push_kernel:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(KERNEL_DIR)], check=True)


if __name__ == "__main__":
    main()
