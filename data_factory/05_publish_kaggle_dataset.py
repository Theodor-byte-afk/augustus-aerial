"""Augustus Aerial - Package & Publish All Synthetic YOLO Datasets to Kaggle.

Stages all completed synthetic datasets (crowd_scene, head_pointcloud, pose_ptz_zoom)
into data_factory/kaggle_bundle/, rewrites portable dataset.yaml files, adds
reference license attributions + dataset-metadata.json, and pushes directly to Kaggle
via the installed Kaggle CLI (`kaggle datasets create` or `kaggle datasets version`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = BASE_DIR / "kaggle_bundle"
KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"


def get_kaggle_username() -> str:
    if not KAGGLE_JSON.exists():
        raise FileNotFoundError(f"Missing Kaggle credentials: {KAGGLE_JSON}")
    cfg = json.loads(KAGGLE_JSON.read_text(encoding="utf-8"))
    user = str(cfg.get("username", "")).strip()
    if not user:
        raise RuntimeError("No 'username' found in ~/.kaggle/kaggle.json")
    return user


def copy_dataset_subset(src: Path, dst: Path, portable_path: str) -> dict:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "labels", "qa_previews"):
        if (src / sub).exists():
            shutil.copytree(src / sub, dst / sub)
    if (src / "stats.json").exists():
        shutil.copy2(src / "stats.json", dst / "stats.json")
    if (src / "dataset.yaml").exists():
        raw_yaml = (src / "dataset.yaml").read_text(encoding="utf-8")
        lines = []
        for line in raw_yaml.splitlines():
            if line.startswith("path:"):
                lines.append(f"path: {portable_path}")
            else:
                lines.append(line)
        (dst / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    stats = json.loads((src / "stats.json").read_text(encoding="utf-8")) if (src / "stats.json").exists() else {}
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Bundle and push Augustus Aerial synthetic datasets to Kaggle.")
    parser.add_argument("--slug", default="augustus-aerial-synthetic-crowd-datasets")
    parser.add_argument("--title", default="Augustus Aerial Synthetic Crowd & Pose Datasets")
    parser.add_argument("--public", action="store_true", help="Make Kaggle dataset public (default: private).")
    parser.add_argument("--no-upload", action="store_true", help="Only stage bundle locally without pushing.")
    args = parser.parse_args()

    username = get_kaggle_username()
    dataset_id = f"{username}/{args.slug}"

    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    subsets = [
        ("crowd_scene_192", BASE_DIR / "dataset_v1"),
        ("head_pointcloud_144", BASE_DIR / "dataset_head_v1"),
        ("pose_ptz_zoom_144", BASE_DIR / "dataset_pose_v1"),
    ]

    included_summary: dict[str, dict] = {}
    for name, src in subsets:
        if src.exists() and (src / "images").exists():
            print(f"[Bundle] Adding {name} from {src} ...")
            portable = f"/kaggle/input/{args.slug}/{name}"
            included_summary[name] = copy_dataset_subset(src, BUNDLE_DIR / name, portable)
        else:
            print(f"[Bundle] Skipping {name} (not built yet at {src})")

    if not included_summary:
        raise RuntimeError("No built datasets found to publish!")

    # Copy generation metadata & open-license reference attribution
    sources_file = BASE_DIR / "inputs" / "mavic_refs" / "sources.json"
    if sources_file.exists():
        shutil.copy2(sources_file, BUNDLE_DIR / "reference_sources_licenses.json")

    readme_lines = [
        f"# {args.title}",
        "",
        "100% locally generated synthetic photorealistic training datasets created with **RealVisXL V5.0 + DMD2 4-Step LoRA + sdxl-vae-fp16-fix + ControlNet Depth + IP-Adapter Plus** on an AMD Radeon RX 5700 XT (DirectML) for the **Augustus Aerial** crowd-safety research project.",
        "",
        "## Included Sub-Datasets",
    ]
    for name, st in included_summary.items():
        n_img = st.get("total_images", "?")
        n_box = st.get("total_annotations", st.get("total_pose_persons", "?"))
        readme_lines.append(f"- **`{name}/`**: {n_img} images (`train/` + `val/`), {n_box} auto-prelabeled instances, `dataset.yaml`, `qa_previews/`.")
    readme_lines += [
        "",
        "## Usage on Kaggle GPU",
        "Each sub-folder contains a ready-to-use Ultralytics `dataset.yaml` pointing to `/kaggle/input/" + args.slug + "/<subset>`.",
        "Recommended training strategy: combine these European night/winter/event synthetic images (15-25%) with real open-source aerial crowd datasets (VisDrone, CrowdHuman, DroneCrowd).",
    ]
    (BUNDLE_DIR / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    meta = {
        "title": args.title,
        "id": dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (BUNDLE_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[OK] Staged Kaggle bundle at {BUNDLE_DIR} (id={dataset_id})")
    if args.no_upload:
        return

    # Check if dataset already exists on Kaggle -> version vs create
    check = subprocess.run(
        ["kaggle", "datasets", "status", dataset_id],
        capture_output=True,
        text=True,
    )
    if check.returncode == 0:
        cmd = [
            "kaggle", "datasets", "version",
            "-p", str(BUNDLE_DIR),
            "-m", f"Updated synthetic datasets ({', '.join(included_summary.keys())})",
            "--dir-mode", "zip",
        ]
        print(f"[Kaggle] Updating existing dataset {dataset_id} ...")
    else:
        cmd = [
            "kaggle", "datasets", "create",
            "-p", str(BUNDLE_DIR),
            "--dir-mode", "zip",
        ]
        if args.public:
            cmd.append("--public")
        print(f"[Kaggle] Creating new private dataset {dataset_id} ...")

    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout)
    if res.stderr:
        print(res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"Kaggle upload failed (exit {res.returncode})")
    print(f"[DONE] Published to https://www.kaggle.com/datasets/{dataset_id}")


if __name__ == "__main__":
    main()
