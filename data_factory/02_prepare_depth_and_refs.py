"""Augustus Aerial - ControlNet Depth Map & Mavic Pro Reference Staging.

1. Generates clean 16:9 (1024x576) ControlNet Depth maps (white=near, black=far)
   from existing AirSim simulator captures using the local ONNX Depth Anything V2
   model (directml/cpu) so SDXL ControlNet Depth preserves real aerial geometry.
2. Stages DJI Mavic Pro color/sensor reference stills into inputs/mavic_refs/
   for lightly weighted IP-Adapter style consistency.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_DEPTH_OUT = BASE_DIR / "inputs" / "depth"
DEFAULT_REFS_OUT = BASE_DIR / "inputs" / "mavic_refs"
DEFAULT_ONNX_MODEL = (
    PROJECT_ROOT / "local_llm" / "models" / "depth_v2_metric_outdoor_small" / "model_308.onnx"
)
DEFAULT_SIM_DIRS = [
    PROJECT_ROOT / "dataset" / "augustus_events_sim" / "det" / "images" / "train",
    PROJECT_ROOT / "dataset" / "augustus_sim_test" / "det" / "images" / "train",
    PROJECT_ROOT / "photos",
]


def load_depth_session(model_path: Path):
    import onnxruntime as ort

    providers = ort.get_available_providers()
    preferred = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in providers]
    if not preferred:
        preferred = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(model_path), providers=preferred)
    active = sess.get_providers()[0]
    print(f"[Depth] Loaded {model_path.name} on {active}")
    return sess


def estimate_controlnet_depth(
    sess, bgr: np.ndarray, out_w: int = 1024, out_h: int = 576
) -> np.ndarray:
    """Run Depth Anything V2 ONNX and convert to ControlNet Depth convention (white=near, black=far)."""
    inp_meta = sess.get_inputs()[0]
    shape = inp_meta.shape
    in_h = int(shape[2]) if isinstance(shape[2], int) else 308
    in_w = int(shape[3]) if isinstance(shape[3], int) else 308

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (resized - mean) / std
    tensor = np.transpose(norm, (2, 0, 1))[None, ...]

    out = sess.run(None, {inp_meta.name: tensor})[0]
    depth = np.squeeze(out).astype(np.float32)

    # Metric depth model outputs distance in meters (small = near, large = far).
    # ControlNet Depth (diffusers_xl_depth_mid) expects disparity: white (255) = near, black (0) = far.
    depth = np.clip(depth, 0.5, 250.0)
    disp = 1.0 / depth
    lo, hi = np.percentile(disp, [2.0, 98.0])
    if hi - lo < 1e-6:
        disp_norm = np.zeros_like(disp)
    else:
        disp_norm = np.clip((disp - lo) / (hi - lo), 0.0, 1.0)

    depth_u8 = (disp_norm * 255.0).astype(np.uint8)
    depth_resized = cv2.resize(depth_u8, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(depth_resized, cv2.COLOR_GRAY2BGR)


def collect_source_images(source_dirs: list[Path], max_count: int) -> list[Path]:
    found: list[Path] = []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    for d in source_dirs:
        if not d.exists():
            continue
        imgs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts)
        if not imgs:
            continue
        # Subsample evenly across folder so angles/locations are diverse
        step = max(1, len(imgs) // max(1, max_count))
        for p in imgs[::step]:
            found.append(p)
            if len(found) >= max_count:
                return found
    return found


def ensure_mavic_ref_dir(refs_out: Path, mavic_dir: Path | None, fallback_img: Path | None) -> None:
    refs_out.mkdir(parents=True, exist_ok=True)
    readme = refs_out / "README_MAVIC_REFS.txt"
    readme.write_text(
        "Lege hier 2 bis 8 echte Standbilder deiner DJI Mavic Pro (JPG/PNG, z.B. 16:9 Outdoor/Abend/Tag) ab.\n"
        "Der leicht gewichtete IP-Adapter (Standard weight=0.30, style transfer) nutzt diese Bilder automatisch\n"
        "als Farb-, Kontrast- und Sensor-Referenz fuer alle generierten Trainingsbilder.\n",
        encoding="utf-8",
    )
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    if mavic_dir and mavic_dir.exists():
        copied = 0
        for p in sorted(mavic_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                shutil.copy2(p, refs_out / p.name)
                copied += 1
        print(f"[Refs] Copied {copied} Mavic reference stills from {mavic_dir} -> {refs_out}")
        return

    existing = [p for p in refs_out.iterdir() if p.is_file() and p.suffix.lower() in exts]
    if not existing and fallback_img and fallback_img.exists():
        dst = refs_out / f"default_aerial_ref{fallback_img.suffix.lower()}"
        shutil.copy2(fallback_img, dst)
        print(
            f"[Refs] Staged fallback aerial reference {dst.name} (replace with real DJI Mavic Pro stills anytime!)"
        )
    else:
        print(f"[Refs] Found {len(existing)} reference image(s) in {refs_out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SDXL ControlNet Depth maps from simulator images and stage Mavic refs."
    )
    parser.add_argument("--max-depth", type=int, default=12, help="How many depth maps to generate.")
    parser.add_argument("--width", type=int, default=1024, help="Output depth map width.")
    parser.add_argument("--height", type=int, default=576, help="Output depth map height.")
    parser.add_argument("--source-dir", type=Path, default=None, help="Optional single source image folder.")
    parser.add_argument("--mavic-dir", type=Path, default=None, help="Optional folder with real Mavic Pro photos.")
    parser.add_argument("--depth-out", type=Path, default=DEFAULT_DEPTH_OUT)
    parser.add_argument("--refs-out", type=Path, default=DEFAULT_REFS_OUT)
    parser.add_argument("--onnx-model", type=Path, default=DEFAULT_ONNX_MODEL)
    args = parser.parse_args()

    sources = [args.source_dir] if args.source_dir else DEFAULT_SIM_DIRS
    imgs = collect_source_images(sources, args.max_depth)
    if not imgs:
        print("[WARN] No simulator images found for depth generation.")
        return

    args.depth_out.mkdir(parents=True, exist_ok=True)
    if not args.onnx_model.exists():
        raise FileNotFoundError(f"ONNX depth model not found: {args.onnx_model}")

    sess = load_depth_session(args.onnx_model)
    created = 0
    for idx, img_path in enumerate(imgs):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        depth_bgr = estimate_controlnet_depth(sess, bgr, out_w=args.width, out_h=args.height)
        out_name = f"depth_{idx:03d}_{img_path.stem}.png"
        cv2.imwrite(str(args.depth_out / out_name), depth_bgr)
        created += 1
        print(f"  [{created}/{len(imgs)}] {img_path.name} -> {out_name}")

    ensure_mavic_ref_dir(args.refs_out, args.mavic_dir, imgs[0] if imgs else None)
    print(f"[OK] Prepared {created} ControlNet depth maps in {args.depth_out}")


if __name__ == "__main__":
    main()
