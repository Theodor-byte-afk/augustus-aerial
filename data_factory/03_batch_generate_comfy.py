"""Augustus Aerial - Headless ComfyUI Batch Generator (RX 5700 XT DirectML).

Drives local ComfyUI via its HTTP API using:
  - Base Checkpoint : RealVisXL_V5.0_fp16.safetensors
  - Fast 4-Step LoRA: dmd2_sdxl_4step_lora_fp16.safetensors (steps=4, cfg=1.0, lcm + sgm_uniform)
  - FP16 Safe VAE   : sdxl_vae_fp16_fix.safetensors
  - ControlNet Depth: diffusers_xl_depth_mid.safetensors (optional, matched real/sim depth map)
  - IP-Adapter Plus : ip-adapter-plus_sdxl_vit-h.safetensors + CLIP-ViT-H-14 (optional, scenario-matched refs)

Supports 4 generation modes:
  - fast      : Pure DMD2-SDXL 4-step (~14s/img on RX 5700 XT)
  - ipadapter : DMD2-SDXL + scenario-matched IP-Adapter style/sensor transfer
  - full      : DMD2-SDXL + scenario-matched IP-Adapter + matched ControlNet Depth
  - mixed     : 50% fast + 30% ipadapter + 20% full (best speed + realism + diversity for YOLO!)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import requests

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPTS = BASE_DIR / "prompts" / "batch_prompts.json"
DEFAULT_DEPTH_DIR = BASE_DIR / "inputs" / "depth_real"
DEFAULT_REFS_DIR = BASE_DIR / "inputs" / "mavic_refs"
DEFAULT_IMAGES_OUT = BASE_DIR / "output" / "images"
DEFAULT_META_OUT = BASE_DIR / "output" / "meta"
DEFAULT_WORKFLOW_EXPORT = BASE_DIR / "workflows" / "augustus_dmd2_sdxl_api.json"

DEFAULT_MODELS = {
    "checkpoint": "RealVisXL_V5.0_fp16.safetensors",
    "lora": "dmd2_sdxl_4step_lora_fp16.safetensors",
    "vae": "sdxl_vae_fp16_fix.safetensors",
    "controlnet": "diffusers_xl_depth_mid.safetensors",
    "ipadapter": "ip-adapter-plus_sdxl_vit-h.safetensors",
    "clip_vision": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
}

SCENARIO_TO_CATEGORIES: dict[str, list[str]] = {
    "christmas_market_bottleneck": ["christmas_market", "plaza"],
    "christmas_market_vehicle_approach": ["christmas_market", "plaza"],
    "festival_stage_dense_crowd": ["festival"],
    "stadium_entry_queue": ["stadium", "plaza"],
    "blocked_emergency_exit": ["plaza", "stadium", "christmas_market"],
    "counterflow_passage": ["plaza", "christmas_market", "festival"],
    "medical_lying_person_helper_circle": ["plaza", "christmas_market", "festival"],
    "calm_normal_plaza": ["plaza", "christmas_market"],
}


def wait_for_comfyui(server_url: str, timeout_s: float = 120.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        try:
            r = requests.get(f"{server_url}/system_stats", timeout=5)
            if r.status_code == 200:
                return r.json()
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.5)
    raise RuntimeError(f"ComfyUI at {server_url} not reachable after {timeout_s:.0f}s ({last_err})")


def upload_image(server_url: str, img_path: Path, subfolder: str = "augustus_factory") -> str:
    mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    with img_path.open("rb") as f:
        files = {"image": (img_path.name, f, mime)}
        data = {"overwrite": "true", "subfolder": subfolder}
        r = requests.post(f"{server_url}/upload/image", files=files, data=data, timeout=30)
        r.raise_for_status()
        info = r.json()
    name = info["name"]
    sub = info.get("subfolder", "")
    return f"{sub}/{name}" if sub else name


def build_comfy_workflow(
    positive_prompt: str,
    negative_prompt: str,
    seed: int,
    width: int = 1024,
    height: int = 576,
    steps: int = 4,
    cfg: float = 1.0,
    sampler_name: str = "lcm",
    scheduler: str = "sgm_uniform",
    lora_strength: float = 1.0,
    depth_comfy_name: str | None = None,
    depth_strength: float = 0.38,
    depth_end_percent: float = 0.60,
    ip_ref_comfy_name: str | None = None,
    ip_weight: float = 0.25,
    ip_weight_type: str = "style transfer",
    filename_prefix: str = "augustus",
    models: dict[str, str] | None = None,
) -> dict[str, Any]:
    m = {**DEFAULT_MODELS, **(models or {})}

    graph: dict[str, Any] = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": m["checkpoint"]},
        },
        "2": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": m["vae"]},
        },
        "3": {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0],
                "clip": ["1", 1],
                "lora_name": m["lora"],
                "strength_model": lora_strength,
                "strength_clip": lora_strength,
            },
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": positive_prompt, "clip": ["3", 1]},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt, "clip": ["3", 1]},
        },
        "6": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
    }

    model_ref: list[Any] = ["3", 0]
    pos_ref: list[Any] = ["4", 0]
    neg_ref: list[Any] = ["5", 0]

    if ip_ref_comfy_name and ip_weight > 0.0:
        graph["20"] = {
            "class_type": "IPAdapterModelLoader",
            "inputs": {"ipadapter_file": m["ipadapter"]},
        }
        graph["21"] = {
            "class_type": "CLIPVisionLoader",
            "inputs": {"clip_name": m["clip_vision"]},
        }
        graph["22"] = {
            "class_type": "LoadImage",
            "inputs": {"image": ip_ref_comfy_name},
        }
        graph["23"] = {
            "class_type": "IPAdapterAdvanced",
            "inputs": {
                "model": model_ref,
                "ipadapter": ["20", 0],
                "clip_vision": ["21", 0],
                "image": ["22", 0],
                "weight": float(ip_weight),
                "weight_type": ip_weight_type,
                "combine_embeds": "concat",
                "start_at": 0.0,
                "end_at": 0.85,
                "embeds_scaling": "V only",
            },
        }
        model_ref = ["23", 0]

    if depth_comfy_name and depth_strength > 0.0:
        graph["30"] = {
            "class_type": "ControlNetLoader",
            "inputs": {"control_net_name": m["controlnet"]},
        }
        graph["31"] = {
            "class_type": "LoadImage",
            "inputs": {"image": depth_comfy_name},
        }
        graph["32"] = {
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "positive": pos_ref,
                "negative": neg_ref,
                "control_net": ["30", 0],
                "image": ["31", 0],
                "strength": float(depth_strength),
                "start_percent": 0.0,
                "end_percent": float(depth_end_percent),
                "vae": ["2", 0],
            },
        }
        pos_ref = ["32", 0]
        neg_ref = ["32", 1]

    graph["40"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": ["6", 0],
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": 1.0,
        },
    }
    graph["41"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["40", 0], "vae": ["2", 0]},
    }
    graph["42"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["41", 0], "filename_prefix": filename_prefix},
    }
    return graph


def submit_and_wait(
    server_url: str, workflow: dict[str, Any], client_id: str, timeout_s: float = 360.0
) -> dict[str, Any]:
    resp = requests.post(
        f"{server_url}/prompt",
        json={"prompt": workflow, "client_id": client_id},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"ComfyUI /prompt rejected ({resp.status_code}): {resp.text[:800]}")
    prompt_id = resp.json()["prompt_id"]

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            h = requests.get(f"{server_url}/history/{prompt_id}", timeout=30)
            h.raise_for_status()
            data = h.json()
            if prompt_id in data:
                entry = data[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error: {json.dumps(status)[:1000]}")
                if entry.get("outputs"):
                    return entry
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError):
            pass
        time.sleep(0.8)
    raise TimeoutError(f"Timed out waiting for prompt_id={prompt_id}")


def download_output_image(server_url: str, history_entry: dict[str, Any], dst_path: Path) -> Path:
    outputs = history_entry.get("outputs", {})
    save_out = outputs.get("42", {})
    images = save_out.get("images", [])
    if not images:
        raise RuntimeError(f"No output images in ComfyUI history: {outputs}")
    img_info = images[0]
    params = urllib.parse.urlencode(
        {
            "filename": img_info["filename"],
            "subfolder": img_info.get("subfolder", ""),
            "type": img_info.get("type", "output"),
        }
    )
    r = requests.get(f"{server_url}/view?{params}", timeout=30)
    r.raise_for_status()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(r.content)
    return dst_path


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


def load_categorized_refs(refs_dir: Path) -> tuple[dict[str, list[Path]], list[Path]]:
    all_refs = list_images(refs_dir)
    by_cat: dict[str, list[Path]] = {}
    sources_file = refs_dir / "sources.json"
    if sources_file.exists():
        try:
            records = json.loads(sources_file.read_text(encoding="utf-8"))
            for rec in records:
                p = refs_dir / rec.get("file", "")
                cat = str(rec.get("category", "general"))
                if p.exists():
                    by_cat.setdefault(cat, []).append(p)
        except Exception:
            pass
    # Put user_ref_* first in each bucket so user's core photos get strong representation
    for cat, paths in by_cat.items():
        paths.sort(key=lambda p: (0 if p.name.startswith("user_ref_") else 1, p.name))
    return by_cat, all_refs


def pick_matched_ref_and_depth(
    scenario_id: str,
    idx: int,
    refs_by_cat: dict[str, list[Path]],
    all_refs: list[Path],
    depth_dir: Path,
    all_depths: list[Path],
) -> tuple[Path | None, Path | None]:
    cats = SCENARIO_TO_CATEGORIES.get(scenario_id, [])
    pool: list[Path] = []
    for c in cats:
        pool.extend(refs_by_cat.get(c, []))
    if not pool:
        pool = all_refs

    ref_path = pool[idx % len(pool)] if pool else None

    # Prefer depth map matching the exact chosen reference photo if available
    depth_path: Path | None = None
    if ref_path is not None and depth_dir.exists():
        matches = list(depth_dir.glob(f"*{ref_path.stem}*.png"))
        if matches:
            depth_path = matches[0]
    if depth_path is None and all_depths:
        depth_path = all_depths[idx % len(all_depths)]
    return ref_path, depth_path


def resolve_item_mode(global_mode: str, idx: int) -> tuple[bool, bool]:
    """Return (use_ipadapter, use_depth) for item index."""
    if global_mode == "fast":
        return False, False
    if global_mode == "ipadapter":
        return True, False
    if global_mode == "full":
        return True, True
    # mixed: 50% fast, 30% ipadapter, 20% full (in clean blocks to avoid thrashing ComfyUI VRAM/RAM!)
    slot = idx % 10
    if slot < 5:
        return False, False
    if slot < 8:
        return True, False
    return True, True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Headless ComfyUI DMD2-SDXL + ControlNet Depth + IP-Adapter batch generator."
    )
    parser.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI server URL.")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS, help="Input batch_prompts.json.")
    parser.add_argument("--count", type=int, default=0, help="Limit number of images (0 = all prompts).")
    parser.add_argument(
        "--mode",
        choices=["fast", "ipadapter", "full", "mixed"],
        default=None,
        help="Generation mode (overrides --use-depth/--use-ipadapter if set).",
    )
    parser.add_argument("--steps", type=int, default=4, help="DMD2 steps (4 recommended).")
    parser.add_argument("--cfg", type=float, default=1.0, help="DMD2 CFG scale (1.0 recommended).")
    parser.add_argument("--sampler", default="lcm", help="Sampler (lcm or euler recommended for DMD2).")
    parser.add_argument("--scheduler", default="sgm_uniform", help="Scheduler (sgm_uniform/simple/normal).")
    parser.add_argument("--use-depth", action="store_true", help="Enable ControlNet Depth conditioning.")
    parser.add_argument("--depth-dir", type=Path, default=DEFAULT_DEPTH_DIR)
    parser.add_argument("--depth-strength", type=float, default=0.38)
    parser.add_argument("--depth-end-percent", type=float, default=0.60)
    parser.add_argument("--use-ipadapter", action="store_true", help="Enable Mavic/reference IP-Adapter.")
    parser.add_argument("--refs-dir", type=Path, default=DEFAULT_REFS_DIR)
    parser.add_argument("--ip-weight", type=float, default=0.25)
    parser.add_argument("--ip-weight-type", default="style transfer")
    parser.add_argument("--resume", action="store_true", help="Skip already-generated image IDs.")
    parser.add_argument("--images-out", type=Path, default=DEFAULT_IMAGES_OUT)
    parser.add_argument("--meta-out", type=Path, default=DEFAULT_META_OUT)
    args = parser.parse_args()

    if args.mode is None:
        if args.use_depth and args.use_ipadapter:
            effective_mode = "full"
        elif args.use_ipadapter:
            effective_mode = "ipadapter"
        elif args.use_depth:
            effective_mode = "full"
        else:
            effective_mode = "fast"
    else:
        effective_mode = args.mode

    if not args.prompts.exists():
        raise FileNotFoundError(f"Prompts file missing: {args.prompts}. Run 01_generate_prompts.py first.")

    payload = json.loads(args.prompts.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = payload["items"]
    if args.count > 0:
        items = items[: args.count]

    print(f"[ComfyUI] Connecting to {args.server} (mode={effective_mode}) ...")
    stats = wait_for_comfyui(args.server, timeout_s=60.0)
    dev_names = [d.get("name", "?") for d in stats.get("devices", [])]
    print(f"[ComfyUI] Online! Devices: {dev_names}")

    depth_dir = args.depth_dir if args.depth_dir.exists() else (BASE_DIR / "inputs" / "depth")
    all_depths = list_images(depth_dir)
    refs_by_cat, all_refs = load_categorized_refs(args.refs_dir)
    print(
        f"[Inputs] Refs: {len(all_refs)} ({', '.join(f'{k}:{len(v)}' for k, v in sorted(refs_by_cat.items()))}) "
        f"| Depth maps: {len(all_depths)} ({depth_dir.name})"
    )

    uploaded_depth: dict[Path, str] = {}
    uploaded_refs: dict[Path, str] = {}

    sample_wf = build_comfy_workflow(
        positive_prompt=items[0]["positive_prompt"],
        negative_prompt=items[0]["negative_prompt"],
        seed=items[0]["seed"],
        width=items[0].get("width", 1024),
        height=items[0].get("height", 576),
        steps=args.steps,
        cfg=args.cfg,
        sampler_name=args.sampler,
        scheduler=args.scheduler,
        depth_comfy_name="augustus_factory/sample_depth.png",
        depth_strength=args.depth_strength,
        depth_end_percent=args.depth_end_percent,
        ip_ref_comfy_name="augustus_factory/sample_mavic_ref.jpg",
        ip_weight=args.ip_weight,
        ip_weight_type=args.ip_weight_type,
    )
    DEFAULT_WORKFLOW_EXPORT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_WORKFLOW_EXPORT.write_text(json.dumps(sample_wf, indent=2), encoding="utf-8")

    args.images_out.mkdir(parents=True, exist_ok=True)
    args.meta_out.mkdir(parents=True, exist_ok=True)

    # Order items by sub-mode (fast -> ipadapter -> full) so ComfyUI minimizes model reloads!
    indexed_items = []
    for idx, item in enumerate(items):
        use_ip, use_dp = resolve_item_mode(effective_mode, idx)
        if not all_refs:
            use_ip = False
        if not all_depths:
            use_dp = False
        group_order = (0 if (not use_ip and not use_dp) else (1 if (use_ip and not use_dp) else 2))
        indexed_items.append((group_order, idx, item, use_ip, use_dp))
    indexed_items.sort(key=lambda t: (t[0], t[1]))

    client_id = str(uuid.uuid4())
    timings: list[float] = []
    done = 0

    for run_pos, (_, orig_idx, item, use_ip, use_dp) in enumerate(indexed_items, start=1):
        img_id = item["id"]
        out_png = args.images_out / f"{img_id}.png"
        out_meta = args.meta_out / f"{img_id}.json"

        if args.resume and out_png.exists() and out_meta.exists():
            print(f"[{run_pos}/{len(indexed_items)}] SKIP: {img_id}")
            continue

        matched_ref, matched_depth = pick_matched_ref_and_depth(
            item["scenario_id"], orig_idx, refs_by_cat, all_refs, depth_dir, all_depths
        )

        depth_path: Path | None = matched_depth if use_dp else None
        depth_comfy: str | None = None
        if depth_path is not None:
            if depth_path not in uploaded_depth:
                uploaded_depth[depth_path] = upload_image(args.server, depth_path)
            depth_comfy = uploaded_depth[depth_path]

        ref_path: Path | None = matched_ref if use_ip else None
        ref_comfy: str | None = None
        if ref_path is not None:
            if ref_path not in uploaded_refs:
                uploaded_refs[ref_path] = upload_image(args.server, ref_path)
            ref_comfy = uploaded_refs[ref_path]

        wf = build_comfy_workflow(
            positive_prompt=item["positive_prompt"],
            negative_prompt=item["negative_prompt"],
            seed=item["seed"],
            width=item.get("width", 1024),
            height=item.get("height", 576),
            steps=args.steps,
            cfg=args.cfg,
            sampler_name=args.sampler,
            scheduler=args.scheduler,
            depth_comfy_name=depth_comfy,
            depth_strength=args.depth_strength,
            depth_end_percent=args.depth_end_percent,
            ip_ref_comfy_name=ref_comfy,
            ip_weight=args.ip_weight,
            ip_weight_type=args.ip_weight_type,
            filename_prefix=f"augustus/{img_id}",
        )

        t0 = time.perf_counter()
        hist = submit_and_wait(args.server, wf, client_id=client_id)
        download_output_image(args.server, hist, out_png)
        dt = time.perf_counter() - t0
        timings.append(dt)
        done += 1

        submode = "full" if (use_ip and use_dp) else ("ipadapter" if use_ip else "fast")
        try:
            rel_img = str(out_png.resolve().relative_to(BASE_DIR.resolve()))
        except ValueError:
            rel_img = str(out_png)
        meta = {
            **item,
            "generation_mode": submode,
            "image_file": rel_img,
            "generation_seconds": round(dt, 2),
            "steps": args.steps,
            "cfg": args.cfg,
            "sampler": args.sampler,
            "scheduler": args.scheduler,
            "models": DEFAULT_MODELS,
            "controlnet_depth_source": str(depth_path.name) if depth_path else None,
            "controlnet_depth_strength": args.depth_strength if depth_path else 0.0,
            "ip_adapter_ref_source": str(ref_path.name) if ref_path else None,
            "ip_adapter_weight": args.ip_weight if ref_path else 0.0,
        }
        out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        avg_s = sum(timings) / len(timings)
        rem_s = avg_s * (len(indexed_items) - run_pos)
        flags = [submode]
        if ref_path:
            flags.append(f"IP:{ref_path.name}")
        if depth_path:
            flags.append(f"Depth:{depth_path.name}")
        print(
            f"[{run_pos}/{len(indexed_items)}] OK {out_png.name} in {dt:.1f}s "
            f"(avg {avg_s:.1f}s, ETA {rem_s/60:.1f}m) [{' | '.join(flags)}]",
            flush=True,
        )

    if timings:
        print(
            f"\n[DONE] Generated {done} image(s) -> {args.images_out} "
            f"| total {sum(timings)/60:.1f}m | avg {sum(timings)/len(timings):.2f}s/img"
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[STOPPED] Interrupted by user (use --resume to continue).")
        sys.exit(130)
