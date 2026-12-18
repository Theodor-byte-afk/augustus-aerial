#!/usr/bin/env python3
"""
Automatisierte Trainingsdaten-Pipeline & Auto-Labeling in AirSimNH (`generate_synth_dataset.py`).

Features (WP 2):
- Fliegt bzw. rastert AirSimNH automatisiert über 15..75 m Höhe und Gimbal -90°..-15° ab.
- Synchroner Abruf von 1280×720 RGB (`ImageType.Scene`) + unkomprimierter Segmentation
  (`ImageType.Segmentation`, `compress=False`) + optionaler 16-bit DepthPlanar Ground-Truth.
- Kalibriert die exakte AirSim-BGR-Farbtabelle für alle 20 Klassen dynamisch beim Start
  (100 % pixelgenau, kein Raten von Paletten).
- Wandelt jede Segmentierungs-ID via `cv2.findContours` + `cv2.approxPolyDP` direkt in
  Ultralytics YOLO-seg Polygon-Labels (`.txt`) um + erstellt `data.yaml`.
- Domain Randomization: Sonnenstand (`simSetTimeOfDay`), Wetter/Nebel (`simSetWeatherParameter`),
  Flughöhe, Gimbal-Winkel.
- Real-Kamera-Artefakte im Post-Processing: Motion Blur, Sensorrauschen und reale
  H.264/JPEG-Kompressionsartefakte (für 1:1-Generalisierung auf RosettaDrones Videostream).

Beispiel:
    python generate_synth_dataset.py --count 5000 --out dataset/aerial_p2_seg_synth
    python generate_synth_dataset.py --count 20 --preview  # Schneller Testlauf
"""

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import airsim
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "training"))
from taxonomy import AERIAL_CLASSES, AIRSIM_NH_REGEX_RULES, CLASS_TO_SEG_ID, SEG_ID_TO_CLASS_ID

VEHICLE_NAME = "MavicSim"
CAMERA_NAME = "front_center"
CAM_POS = (0.55, 0.0, 0.15)


def calibrate_seg_palette(client: airsim.MultirotorClient) -> Dict[Tuple[int, int, int], int]:
    """
    Misst empirisch die exakte BGR-Farbe jeder AirSim-Segmentation-ID (1..20)
    -> 100 % exakt für diese Unreal-Version und Gamma-Einstellung!
    """
    bgr_to_cls: Dict[Tuple[int, int, int], int] = {}
    req = [airsim.ImageRequest(CAMERA_NAME, airsim.ImageType.Segmentation, False, False)]
    # Startpose mit sicherer Sicht auf Objekte
    client.simSetCameraPose(
        CAMERA_NAME,
        airsim.Pose(airsim.Vector3r(*CAM_POS), airsim.to_quaternion(math.radians(-25.0), 0.0, 0.0)),
        vehicle_name=VEHICLE_NAME,
    )
    for seg_id in range(1, len(AERIAL_CLASSES) + 1):
        client.simSetSegmentationObjectID(".*", seg_id, True)
        time.sleep(0.02)
        resp = client.simGetImages(req, vehicle_name=VEHICLE_NAME)[0]
        img = np.frombuffer(resp.image_data_uint8, dtype=np.uint8).reshape(resp.height, resp.width, 3)
        # Häufigste Nicht-Schwarz-Farbe = exakter BGR-Wert für seg_id
        flat = img.reshape(-1, 3)
        non_zero = flat[np.any(flat > 0, axis=1)]
        if len(non_zero) == 0:
            continue
        colors, counts = np.unique(non_zero, axis=0, return_counts=True)
        dom = tuple(int(c) for c in colors[int(np.argmax(counts))])
        bgr_to_cls[dom] = SEG_ID_TO_CLASS_ID[seg_id]
    return bgr_to_cls


def apply_taxonomy_seg_ids(client: airsim.MultirotorClient) -> None:
    """Weist allen AirSimNH-Meshes ihre eindeutige 20-Klassen-Segmentation-ID (1..20) zu."""
    client.simSetSegmentationObjectID(".*", 0, True)
    for regex_pat, cls_name in AIRSIM_NH_REGEX_RULES:
        seg_id = CLASS_TO_SEG_ID[cls_name]
        client.simSetSegmentationObjectID(regex_pat, seg_id, True)


def apply_real_camera_artifacts(bgr: np.ndarray, rng: random.Random, ffmpeg_bin: Optional[str]) -> np.ndarray:
    """
    Simuliert echte DJI Mavic Pro + RosettaDrone Kamera- & Stream-Artefakte:
    - Leichte Bewegungsunschärfe (Motion Blur Kernel)
    - Sensor-Rauschen & Belichtungs-Jitter
    - H.264 / JPEG-Kompressionsartefakte (wie über UDP 5600 RTP)
    """
    out = bgr.copy()

    # 1) Zufällige Bewegungsunschärfe (55% der Frames)
    if rng.random() < 0.55:
        k = rng.choice([3, 5, 7])
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        out = cv2.filter2D(out, -1, kernel)

    # 2) Belichtungs-/Kontrast-Jitter + leichtes Sensorrauschen
    alpha = rng.uniform(0.88, 1.14)
    beta = rng.uniform(-12.0, 12.0)
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255)
    sigma = rng.uniform(1.5, 5.5)
    noise = np.random.normal(0.0, sigma, out.shape).astype(np.float32)
    out = np.clip(out + noise, 0, 255).astype(np.uint8)

    # 3) Kompressionsartefakte (echter H.264 1-Frame-Roundtrip falls gewünscht, sonst JPEG Q55-82)
    if ffmpeg_bin is not None and rng.random() < 0.20:
        try:
            h, w = out.shape[:2]
            crf = str(rng.randint(24, 33))
            p1 = subprocess.run(
                [
                    ffmpeg_bin, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{w}x{h}", "-i", "pipe:0", "-c:v", "libx264", "-preset", "ultrafast",
                    "-crf", crf, "-f", "h264", "pipe:1",
                ],
                input=out.tobytes(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=4,
            )
            if p1.returncode == 0 and p1.stdout:
                p2 = subprocess.run(
                    [
                        ffmpeg_bin, "-loglevel", "error", "-f", "h264", "-i", "pipe:0",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
                    ],
                    input=p1.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=4,
                )
                if p2.returncode == 0 and len(p2.stdout) == h * w * 3:
                    return np.frombuffer(p2.stdout, dtype=np.uint8).reshape(h, w, 3).copy()
        except Exception:
            pass

    q = rng.randint(58, 84)
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if dec is not None:
            return dec
    return out


def seg_to_yolo_polygons(
    seg_bgr: np.ndarray,
    bgr_to_cls: Dict[Tuple[int, int, int], int],
    min_area_px: int = 36,
    max_pts: int = 48,
) -> List[Tuple[int, List[Tuple[float, float]]]]:
    """Extrahiert aus unkomprimierter AirSim-Segmentation saubere YOLO-seg-Polygone."""
    h, w = seg_bgr.shape[:2]
    labels: List[Tuple[int, List[Tuple[float, float]]]] = []

    # Einzigartige Farben im aktuellen Frame (sehr schnell, typ. 4..14 Farben)
    uniq = np.unique(seg_bgr.reshape(-1, 3), axis=0)
    for col_arr in uniq:
        col = (int(col_arr[0]), int(col_arr[1]), int(col_arr[2]))
        cls_id = bgr_to_cls.get(col)
        if cls_id is None:
            continue
        mask = np.all(seg_bgr == col_arr, axis=2).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < min_area_px:
                continue
            eps = 0.004 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
            if len(approx) < 3:
                continue
            if len(approx) > max_pts:
                idx = np.linspace(0, len(approx) - 1, max_pts, dtype=int)
                approx = approx[idx]
            pts_norm = [(round(float(x) / w, 5), round(float(y) / h, 5)) for x, y in approx]
            labels.append((cls_id, pts_norm))
    return labels


def draw_preview_overlay(bgr: np.ndarray, polys: List[Tuple[int, List[Tuple[float, float]]]]) -> np.ndarray:
    vis = bgr.copy()
    h, w = vis.shape[:2]
    rng = random.Random(42)
    palette = [(rng.randint(50, 255), rng.randint(50, 255), rng.randint(50, 255)) for _ in range(len(AERIAL_CLASSES))]
    overlay = vis.copy()
    for cls_id, pts_norm in polys:
        pts = np.array([[int(x * w), int(y * h)] for x, y in pts_norm], dtype=np.int32)
        c = palette[cls_id % len(palette)]
        cv2.fillPoly(overlay, [pts], c)
        cv2.polylines(vis, [pts], True, c, 2, cv2.LINE_AA)
        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        cv2.putText(vis, AERIAL_CLASSES[cls_id], (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.30, vis, 0.70, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="AirSimNH Auto-Labeling Pipeline für YOLO-p2-seg (20 Klassen)")
    ap.add_argument("--count", type=int, default=1000, help="Anzahl synthetischer Frames (z.B. 5000)")
    ap.add_argument("--out", default="dataset/aerial_p2_seg_synth", help="Ausgabe-Ordner (YOLO-seg Format)")
    ap.add_argument("--val-ratio", type=float, default=0.12, help="Validierungsanteil")
    ap.add_argument("--alt-min", type=float, default=15.0, help="Minimale Flughöhe (m)")
    ap.add_argument("--alt-max", type=float, default=75.0, help="Maximale Flughöhe (m)")
    ap.add_argument("--preview", action="store_true", help="Speichert Overlay-Vorschaubilder zur Kontrolle")
    ap.add_argument("--save-depth", action="store_true", help="Speichert zusätzlich 16-bit DepthPlanar GT (mm)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    ffmpeg_bin = shutil.which("ffmpeg")

    out_root = Path(args.out)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    if args.preview:
        (out_root / "preview_overlays").mkdir(parents=True, exist_ok=True)
    if args.save_depth:
        (out_root / "depth_gt").mkdir(parents=True, exist_ok=True)

    # data.yaml für Ultralytics schreiben
    yaml_lines = [
        f"path: {out_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(AERIAL_CLASSES)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(AERIAL_CLASSES)]
    (out_root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True, vehicle_name=VEHICLE_NAME)
    client.simEnableWeather(True)

    print("1/3 Kalibriere exakte AirSim-Segmentation-Farbtabelle (IDs 1..20) ...")
    bgr_to_cls = calibrate_seg_palette(client)
    print(f"    -> {len(bgr_to_cls)} Klassenfarben pixelgenau kalibriert.")

    print("2/3 Wende 20-Klassen Luftbild-Taxonomie auf AirSimNH-Meshes an ...")
    apply_taxonomy_seg_ids(client)

    print(f"3/3 Erzeuge {args.count} synthetische 1280×720 Frames mit Domain Randomization ...")
    reqs = [
        airsim.ImageRequest(CAMERA_NAME, airsim.ImageType.Scene, False, False),
        airsim.ImageRequest(CAMERA_NAME, airsim.ImageType.Segmentation, False, False),
    ]
    if args.save_depth:
        reqs.append(airsim.ImageRequest(CAMERA_NAME, airsim.ImageType.DepthPlanar, True, False))

    class_counts: Dict[str, int] = {c: 0 for c in AERIAL_CLASSES}
    saved = 0
    t0 = time.monotonic()

    for idx in range(args.count):
        # Domain Randomization alle 5 Frames (Sonnenstand + Wetter/Nebel)
        if idx % 5 == 0:
            hour = rng.randint(7, 18)
            minute = rng.randint(0, 59)
            client.simSetTimeOfDay(True, start_datetime=f"2026-06-15 {hour:02d}:{minute:02d}:00", is_start_datetime_dst=True)
            fog = rng.uniform(0.0, 0.35) if rng.random() < 0.45 else 0.0
            rain = rng.uniform(0.0, 0.30) if rng.random() < 0.25 else 0.0
            dust = rng.uniform(0.0, 0.25) if rng.random() < 0.20 else 0.0
            client.simSetWeatherParameter(airsim.WeatherParameter.Fog, fog)
            client.simSetWeatherParameter(airsim.WeatherParameter.Rain, rain)
            client.simSetWeatherParameter(airsim.WeatherParameter.Dust, dust)

        # Zufällige Raster-Position über AirSimNH (Höhe 15..75 m, Gimbal -90°..-15°)
        x = rng.uniform(-110.0, 110.0)
        y = rng.uniform(-110.0, 110.0)
        alt = rng.uniform(args.alt_min, args.alt_max)
        yaw_deg = rng.uniform(0.0, 360.0)
        gimbal_deg = rng.uniform(-90.0, -15.0)

        pose = airsim.Pose(
            airsim.Vector3r(x, y, -alt),
            airsim.to_quaternion(0.0, 0.0, math.radians(yaw_deg)),
        )
        client.simSetVehiclePose(pose, ignore_collision=True, vehicle_name=VEHICLE_NAME)
        client.simSetCameraPose(
            CAMERA_NAME,
            airsim.Pose(airsim.Vector3r(*CAM_POS), airsim.to_quaternion(math.radians(gimbal_deg), 0.0, 0.0)),
            vehicle_name=VEHICLE_NAME,
        )
        time.sleep(0.05)

        resps = client.simGetImages(reqs, vehicle_name=VEHICLE_NAME)
        if len(resps) < 2 or resps[0].width == 0 or resps[1].width == 0:
            continue

        rgb_raw = np.frombuffer(resps[0].image_data_uint8, dtype=np.uint8).reshape(resps[0].height, resps[0].width, 3).copy()
        seg_raw = np.frombuffer(resps[1].image_data_uint8, dtype=np.uint8).reshape(resps[1].height, resps[1].width, 3).copy()

        polys = seg_to_yolo_polygons(seg_raw, bgr_to_cls, min_area_px=36)
        if not polys:
            continue

        rgb_aug = apply_real_camera_artifacts(rgb_raw, rng, ffmpeg_bin)
        split = "val" if rng.random() < args.val_ratio else "train"
        stem = f"nh_{idx:06d}_h{int(alt)}_g{int(abs(gimbal_deg))}"

        cv2.imwrite(str(out_root / "images" / split / f"{stem}.jpg"), rgb_aug, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        lines = []
        for cls_id, pts in polys:
            class_counts[AERIAL_CLASSES[cls_id]] += 1
            coords = " ".join(f"{px:.5f} {py:.5f}" for px, py in pts)
            lines.append(f"{cls_id} {coords}")
        (out_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        if args.save_depth and len(resps) > 2 and resps[2].width > 0:
            dep = airsim.list_to_2d_float_array(resps[2].image_data_float, resps[2].width, resps[2].height)
            dep_mm = np.clip(np.nan_to_num(dep, nan=65.0, posinf=65.0) * 1000.0, 0, 65535).astype(np.uint16)
            cv2.imwrite(str(out_root / "depth_gt" / f"{stem}.png"), dep_mm)

        if args.preview and saved < 12:
            ov = draw_preview_overlay(rgb_aug, polys)
            cv2.imwrite(str(out_root / "preview_overlays" / f"{stem}_overlay.jpg"), ov, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        saved += 1
        if saved % 10 == 0 or saved == args.count:
            dt = time.monotonic() - t0
            print(f"  [{saved}/{args.count}] {stem} | {len(polys)} Polygone | {saved / max(0.1, dt):.1f} Frames/s")

    # Wetter & Drohne wieder sauber zurücksetzen
    client.simSetWeatherParameter(airsim.WeatherParameter.Fog, 0.0)
    client.simSetWeatherParameter(airsim.WeatherParameter.Rain, 0.0)
    client.simSetWeatherParameter(airsim.WeatherParameter.Dust, 0.0)
    client.reset()

    stats = {
        "saved_frames": saved,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "class_polygons": {k: v for k, v in class_counts.items() if v > 0},
    }
    (out_root / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nFERTIG! Statistik:", json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
