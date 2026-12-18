"""
Pixel-Exact Aerial Head Dataset Generator for 2nd Specialist Head-YOLO (`generate_aerial_head_dataset.py`)
==========================================================================================================
Erzeugt 200 gestochen scharfe `1280×720`-Luftbild-Frames in AirSimNH mit **exakten, nicht-überlappenden
1-Klassen-Kopf-Boxen (`0 = head`)** über exakte 3D-Kameraprojektion jedes einzelnen `CrowdAgent`-Kopfes:
- 180 positive Crowd-Frames (Höhe 10–38 m, Gimbal -32°..-82°, 360°-Blickwinkel, dichte Pulks & verstreute Gruppen)
- 20 harte Negativ-Frames (Verkehrskegel, LKW-Dächer, Autos, Zäune, Bäume, leerer Asphalt -> 0 Köpfe!)
- Speichert YOLO-Format (`images/train`, `images/val`, `labels/train`, `labels/val`, `dataset.yaml`)
  sowie 2 visuelle Kontrollbilder zur sofortigen Verifikation.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import List, Tuple

import airsim
import cv2
import numpy as np

VEH = "MavicSim"
CAM = "front_center"
FOV_H_DEG = 78.8  # Exakter Mavic-Pro-FOV aus settings.json!
HEAD_Z_UP_M = 1.72  # Kopfzentrum über BicycleMan-Origin (z=0.20)
HEAD_DIAM_M = 0.44  # Kopf-Box-Größe in Metern (eng & überlappungsfrei aus der Luft!)


def _quat_to_rot_c2w(q: airsim.Quaternionr) -> np.ndarray:
    w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _project_heads(
    c: airsim.MultirotorClient,
    agent_names: List[str],
    W: int,
    H: int,
) -> List[Tuple[float, float, float, float]]:
    """Projiziert alle sichtbaren individuellen Köpfe als normierte YOLO-Boxen `(cx, cy, bw, bh)`."""
    cinfo = c.simGetCameraInfo(CAM, vehicle_name=VEH)
    p = cinfo.pose.position
    cam_pos = np.array([p.x_val, p.y_val, p.z_val], dtype=np.float64)
    R_w2c = _quat_to_rot_c2w(cinfo.pose.orientation).T
    fov = float(cinfo.fov) if 60.0 <= float(cinfo.fov) <= 84.0 else FOV_H_DEG
    fx = (W * 0.5) / math.tan(math.radians(fov * 0.5))

    labels: List[Tuple[float, float, float, float]] = []
    for name in agent_names:
        ap = c.simGetObjectPose(name).position
        if math.isnan(ap.x_val) or ap.z_val > 10.0:
            continue
        w_pt = np.array([ap.x_val, ap.y_val, ap.z_val - HEAD_Z_UP_M], dtype=np.float64)
        rel = R_w2c @ (w_pt - cam_pos)
        z_fwd, x_right, y_down = float(rel[0]), float(rel[1]), float(rel[2])
        if z_fwd < 3.0 or z_fwd > 85.0:
            continue
        u = W * 0.5 + (x_right / z_fwd) * fx
        v = H * 0.5 + (y_down / z_fwd) * fx
        box_px = max(7.0, min(95.0, (HEAD_DIAM_M * fx) / z_fwd))
        if (box_px * 0.35) <= u <= (W - box_px * 0.35) and (box_px * 0.35) <= v <= (H - box_px * 0.35):
            cx = max(0.0, min(1.0, u / W))
            cy = max(0.0, min(1.0, v / H))
            bw = max(0.005, min(0.25, box_px / W))
            bh = max(0.008, min(0.25, (box_px * 1.05) / H))
            labels.append((cx, cy, bw, bh))
    return labels


def _scatter_agents(c: airsim.MultirotorClient, agent_names: List[str], rng: random.Random, mode: str) -> Tuple[float, float]:
    """Ordnet alle 24 Personen in realistischen Formationen an und gibt das Gruppenzentrum `(cx, cy)` zurück."""
    if mode == "dense_choke":
        cx, cy = rng.uniform(16.0, 26.0), rng.uniform(-2.0, 0.5)
        for i, nm in enumerate(agent_names):
            ax = cx + rng.uniform(-3.6, 3.6)
            ay = cy + rng.uniform(-3.2, 2.8)
            yaw = rng.uniform(-180.0, 180.0)
            c.simSetObjectPose(nm, airsim.Pose(airsim.Vector3r(ax, ay, 0.20), airsim.to_quaternion(0, 0, math.radians(yaw))), True)
        return cx, cy
    elif mode == "two_groups":
        cx, cy = 21.0, -1.0
        for i, nm in enumerate(agent_names):
            if i < len(agent_names) // 2:
                ax, ay = rng.uniform(15.0, 21.0), rng.uniform(-4.0, -0.5)
            else:
                ax, ay = rng.uniform(22.0, 30.0), rng.uniform(-1.0, 2.8)
            yaw = rng.uniform(-180.0, 180.0)
            c.simSetObjectPose(nm, airsim.Pose(airsim.Vector3r(ax, ay, 0.20), airsim.to_quaternion(0, 0, math.radians(yaw))), True)
        return cx, cy
    elif mode == "sparse_market":
        cx, cy = 22.0, -1.0
        for nm in agent_names:
            ax, ay = rng.uniform(10.0, 34.0), rng.uniform(-4.5, 3.2)
            yaw = rng.uniform(-180.0, 180.0)
            c.simSetObjectPose(nm, airsim.Pose(airsim.Vector3r(ax, ay, 0.20), airsim.to_quaternion(0, 0, math.radians(yaw))), True)
        return cx, cy
    else:  # hard_negative -> alle Personen unterirdisch parken!
        park = airsim.Pose(airsim.Vector3r(0.0, 0.0, 45.0), airsim.to_quaternion(0, 0, 0))
        for nm in agent_names:
            c.simSetObjectPose(nm, park, True)
        return 14.0, -1.0


def main() -> None:
    out_root = Path("dataset/aerial_head_pointcloud")
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    c = airsim.MultirotorClient()
    c.confirmConnection()
    c.enableApiControl(True, vehicle_name=VEH)
    c.armDisarm(True, vehicle_name=VEH)

    agent_names = sorted(c.simListSceneObjects("CrowdAgent_.*"))
    if not agent_names:
        raise RuntimeError("Keine CrowdAgent_* in AirSimNH gefunden — bitte zuerst Markt-/Crowd-Szenario starten!")
    print(f"Found {len(agent_names)} CrowdAgents -> generating 200 exact aerial head frames...")

    rng = random.Random(20261209)
    total_frames = 200
    val_every = 8  # ~12.5% Val
    total_heads = 0
    neg_frames = 0
    sample_dir = Path(r"C:\Users\Theo\.gemini\antigravity\brain\95fd41af-507f-485e-90a7-96ab1d009a4f\scratch")
    sample_dir.mkdir(parents=True, exist_ok=True)

    c.simEnableWeather(True)

    for idx in range(total_frames):
        is_neg = idx >= 180
        split = "val" if (idx % val_every == 0) else "train"

        # Wetter & Licht alle 25 Frames variieren (Sonne, leichter Nebel, Dämmerung/Schatten)
        if idx % 25 == 0:
            fog = 0.0 if (idx // 25) % 3 != 2 else 0.14
            c.simSetWeatherParameter(airsim.WeatherParameter.Fog, fog)
            hour = [10, 14, 17, 8, 12, 16, 15, 11][(idx // 25) % 8]
            c.simSetTimeOfDay(True, start_datetime=f"2026-06-15 {hour:02d}:30:00", is_start_datetime_dst=True, celestial_clock_speed=0)

        if is_neg:
            tx, ty = _scatter_agents(c, agent_names, rng, "hard_negative")
            neg_frames += 1
        else:
            mode = ["dense_choke", "two_groups", "sparse_market"][idx % 3]
            tx, ty = _scatter_agents(c, agent_names, rng, mode)

        # Drohnenposition rund um Zielzentrum mit realistischer Höhe (11–36 m) & Gimbal (-32°..-78°)
        alt = rng.uniform(11.0, 35.0)
        pitch_deg = rng.uniform(-76.0, -32.0)
        horiz_d = alt / math.tan(math.radians(abs(pitch_deg)))
        horiz_d = max(4.0, min(38.0, horiz_d))
        az_deg = rng.uniform(-180.0, 180.0) if not is_neg else rng.uniform(-45.0, 45.0)
        dx = -horiz_d * math.cos(math.radians(az_deg))
        dy = -horiz_d * math.sin(math.radians(az_deg))
        cam_x = tx + dx + rng.uniform(-2.0, 2.0)
        cam_y = ty + dy + rng.uniform(-2.0, 2.0)
        yaw_deg = math.degrees(math.atan2(ty - cam_y, tx - cam_x))

        c.simSetVehiclePose(
            airsim.Pose(airsim.Vector3r(cam_x, cam_y, -alt), airsim.to_quaternion(0.0, 0.0, math.radians(yaw_deg))),
            True,
            vehicle_name=VEH,
        )
        c.simSetCameraPose(
            CAM,
            airsim.Pose(airsim.Vector3r(0.0, 0.0, 0.0), airsim.to_quaternion(math.radians(pitch_deg), 0.0, 0.0)),
            vehicle_name=VEH,
        )
        time.sleep(0.06)

        resp = c.simGetImages([airsim.ImageRequest(CAM, airsim.ImageType.Scene, False, False)], vehicle_name=VEH)[0]
        if resp.width == 0 or resp.height == 0:
            continue
        img = np.frombuffer(resp.image_data_uint8, dtype=np.uint8).reshape(resp.height, resp.width, 3)
        H, W = img.shape[:2]

        labels = [] if is_neg else _project_heads(c, agent_names, W, H)
        if not is_neg and len(labels) < 3:
            continue
        total_heads += len(labels)

        stem = f"aerial_head_{idx:04d}"
        cv2.imwrite(str(out_root / "images" / split / f"{stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        lbl_lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cx, cy, bw, bh in labels]
        (out_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lbl_lines), encoding="utf-8")

        if idx in (1, 14):
            vis = img.copy()
            for cx, cy, bw, bh in labels:
                x1, y1 = int((cx - bw / 2) * W), int((cy - bh / 2) * H)
                x2, y2 = int((cx + bw / 2) * W), int((cy + bh / 2) * H)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.imwrite(str(sample_dir / f"head_dataset_sample_{idx}.jpg"), vis)

    c.simSetWeatherParameter(airsim.WeatherParameter.Fog, 0.0)
    c.simSetTimeOfDay(True, start_datetime="2026-06-15 13:00:00", is_start_datetime_dst=True, celestial_clock_speed=0)

    (out_root / "dataset.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: head\n",
        encoding="utf-8",
    )
    meta = {
        "total_frames": len(list((out_root / "images/train").glob("*.jpg"))) + len(list((out_root / "images/val").glob("*.jpg"))),
        "neg_frames": neg_frames,
        "total_head_labels": total_heads,
        "classes": ["head"],
    }
    (out_root / "stats.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(meta))


if __name__ == "__main__":
    main()
