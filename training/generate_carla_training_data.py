#!/usr/bin/env python3
"""
CARLA 0.9.16 Unreal-Engine Trainingsdaten-Generator (`training/generate_carla_training_data.py`)
================================================================================================
Erzeugt fotorealistisches, pixelgenau gelabeltes Luftbild-Trainingsmaterial direkt aus CARLA's
Unreal-Engine-Städten (`Town10HD`, `Town03`, `Town05`) mit 80–120 echten animierten Fußgängern,
KI-Verkehr und wechselnden Wetter-/Nacht-Bedingungen!

Erzeugt in einem Durchlauf ZWEI sofort trainierbare Datensätze:
1. `dataset/carla_ue_8class/`  -> Unsere 8 Augustus-Klassen:
   `0:person, 1:bicycle, 2:car, 3:van, 4:truck, 5:bus, 6:motorcycle, 7:head`
   (100 % kompatibel mit `training/augustus_crowd_train.py`!)
2. `dataset/carla_ue_heads/`   -> 1-Klassen-Spezialdatensatz (`0:head`) + native `480×480`-Kacheln
   für unser 2. Kopf-YOLO (`yolo11n_head_480.onnx`)!

Verdeckungs-Check (nur offline beim Datensatz-Generieren!):
- Nutzt kurzzeitig eine synchronisierte CARLA-Depth-Kamera, um zu prüfen, ob ein Fußgänger oder
  Fahrzeug tatsächlich sichtbar ist (hinter Häusern/Bäumen verdeckte Akteure erhalten KEIN Label!).
- Im Live-Flug (`carla_bridge.py`) bleibt 100 % Mavic-Pro-Parität (rein 2D-RGB, kein LiDAR/Depth!).

Aufruf:
  python training/generate_carla_training_data.py --frames 200 --walkers 95 --vehicles 28
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import carla  # type: ignore
except Exception as exc:
    raise SystemExit(f"carla Python-Paket fehlt (bitte `pip install carla==0.9.16`): {exc}")

CLASSES_8 = ["person", "bicycle", "car", "van", "truck", "bus", "motorcycle", "head"]
FOV_H_DEG = 78.8  # Exakter DJI Mavic Pro FOV!
IMG_W = 1280
IMG_H = 720
TILE_SZ = 480


def _classify_carla_vehicle(type_id: str, bp_tags: str = "") -> int:
    """Mappt CARLA Blueprint-IDs exakt auf unsere 8 Klassen (1=bicycle, 2=car, 3=van, 4=truck, 5=bus, 6=motorcycle)."""
    tid = f"{type_id} {bp_tags}".lower()
    if any(k in tid for k in ("diamondback", "gazelle", "bh.crossbike", "bicycle", "bike")):
        return 1
    if any(k in tid for k in ("harley", "kawasaki", "yamaha", "vespa", "motorcycle")):
        return 6
    if any(k in tid for k in ("fusorosa", "bus", "mitsubishi.fusorosa")):
        return 5
    if any(k in tid for k in ("carlacola", "firetruck", "truck", "cybertruck", "european_hgv")):
        return 4
    if any(k in tid for k in ("ambulance", "mercedes.sprinter", "volkswagen.t2", "van")):
        return 3
    return 2  # car


def _build_projection_matrix(w: int, h: int, fov_deg: float) -> np.ndarray:
    focal = w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    K = np.identity(3, dtype=np.float64)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = w / 2.0
    K[1, 2] = h / 2.0
    return K


def _project_world_point(
    loc: Any,
    world_2_cam: np.ndarray,
    K: np.ndarray,
) -> Optional[Tuple[float, float, float]]:
    """Projiziert einen CARLA-Weltpunkt (UE4: +X fwd, +Y right, +Z up) ins Kamerabild `(u, v, depth_m)`."""
    pt = np.array([loc.x, loc.y, loc.z, 1.0], dtype=np.float64)
    c_pt = world_2_cam @ pt
    # CARLA Kamera-Frame (+X vor, +Y rechts, +Z hoch) -> Standard-Optik (+X rechts, +Y unten, +Z vor)
    z_fwd = float(c_pt[0])
    if z_fwd <= 1.5:
        return None
    x_right = float(c_pt[1])
    y_down = float(-c_pt[2])
    img_pt = K @ np.array([x_right, y_down, z_fwd], dtype=np.float64)
    u = float(img_pt[0] / img_pt[2])
    v = float(img_pt[1] / img_pt[2])
    return u, v, z_fwd


def _decode_carla_depth_m(depth_img: Any) -> np.ndarray:
    """Dekodiert CARLA-Depth-BGRA zu exakter metrischer Tiefenkarte in Metern (0..1000 m)."""
    bgra = np.frombuffer(depth_img.raw_data, dtype=np.uint8).reshape((depth_img.height, depth_img.width, 4)).astype(np.float32)
    # CARLA Formel: normalized = (R + G*256 + B*256*256) / (256^3 - 1) * 1000.0
    b, g, r = bgra[:, :, 0], bgra[:, :, 1], bgra[:, :, 2]
    norm = (r + g * 256.0 + b * 65536.0) / 16777215.0
    return norm * 1000.0


def _is_visible_in_depth(u: float, v: float, expected_d: float, depth_m: Optional[np.ndarray], tol_m: float = 2.6) -> bool:
    if depth_m is None:
        return True
    H, W = depth_m.shape[:2]
    ix = max(1, min(W - 2, int(round(u))))
    iy = max(1, min(H - 2, int(round(v))))
    patch = depth_m[iy - 1 : iy + 2, ix - 1 : ix + 2]
    d_min = float(np.min(patch))
    # Wenn ein Gebäude/Baum deutlich näher vor dem Akteur steht -> verdeckt!
    return d_min >= (expected_d - tol_m)


def _weather_presets() -> List[Tuple[str, Any]]:
    return [
        ("noon", carla.WeatherParameters.ClearNoon),
        ("afternoon", carla.WeatherParameters.SoftRainSunset),
        ("overcast", carla.WeatherParameters.CloudyNoon),
        ("rain", carla.WeatherParameters.MidRainyNoon),
        (
            "night",
            carla.WeatherParameters(
                cloudiness=65.0,
                precipitation=15.0,
                sun_altitude_angle=-14.0,
                fog_density=12.0,
                wetness=50.0,
            ),
        ),
        (
            "dusk_fog",
            carla.WeatherParameters(
                cloudiness=50.0,
                sun_altitude_angle=8.0,
                fog_density=25.0,
            ),
        ),
    ]


def generate_dataset(
    host: str = "127.0.0.1",
    port: int = 2000,
    n_frames: int = 200,
    n_walkers: int = 95,
    n_vehicles: int = 28,
    map_name: Optional[str] = None,
    out_8class: str = "dataset/carla_ue_8class",
    out_heads: str = "dataset/carla_ue_heads",
    out_tiles: str = "dataset/carla_ue_heads_tiles480",
) -> Dict[str, Any]:
    r8 = Path(out_8class)
    rh = Path(out_heads)
    rt = Path(out_tiles)
    for root in (r8, rh, rt):
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            (root / sub).mkdir(parents=True, exist_ok=True)

    client = carla.Client(host, port)
    client.set_timeout(20.0)
    world = client.load_world(map_name) if map_name else client.get_world()
    orig_settings = world.get_settings()

    # Synchroner Modus für 100 % zeitgleiche RGB + Depth + 3D-Pose (Null Bewegungs-Versatz!)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    spawned_actors: List[Any] = []
    spawned_ctrls: List[Any] = []
    rgb_cam = None
    depth_cam = None

    try:
        bp_lib = world.get_blueprint_library()
        carla_map = world.get_map()
        sps = carla_map.get_spawn_points()
        rng = random.Random(20261209)
        rng.shuffle(sps)

        # 1) KI-Fahrzeuge spawnen
        tm = client.get_trafficmanager(8000)
        tm.set_synchronous_mode(True)
        veh_bps = bp_lib.filter("vehicle.*")
        vehicles: List[Any] = []
        for sp in sps[: min(len(sps), n_vehicles)]:
            bp = rng.choice(veh_bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
            v = world.try_spawn_actor(bp, sp)
            if v is not None:
                try:
                    v.set_autopilot(True, tm.get_port())
                except Exception:
                    pass
                vehicles.append(v)
                spawned_actors.append(v)

        # 2) 80–120 echte animierte Fußgänger spawnen
        walker_bps = bp_lib.filter("walker.pedestrian.*")
        ctrl_bp = bp_lib.find("controller.ai.walker")
        walkers: List[Any] = []
        attempts = 0
        while len(walkers) < n_walkers and attempts < n_walkers * 6:
            attempts += 1
            loc = world.get_random_location_from_navigation()
            if loc is None:
                continue
            wbp = rng.choice(walker_bps)
            w = world.try_spawn_actor(wbp, carla.Transform(loc, carla.Rotation(yaw=rng.uniform(-180, 180))))
            if w is not None:
                walkers.append(w)
                spawned_actors.append(w)

        world.tick()
        for w in walkers:
            ctrl = world.try_spawn_actor(ctrl_bp, carla.Transform(), attach_to=w)
            if ctrl is not None:
                spawned_ctrls.append(ctrl)
        world.tick()
        world.set_pedestrians_cross_factor(0.30)
        for ctrl in spawned_ctrls:
            ctrl.start()
            dst = world.get_random_location_from_navigation()
            if dst is not None:
                ctrl.go_to_location(dst)
            ctrl.set_max_speed(rng.uniform(1.0, 2.3))

        # 10 Ticks anlaufen lassen, damit Fußgänger natürlich gehen
        for _ in range(10):
            world.tick()

        # 3) Synchronisierte Drohnen-Kameras (RGB + offline Depth für Verdeckungs-Check)
        rgb_bp = bp_lib.find("sensor.camera.rgb")
        rgb_bp.set_attribute("image_size_x", str(IMG_W))
        rgb_bp.set_attribute("image_size_y", str(IMG_H))
        rgb_bp.set_attribute("fov", str(FOV_H_DEG))

        dep_bp = bp_lib.find("sensor.camera.depth")
        dep_bp.set_attribute("image_size_x", str(IMG_W))
        dep_bp.set_attribute("image_size_y", str(IMG_H))
        dep_bp.set_attribute("fov", str(FOV_H_DEG))

        q_rgb: "queue.Queue[Any]" = queue.Queue()
        q_dep: "queue.Queue[Any]" = queue.Queue()
        init_tf = carla.Transform(carla.Location(x=0.0, y=0.0, z=25.0), carla.Rotation(pitch=-45.0))
        rgb_cam = world.spawn_actor(rgb_bp, init_tf)
        depth_cam = world.spawn_actor(dep_bp, init_tf)
        rgb_cam.listen(q_rgb.put)
        depth_cam.listen(q_dep.put)

        K = _build_projection_matrix(IMG_W, IMG_H, FOV_H_DEG)
        weathers = _weather_presets()
        stats = {"frames": 0, "heads": 0, "persons": 0, "vehicles": 0, "tiles": 0, "map": carla_map.name.split("/")[-1]}

        for idx in range(n_frames):
            # Wetter alle 30 Frames wechseln
            if idx % 30 == 0:
                _wname, wparam = weathers[(idx // 30) % len(weathers)]
                world.set_weather(wparam)

            # Szene etwas weiterlaufen lassen
            for _ in range(3):
                world.tick()
                while not q_rgb.empty():
                    q_rgb.get_nowait()
                while not q_dep.empty():
                    q_dep.get_nowait()

            # Zufälligen Fokus-Punkt auf einem Fußgänger oder Fahrzeug wählen (10 % reine Hintergrund-Negatives)
            is_bg_only = (idx % 10 == 9)
            if not is_bg_only and walkers:
                focus = rng.choice(walkers).get_location()
            elif vehicles:
                focus = rng.choice(vehicles).get_location()
            else:
                focus = sps[0].location

            alt = rng.uniform(14.0, 44.0)
            pitch = rng.uniform(-78.0, -34.0)
            horiz = max(5.0, min(42.0, alt / math.tan(math.radians(abs(pitch)))))
            az = rng.uniform(-math.pi, math.pi)
            cam_loc = carla.Location(
                x=focus.x - horiz * math.cos(az) + rng.uniform(-3.0, 3.0),
                y=focus.y - horiz * math.sin(az) + rng.uniform(-3.0, 3.0),
                z=focus.z + alt,
            )
            yaw_deg = math.degrees(math.atan2(focus.y - cam_loc.y, focus.x - cam_loc.x))
            cam_tf = carla.Transform(cam_loc, carla.Rotation(pitch=pitch, yaw=yaw_deg, roll=0.0))
            rgb_cam.set_transform(cam_tf)
            depth_cam.set_transform(cam_tf)

            world.tick()
            rgb_msg = q_rgb.get(timeout=5.0)
            dep_msg = q_dep.get(timeout=5.0)

            bgr = np.frombuffer(rgb_msg.raw_data, dtype=np.uint8).reshape((IMG_H, IMG_W, 4))[:, :, :3].copy()
            depth_m = _decode_carla_depth_m(dep_msg)
            world_2_cam = np.array(rgb_cam.get_transform().get_inverse_matrix(), dtype=np.float64)

            labels_8: List[str] = []
            labels_head: List[str] = []
            head_px_boxes: List[Tuple[float, float, float, float]] = []

            # A) Fußgänger -> `0: person` + `7: head` (in 8-class) & `0: head` (in head-dataset)
            for w in walkers:
                try:
                    bb = w.bounding_box
                    w_tf = w.get_transform()
                    loc = w_tf.location
                except Exception:
                    continue
                if math.hypot(loc.x - cam_loc.x, loc.y - cam_loc.y) > 95.0:
                    continue
                # Kopf-Position: exakt an der Oberkante der 3D-Bounding-Box (-0.16 m)
                head_loc = carla.Location(x=loc.x, y=loc.y, z=loc.z + bb.extent.z - 0.16)
                hp = _project_world_point(head_loc, world_2_cam, K)
                if hp is None:
                    continue
                hu, hv, hd = hp
                if not (4.0 <= hu < IMG_W - 4.0 and 4.0 <= hv < IMG_H - 4.0):
                    continue
                if not _is_visible_in_depth(hu, hv, hd, depth_m, tol_m=2.2):
                    continue

                # 8 Ecken der 3D-Personen-Box projizieren
                verts = bb.get_world_vertices(w_tf)
                us, vs = [], []
                for vt in verts:
                    pr = _project_world_point(vt, world_2_cam, K)
                    if pr is not None:
                        us.append(pr[0])
                        vs.append(pr[1])
                if len(us) >= 4:
                    px1, px2 = max(0.0, min(us)), min(float(IMG_W), max(us))
                    py1, py2 = max(0.0, min(vs)), min(float(IMG_H), max(vs))
                    pbw, pbh = px2 - px1, py2 - py1
                    if pbw >= 5.0 and pbh >= 8.0:
                        labels_8.append(
                            f"0 {(px1 + px2) * 0.5 / IMG_W:.6f} {(py1 + py2) * 0.5 / IMG_H:.6f} {pbw / IMG_W:.6f} {pbh / IMG_H:.6f}"
                        )
                        stats["persons"] += 1

                # Exakte Kopf-Box (~0.38 m Durchmesser projiziert)
                hbox = max(7.0, min(90.0, (0.38 * K[0, 0]) / hd))
                hcx, hcy = hu / IMG_W, hv / IMG_H
                hbw, hbh = min(0.25, hbox / IMG_W), min(0.25, (hbox * 1.05) / IMG_H)
                labels_8.append(f"7 {hcx:.6f} {hcy:.6f} {hbw:.6f} {hbh:.6f}")
                labels_head.append(f"0 {hcx:.6f} {hcy:.6f} {hbw:.6f} {hbh:.6f}")
                head_px_boxes.append((hu, hv, hbox, hbox * 1.05))
                stats["heads"] += 1

            # B) Fahrzeuge -> Klassen 1..6 (bicycle, car, van, truck, bus, motorcycle)
            for v in vehicles:
                try:
                    bb = v.bounding_box
                    v_tf = v.get_transform()
                    loc = v_tf.location
                except Exception:
                    continue
                if math.hypot(loc.x - cam_loc.x, loc.y - cam_loc.y) > 110.0:
                    continue
                cp = _project_world_point(carla.Location(loc.x, loc.y, loc.z + bb.extent.z), world_2_cam, K)
                if cp is None or not (0 <= cp[0] < IMG_W and 0 <= cp[1] < IMG_H):
                    continue
                if not _is_visible_in_depth(cp[0], cp[1], cp[2], depth_m, tol_m=3.5):
                    continue
                verts = bb.get_world_vertices(v_tf)
                us, vs = [], []
                for vt in verts:
                    pr = _project_world_point(vt, world_2_cam, K)
                    if pr is not None:
                        us.append(pr[0])
                        vs.append(pr[1])
                if len(us) >= 4:
                    vx1, vx2 = max(0.0, min(us)), min(float(IMG_W), max(us))
                    vy1, vy2 = max(0.0, min(vs)), min(float(IMG_H), max(vs))
                    vbw, vbh = vx2 - vx1, vy2 - vy1
                    if vbw >= 10.0 and vbh >= 10.0:
                        cls_id = _classify_carla_vehicle(v.type_id)
                        labels_8.append(
                            f"{cls_id} {(vx1 + vx2) * 0.5 / IMG_W:.6f} {(vy1 + vy2) * 0.5 / IMG_H:.6f} {vbw / IMG_W:.6f} {vbh / IMG_H:.6f}"
                        )
                        stats["vehicles"] += 1

            split = "val" if (idx % 8 == 0) else "train"
            stem = f"carla_{stats['map']}_{idx:04d}"

            # 1) 8-Klassen-Frame speichern
            cv2.imwrite(str(r8 / "images" / split / f"{stem}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            (r8 / "labels" / split / f"{stem}.txt").write_text("\n".join(labels_8), encoding="utf-8")

            # 2) 1-Klassen-Head-Frame speichern
            cv2.imwrite(str(rh / "images" / split / f"{stem}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            (rh / "labels" / split / f"{stem}.txt").write_text("\n".join(labels_head), encoding="utf-8")

            # 3) Native 480×480 Kopf-Kachel speichern (direkt für `yolo11n_head_480.onnx`!)
            if head_px_boxes:
                mx = sum(b[0] for b in head_px_boxes) / len(head_px_boxes) + rng.uniform(-50, 50)
                my = sum(b[1] for b in head_px_boxes) / len(head_px_boxes) + rng.uniform(-40, 40)
                tx1 = max(0, min(IMG_W - TILE_SZ, int(mx - TILE_SZ / 2)))
                ty1 = max(0, min(IMG_H - TILE_SZ, int(my - TILE_SZ / 2)))
                tile = bgr[ty1 : ty1 + TILE_SZ, tx1 : tx1 + TILE_SZ]
                t_lines = []
                for hu, hv, hbw, hbh in head_px_boxes:
                    nu, nv = hu - tx1, hv - ty1
                    if 3 <= nu <= TILE_SZ - 3 and 3 <= nv <= TILE_SZ - 3:
                        t_lines.append(f"0 {nu / TILE_SZ:.6f} {nv / TILE_SZ:.6f} {min(0.3, hbw / TILE_SZ):.6f} {min(0.3, hbh / TILE_SZ):.6f}")
                if t_lines:
                    cv2.imwrite(str(rt / "images" / split / f"{stem}_t0.jpg"), tile, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    (rt / "labels" / split / f"{stem}_t0.txt").write_text("\n".join(t_lines), encoding="utf-8")
                    stats["tiles"] += 1
            elif is_bg_only:
                tx1 = rng.randint(0, IMG_W - TILE_SZ)
                ty1 = rng.randint(0, IMG_H - TILE_SZ)
                tile = bgr[ty1 : ty1 + TILE_SZ, tx1 : tx1 + TILE_SZ]
                cv2.imwrite(str(rt / "images" / split / f"{stem}_neg.jpg"), tile, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                (rt / "labels" / split / f"{stem}_neg.txt").write_text("", encoding="utf-8")
                stats["tiles"] += 1

            stats["frames"] += 1
            if (idx + 1) % 25 == 0 or idx == n_frames - 1:
                print(f"[{idx + 1}/{n_frames}] frames={stats['frames']} heads={stats['heads']} persons={stats['persons']} veh={stats['vehicles']} tiles={stats['tiles']}", flush=True)

        # dataset.yaml für alle 3 Ordner schreiben
        (r8 / "dataset.yaml").write_text(
            f"path: {r8.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
            + "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES_8))
            + "\n",
            encoding="utf-8",
        )
        for root in (rh, rt):
            (root / "dataset.yaml").write_text(
                f"path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: head\n",
                encoding="utf-8",
            )
        (r8 / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print("CARLA TRAINING DATA COMPLETE:", json.dumps(stats))
        return stats
    finally:
        for cam in (rgb_cam, depth_cam):
            if cam is not None:
                try:
                    cam.stop()
                    cam.destroy()
                except Exception:
                    pass
        for ctrl in spawned_ctrls:
            try:
                ctrl.stop()
                ctrl.destroy()
            except Exception:
                pass
        for a in spawned_actors:
            try:
                a.destroy()
            except Exception:
                pass
        try:
            world.apply_settings(orig_settings)
        except Exception:
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CARLA 0.9.16 Unreal Training Data Generator (8-Class + 1-Class Heads)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--walkers", type=int, default=95)
    ap.add_argument("--vehicles", type=int, default=28)
    ap.add_argument("--map", default=None, help="Optional: z.B. Town10HD, Town03, Town05")
    args = ap.parse_args()
    generate_dataset(
        host=args.host,
        port=args.port,
        n_frames=args.frames,
        n_walkers=args.walkers,
        n_vehicles=args.vehicles,
        map_name=args.map,
    )
