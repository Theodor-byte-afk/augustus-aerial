#!/usr/bin/env python3
"""
Augustus Aerial – synthetischer Datengenerator für AirSim / Colosseum
=====================================================================

Fliegt die Drohne per Teleport an zufällige Positionen (Höhe, Yaw, Gimbal-Neigung,
Tageszeit, Wetter) und speichert pro Bild automatisch:

  det/images|labels/{train,val}   YOLO-Boxen         (Klassenschema wie augustus_crowd_train.py)
  seg/images|labels/{train,val}   YOLO-Segmentierung (Polygone, für das -seg-Modell)
  pointclouds/*.ply               gelabelte 3D-Punktwolke aus der Tiefenkamera (Welt-NED)
  lidar/*.ply                     optional: LiDAR-Punkte mit Segmentierungs-ID
  meta.jsonl                      Pose, Intrinsik, Wetter, Uhrzeit, Objektzahlen je Bild

Voraussetzungen auf dem Windows-PC:
  pip install airsim msgpack-rpc-python numpy opencv-python
  AirSim/Colosseum-Umgebung läuft, settings.json siehe SETTINGS unten.

Aufruf:
  python augustus_simdata.py --out D:/augustus_sim --frames 5000 --radius 150
  python augustus_simdata.py --list-objects          # Meshnamen der Umgebung anzeigen
  python augustus_simdata.py --selftest              # ohne AirSim, mit Attrappe

Labels kommen aus der Segmentierungskamera: jedes Zielobjekt bekommt eine eigene
Objekt-ID, daraus werden Boxen und Polygone exakt berechnet, ohne Handarbeit.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CLASSES = ["person", "bicycle", "car", "van", "truck", "bus", "motorcycle", "head"]

# Meshnamen-Muster je Klasse (Regex, Groß/Klein egal). Per --classmap JSON überschreibbar.
DEFAULT_CLASSMAP = {
    "person": r"(person|pedestrian|human|character|metahuman|npc|crowd|walker|bp_ped)",
    "bicycle": r"(bicycle|bike(?!r))",
    "car": r"(car|sedan|suv|hatchback|vehicle_car|bp_car)",
    "van": r"(van|minibus|transporter)",
    "truck": r"(truck|lorry|lkw)",
    "bus": r"(^bus|_bus|bus_)",
    "motorcycle": r"(motorcycle|motorbike|scooter)",
}

SETTINGS = r"""
settings.json (Dokumente\AirSim\settings.json) – mindestens:
{
  "SettingsVersion": 1.2,
  "SimMode": "Multirotor",
  "CameraDefaults": {
    "CaptureSettings": [
      {"ImageType": 0, "Width": 1280, "Height": 720, "FOV_Degrees": 90},
      {"ImageType": 1, "Width": 1280, "Height": 720, "FOV_Degrees": 90},
      {"ImageType": 5, "Width": 1280, "Height": 720, "FOV_Degrees": 90}
    ]
  },
  "Vehicles": {"Drone1": {"VehicleType": "SimpleFlight",
    "Sensors": {"Lidar1": {"SensorType": 6, "Enabled": true, "NumberOfChannels": 32,
      "Range": 120, "PointsPerSecond": 200000, "RotationsPerSecond": 10,
      "VerticalFOVUpper": -15, "VerticalFOVLower": -90, "DataFrame": "VehicleInertialFrame"}}}}
}
(LiDAR nur nötig mit --lidar Lidar1; alle drei Bildtypen müssen dieselbe Auflösung haben.)
"""

WEATHER = ["clear", "fog", "rain", "snow", "dust"]


# --------------------------------------------------------------------------- #
# Segmentierungs-Palette (ID -> RGB), aus AirSim docs/seg_rgbs.txt
# --------------------------------------------------------------------------- #
def load_palette(path: Path) -> np.ndarray:
    pal = np.zeros((256, 3), np.uint8)
    for line in path.read_text().splitlines():
        m = re.match(r"\s*(\d+)\s+\[(\d+),\s*(\d+),\s*(\d+)\]", line)
        if m:
            i, r, g, b = map(int, m.groups())
            pal[i] = (r, g, b)
    return pal


class SegDecoder:
    """Farbbild der Segmentierungskamera -> ID-Bild. Erkennt RGB/BGR-Reihenfolge selbst."""

    def __init__(self, palette: np.ndarray, used_ids: list[int]):
        self.lut = {}
        for i in range(256):
            r, g, b = (int(v) for v in palette[i])
            key = (r << 16) | (g << 8) | b
            self.lut.setdefault(key, i)
        self.used = set(used_ids)
        self.order = None  # "rgb" | "bgr"

    def _decode(self, img: np.ndarray) -> np.ndarray:
        packed = (img[..., 0].astype(np.uint32) << 16) | (img[..., 1].astype(np.uint32) << 8) | img[..., 2]
        uniq, inv = np.unique(packed.ravel(), return_inverse=True)
        ids = np.array([self.lut.get(int(k), 0) for k in uniq], np.uint8)
        return ids[inv].reshape(packed.shape)

    def __call__(self, img3: np.ndarray) -> np.ndarray:
        if self.order is None:
            best = None
            for order, im in (("rgb", img3), ("bgr", img3[..., ::-1])):
                ids = self._decode(np.ascontiguousarray(im))
                hits = int(np.isin(ids, list(self.used)).sum()) if self.used else 0
                if best is None or hits > best[0]:
                    best = (hits, order, ids)
            if best[0] > 0:
                self.order = best[1]
            return best[2]
        im = img3 if self.order == "rgb" else img3[..., ::-1]
        return self._decode(np.ascontiguousarray(im))


# --------------------------------------------------------------------------- #
# Objekt-IDs verteilen
# --------------------------------------------------------------------------- #
@dataclass
class IdMap:
    id_to_class: dict[int, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)


def assign_ids(client, classmap: dict[str, str], verbose=True) -> IdMap:
    """Alles auf ID 0 (Hintergrund), Zielobjekte bekommen IDs 1..254 in festen Bereichen je Klasse."""
    client.simSetSegmentationObjectID(r"[\w]*", 0, True)
    names = client.simListSceneObjects(".*")
    per_class: dict[str, list[str]] = {c: [] for c in classmap}
    for n in names:
        for c, pat in classmap.items():
            if re.search(pat, n, re.IGNORECASE):
                per_class[c].append(n)
                break
    present = {c: v for c, v in per_class.items() if v}
    idm = IdMap(counts={c: len(v) for c, v in per_class.items()})
    if not present:
        print("[ids] WARNUNG: keine Zielobjekte gefunden – mit --list-objects Namen prüfen, --classmap anpassen")
        return idm
    total = sum(len(v) for v in present.values())
    budget = 246
    # Bereiche proportional zur Anzahl, mindestens 1 je Klasse
    alloc = {c: max(1, int(budget * len(v) / total)) for c, v in present.items()}
    while sum(alloc.values()) > budget:
        c = max(alloc, key=alloc.get)
        alloc[c] -= 1
    nxt = 1
    for c, meshes in present.items():
        ids = list(range(nxt, nxt + alloc[c]))
        nxt += alloc[c]
        any_ok = False
        for k, mesh in enumerate(meshes):
            oid = ids[k % len(ids)]  # bei Überlauf teilen sich Objekte eine ID -> Trennung per Zusammenhangskomponenten
            if client.simSetSegmentationObjectID(re.escape(mesh), oid, True):
                any_ok = True
        # Fallback für AirSim settings.json mit MeshNamingMethod="StaticMeshName":
        # Wenn Actor-Namen (z.B. CrowdAgent_00) nicht direkt matchen, das Klassen-Regex auf StaticMesh-Namen anwenden!
        if not any_ok and ids:
            client.simSetSegmentationObjectID(f".*{classmap[c]}.*", ids[0], True)
        for oid in ids:
            idm.id_to_class[oid] = CLASSES.index(c)
    # Zusätzlich: Klassen aus classmap, die nur als StaticMesh (nicht als Actor-Name) vorkommen, per Mesh-Regex registrieren
    for c, pat in classmap.items():
        if c not in present and pat and pat != "(^$)" and nxt <= 254:
            if client.simSetSegmentationObjectID(f".*{pat}.*", nxt, True):
                idm.id_to_class[nxt] = CLASSES.index(c)
                idm.counts[c] = max(1, idm.counts.get(c, 0))
                nxt += 1
    if verbose:
        print("[ids] Objekte je Klasse:", {c: len(v) for c, v in present.items()}, "| IDs:", alloc)
    return idm


# --------------------------------------------------------------------------- #
# Labels aus dem ID-Bild
# --------------------------------------------------------------------------- #
def labels_from_ids(id_img: np.ndarray, idm: IdMap, min_px: int = 12):
    import cv2

    H, W = id_img.shape
    det, seg, n_per_class = [], [], [0] * len(CLASSES)
    for oid in np.unique(id_img):
        oid = int(oid)
        if oid == 0 or oid not in idm.id_to_class:
            continue
        cls = idm.id_to_class[oid]
        mask = (id_img == oid).astype(np.uint8)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area < min_px or w < 2 or h < 2:
                continue
            det.append(f"{cls} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
            comp = (cc == k).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                c = max(contours, key=cv2.contourArea)
                c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
                if len(c) >= 3:
                    seg.append(f"{cls} " + " ".join(f"{px / W:.6f} {py / H:.6f}" for px, py in c))
            n_per_class[cls] += 1
    return det, seg, n_per_class


# --------------------------------------------------------------------------- #
# Punktwolke aus Tiefenbild
# --------------------------------------------------------------------------- #
def quat_to_rot(w, x, y, z) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def depth_to_points(depth, rgb, id_img, idm: IdMap, fov_deg, cam_pos, cam_q, stride=2, max_d=200.0):
    """DepthPlanar (Meter entlang Blickachse) -> Weltpunkte in NED + Farbe + Klasse + Instanz-ID."""
    H, W = depth.shape
    f = (W / 2) / math.tan(math.radians(fov_deg) / 2)
    cx, cy = W / 2, H / 2
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    d = depth[::stride, ::stride]
    ok = np.isfinite(d) & (d > 0.1) & (d < max_d)
    d, u, v = d[ok], u[ok], v[ok]
    # AirSim-Kamerakoordinaten: x vorwärts, y rechts, z unten
    pc = np.stack([d, (u - cx) * d / f, (v - cy) * d / f], 1)
    R = quat_to_rot(*cam_q)
    pw = pc @ R.T + np.asarray(cam_pos)
    cols = rgb[::stride, ::stride][ok]
    ids = id_img[::stride, ::stride][ok]
    lut = np.zeros(256, np.uint8)
    for oid, cls in idm.id_to_class.items():
        lut[oid] = cls + 1  # 0 = Hintergrund
    return pw.astype(np.float32), cols.astype(np.uint8), lut[ids], ids.astype(np.uint16)


def write_ply(path: Path, xyz, rgb=None, label=None, inst=None):
    n = len(xyz)
    props = ["property float x", "property float y", "property float z"]
    dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if rgb is not None:
        props += ["property uchar red", "property uchar green", "property uchar blue"]
        dt += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if label is not None:
        props.append("property uchar label")
        dt.append(("label", "u1"))
    if inst is not None:
        props.append("property ushort instance")
        dt.append(("instance", "<u2"))
    arr = np.empty(n, dtype=dt)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is not None:
        arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    if label is not None:
        arr["label"] = label
    if inst is not None:
        arr["instance"] = inst
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + "\n".join(props) + "\nend_header\n"
    with open(path, "wb") as fh:
        fh.write(header.encode())
        fh.write(arr.tobytes())


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #
class Generator:
    def __init__(self, client, airsim_mod, args):
        self.c, self.A, self.a = client, airsim_mod, args
        self.out = Path(args.out)
        self.rng = random.Random(args.seed)
        classmap = DEFAULT_CLASSMAP | (json.loads(Path(args.classmap).read_text()) if args.classmap else {})
        self.idm = assign_ids(client, classmap)
        self.dec = SegDecoder(load_palette(Path(args.palette)), list(self.idm.id_to_class))
        home = client.simGetVehiclePose(args.vehicle)
        self.home = (home.position.x_val, home.position.y_val)
        for sub in ("det/images", "det/labels", "seg/images", "seg/labels"):
            for sp in ("train", "val"):
                (self.out / sub / sp).mkdir(parents=True, exist_ok=True)
        (self.out / "pointclouds").mkdir(exist_ok=True)
        if args.lidar:
            (self.out / "lidar").mkdir(exist_ok=True)
        self._write_yaml()

    def _write_yaml(self):
        names = "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
        for t in ("det", "seg"):
            (self.out / t / f"augustus_sim_{t}.yaml").write_text(
                f"path: {(self.out / t).resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}")

    def _randomize_env(self, k):
        A, a = self.A, self.a
        if k % a.env_every:
            return None
        hour = self.rng.choice(a.hours)
        self.c.simSetTimeOfDay(True, start_datetime=f"2026-12-09 {hour:02d}:{self.rng.randint(0, 59):02d}:00",
                               celestial_clock_speed=0, update_interval_secs=1)
        w = self.rng.choices(WEATHER, weights=[5, 2, 1, 1, 1])[0]
        self.c.simEnableWeather(True)
        for p in (A.WeatherParameter.Fog, A.WeatherParameter.Rain, A.WeatherParameter.Snow, A.WeatherParameter.Dust):
            self.c.simSetWeatherParameter(p, 0.0)
        strength = round(self.rng.uniform(0.1, 0.5), 2)
        if w != "clear":
            self.c.simSetWeatherParameter(getattr(A.WeatherParameter, w.capitalize()), strength)
        self.env = {"hour": hour, "weather": w, "strength": strength if w != "clear" else 0}
        return self.env

    def _place(self):
        A, a, r = self.A, self.a, self.rng
        ang, rad = r.uniform(0, 2 * math.pi), a.radius * math.sqrt(r.random())
        x, y = self.home[0] + rad * math.cos(ang), self.home[1] + rad * math.sin(ang)
        alt = r.uniform(*a.alt)
        if getattr(a, "focus_center", False) and rad > 1.5:
            # Blick gezielt auf die Event-/Menschenmengen-Zone am Home-Punkt mit realistischer Winkelvariation!
            yaw = math.atan2(self.home[1] - y, self.home[0] - x) + math.radians(r.uniform(-22.0, 22.0))
            geo_pitch = -math.degrees(math.atan2(alt, max(2.0, rad)))
            pitch_deg = max(a.pitch[0], min(a.pitch[1], geo_pitch + r.uniform(-10.0, 10.0)))
            pitch = math.radians(pitch_deg)
        else:
            yaw = r.uniform(-math.pi, math.pi)
            pitch = math.radians(r.uniform(*a.pitch))
        self.c.simSetVehiclePose(A.Pose(A.Vector3r(x, y, -alt), A.to_quaternion(0, 0, yaw)), True, a.vehicle)
        self.c.simSetCameraPose(a.camera, A.Pose(A.Vector3r(0, 0, 0), A.to_quaternion(pitch, 0, 0)), a.vehicle)
        time.sleep(a.settle)
        return {"x": x, "y": y, "alt": alt, "yaw_deg": math.degrees(yaw), "pitch_deg": math.degrees(pitch)}

    def _grab(self):
        A, a = self.A, self.a
        req = [A.ImageRequest(a.camera, A.ImageType.Scene, False, False),
               A.ImageRequest(a.camera, A.ImageType.Segmentation, False, False),
               A.ImageRequest(a.camera, A.ImageType.DepthPlanar, True, False)]
        rs = self.c.simGetImages(req, a.vehicle)
        sc, sg, dp = rs
        H, W = sc.height, sc.width
        if not (H and W) or (sg.width, sg.height, dp.width, dp.height) != (W, H, W, H):
            raise RuntimeError("Bildgrößen ungleich – CaptureSettings für Typ 0/1/5 angleichen")

        def u8(r):
            b = np.frombuffer(r.image_data_uint8, np.uint8)
            ch = b.size // (r.width * r.height)
            return b.reshape(r.height, r.width, ch)[..., :3]

        bgr = u8(sc)
        depth = np.asarray(dp.image_data_float, np.float32).reshape(H, W)
        q = dp.camera_orientation
        pos = dp.camera_position
        return bgr, u8(sg), depth, (pos.x_val, pos.y_val, pos.z_val), (q.w_val, q.x_val, q.y_val, q.z_val)

    def run(self):
        import cv2

        a = self.a
        fov = self.c.simGetCameraInfo(a.camera, a.vehicle).fov
        meta = open(self.out / "meta.jsonl", "a", encoding="utf-8")
        saved = empty = 0
        t0 = time.time()
        k = 0
        while saved < a.frames:
            env = self._randomize_env(k) or getattr(self, "env", {})
            k += 1
            pose = self._place()
            bgr, segimg, depth, cpos, cq = self._grab()
            ids = self.dec(segimg)
            det, seg, nper = labels_from_ids(ids, self.idm, a.min_px)
            if not det and self.rng.random() > a.keep_empty:
                empty += 1
                continue
            split = "val" if self.rng.random() < a.val_frac else "train"
            stem = f"sim_{a.tag}_{saved:06d}"
            img_p = self.out / "det/images" / split / f"{stem}.jpg"
            cv2.imwrite(str(img_p), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            seg_img = self.out / "seg/images" / split / f"{stem}.jpg"
            try:
                os.link(img_p, seg_img)
            except OSError:
                shutil.copy2(img_p, seg_img)
            (self.out / "det/labels" / split / f"{stem}.txt").write_text("\n".join(det))
            (self.out / "seg/labels" / split / f"{stem}.txt").write_text("\n".join(seg))
            if a.pc_every and saved % a.pc_every == 0:
                xyz, col, lab, inst = depth_to_points(depth, bgr[..., ::-1], ids, self.idm, fov, cpos, cq,
                                                      a.pc_stride, a.max_depth)
                write_ply(self.out / "pointclouds" / f"{stem}.ply", xyz, col, lab, inst)
            if a.lidar:
                ld = self.c.getLidarData(a.lidar, a.vehicle)
                pts = np.asarray(ld.point_cloud, np.float32)
                if pts.size >= 3:
                    pts = pts[: pts.size // 3 * 3].reshape(-1, 3)
                    sid = np.asarray(ld.segmentation, np.int64)
                    sid = sid if sid.size == len(pts) else np.zeros(len(pts), np.int64)
                    lut = np.zeros(256, np.uint8)
                    for oid, cls in self.idm.id_to_class.items():
                        lut[oid] = cls + 1
                    lab = lut[np.clip(sid, 0, 255)]
                    write_ply(self.out / "lidar" / f"{stem}.ply", pts, None, lab, np.clip(sid, 0, 65535).astype(np.uint16))
            meta.write(json.dumps({"stem": stem, "split": split, **pose, **env, "fov": fov,
                                   "cam_pos": cpos, "cam_q": cq, "counts": dict(zip(CLASSES, nper))}) + "\n")
            saved += 1
            if saved % 50 == 0:
                dt = time.time() - t0
                print(f"[gen] {saved}/{a.frames}  ({saved / dt:.1f} Bilder/s, {empty} leer verworfen)", flush=True)
        meta.close()
        print(f"[gen] fertig: {saved} Bilder in {self.out}")


# --------------------------------------------------------------------------- #
# Attrappe für den Selbsttest
# --------------------------------------------------------------------------- #
class _V:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x_val, self.y_val, self.z_val = x, y, z


class _Q:
    def __init__(self, w=1.0, x=0.0, y=0.0, z=0.0):
        self.w_val, self.x_val, self.y_val, self.z_val = w, x, y, z


class FakeAirsim:
    class ImageType:
        Scene, DepthPlanar, Segmentation = 0, 1, 5

    class WeatherParameter:
        Rain, Snow, Dust, Fog = 0, 2, 6, 7

    class Pose:
        def __init__(self, p, q):
            self.position, self.orientation = p, q

    Vector3r = _V

    @staticmethod
    def to_quaternion(pitch, roll, yaw):
        cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
        return _Q(cy * cp, -sy * sp, cy * sp, sy * cp)

    class ImageRequest:
        def __init__(self, cam, t, f=False, c=True):
            self.t = t


class FakeClient:
    W, H = 320, 240

    def __init__(self, palette):
        self.pal = palette
        self.objs = {"Car_01": 0, "car_02": 0, "Pedestrian_A": 0, "Ped_B_crowd": 0, "Tree_1": 0, "Ground": 0}
        self.cam_q = _Q()

    def simSetSegmentationObjectID(self, name, oid, regex=False):
        for n in self.objs:
            if (re.fullmatch(name, n) if regex else n == name):
                self.objs[n] = oid
        return True

    def simListSceneObjects(self, rx=".*"):
        return list(self.objs)

    def simGetVehiclePose(self, v=""):
        return FakeAirsim.Pose(_V(), _Q())

    def simSetVehiclePose(self, pose, ign, v=""):
        self.alt = -pose.position.z_val
        self.pos = pose.position

    def simSetCameraPose(self, cam, pose, v=""):
        # Kamera senkrecht nach unten: Pitch -90°
        self.cam_q = FakeAirsim.to_quaternion(-math.pi / 2, 0, 0)

    def simSetTimeOfDay(self, *a, **k): pass
    def simEnableWeather(self, e): pass
    def simSetWeatherParameter(self, p, v): pass

    def simGetCameraInfo(self, cam, v=""):
        class CI: fov = 90.0
        return CI()

    def simGetImages(self, reqs, v=""):
        W, H = self.W, self.H
        ids = np.zeros((H, W), np.uint8)
        ids[40:90, 30:110] = self.objs["Car_01"]
        ids[150:200, 200:280] = self.objs["car_02"]
        ids[100:112, 150:158] = self.objs["Pedestrian_A"]
        ids[100:112, 170:178] = self.objs["Ped_B_crowd"]
        seg = self.pal[ids][..., ::-1]  # AirSim liefert BGR
        scene = np.full((H, W, 3), 80, np.uint8)
        depth = np.full((H, W), float(self.alt), np.float32)

        class R:
            pass

        out = []
        for img, isf in ((scene, False), (seg, False), (depth, True)):
            r = R()
            r.width, r.height = W, H
            r.camera_position = _V(self.pos.x_val, self.pos.y_val, self.pos.z_val)
            r.camera_orientation = self.cam_q
            if isf:
                r.image_data_float = img.ravel().tolist()
            else:
                r.image_data_uint8 = img.tobytes()
            out.append(r)
        return out


def selftest(args):
    tmp = Path("simdata_selftest")
    shutil.rmtree(tmp, ignore_errors=True)
    args.out, args.frames, args.settle, args.lidar = str(tmp), 6, 0.0, None
    pal = load_palette(Path(args.palette))
    g = Generator(FakeClient(pal), FakeAirsim, args)
    assert len(set(g.idm.id_to_class.values())) == 2, g.idm.id_to_class
    g.run()
    imgs = sorted((tmp / "det/images").rglob("*.jpg"))
    assert len(imgs) == 6, imgs
    lbl = (tmp / "det/labels" / imgs[0].parent.name / (imgs[0].stem + ".txt")).read_text().split("\n")
    cls = sorted(l.split()[0] for l in lbl)
    assert cls == ["0", "0", "2", "2"], lbl
    seg = (tmp / "seg/labels" / imgs[0].parent.name / (imgs[0].stem + ".txt")).read_text().split("\n")
    assert len(seg) == 4 and all(len(s.split()) >= 7 for s in seg), seg
    assert g.dec.order == "bgr"
    ply = next((tmp / "pointclouds").glob("*.ply")).read_bytes()
    hdr, body = ply.split(b"end_header\n", 1)
    n = int(re.search(rb"element vertex (\d+)", hdr).group(1))
    rec = np.frombuffer(body, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"),
                                     ("b", "u1"), ("label", "u1"), ("inst", "<u2")])
    assert len(rec) == n
    meta = [json.loads(l) for l in (tmp / "meta.jsonl").read_text().splitlines()]
    m0 = meta[0]
    # Kamera schaut senkrecht nach unten -> Punkte liegen auf dem Boden (z ≈ 0 in NED)
    assert abs(float(np.median(rec["z"]))) < 0.05, float(np.median(rec["z"]))
    assert set(np.unique(rec["label"])) <= {0, 1, 3}, np.unique(rec["label"])
    print(f"[selftest] OK: {len(imgs)} Bilder, Labels {cls}, Punktwolke {n} Punkte, Boden z≈{np.median(rec['z']):.3f},"
          f" Höhe {m0['alt']:.1f} m")


# --------------------------------------------------------------------------- #
def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__ + SETTINGS, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="augustus_sim")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--radius", type=float, default=150.0, help="Radius um den Startpunkt in m")
    ap.add_argument("--alt", type=float, nargs=2, default=[15, 80], help="Flughöhe min max in m")
    ap.add_argument("--pitch", type=float, nargs=2, default=[-90, -35], help="Gimbal-Neigung min max in Grad")
    ap.add_argument("--hours", type=int, nargs="+", default=[8, 11, 14, 16, 17, 19, 21, 23])
    ap.add_argument("--env-every", type=int, default=25, help="Tageszeit/Wetter alle N Bilder neu würfeln")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--keep-empty", type=float, default=0.05, help="Anteil leerer Bilder, die behalten werden")
    ap.add_argument("--min-px", type=int, default=12, help="kleinste Objektfläche in Pixeln")
    ap.add_argument("--pc-every", type=int, default=5, help="Punktwolke jedes N-te Bild (0 = aus)")
    ap.add_argument("--pc-stride", type=int, default=2)
    ap.add_argument("--max-depth", type=float, default=200.0)
    ap.add_argument("--lidar", default=None, help="LiDAR-Name aus settings.json, z. B. Lidar1")
    ap.add_argument("--camera", default="0")
    ap.add_argument("--vehicle", default="")
    ap.add_argument("--settle", type=float, default=0.25, help="Wartezeit nach Teleport in s")
    ap.add_argument("--classmap", default=None, help="JSON {klasse: regex} zum Überschreiben")
    ap.add_argument("--palette", default=str(here / "seg_rgbs.txt"))
    ap.add_argument("--tag", default=time.strftime("%m%d%H%M"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list-objects", action="store_true")
    ap.add_argument("--focus-center", action="store_true", help="Kamera auf Event-/Menschenmengen-Zentrum ausrichten")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)

    if a.selftest:
        return selftest(a)
    import airsim

    client = airsim.MultirotorClient()
    client.confirmConnection()
    if a.list_objects:
        names = client.simListSceneObjects(".*")
        for n in sorted(names):
            print(n)
        print(f"\n{len(names)} Objekte. Muster je Klasse per --classmap anpassen.")
        return
    client.enableApiControl(True, a.vehicle)
    try:
        Generator(client, airsim, a).run()
    finally:
        client.simEnableWeather(False)


if __name__ == "__main__":
    main()
