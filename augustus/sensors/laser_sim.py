"""
Schicht 1 — Physikalischer 3D-Abstandslaser (LRF) & GPS-Simulator (`augustus/sensors/laser_sim.py`)
====================================================================================================
Nutzt die exakten Blender-3D-Maße (`pose`, `home_gps`, `static_blocks` aus `traj_*.json`), um:
  1. Das Kamera-GPS (WGS84 `lat, lon, alt_m`) und alle Welt-Koordinaten exakt zu georeferenzieren.
  2. Per echtem 3D-Raycasting gegen Bodenebene (z=0) und alle 3D-Buden/Gebäude (`static_blocks`)
     5 realistische Abstandslaser-Messpunkte (LRF, ±0,02 m Rauschen) zu berechnen.
  3. Eine korrespondierende relative Tiefenkarte (`depth_map_rel`) bereitzustellen, die vom
     `LaserDepthCalibrator` in Schicht 3 live auf echte Meter geeicht wird (`CALIB:LASER`).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from augustus.contracts import CameraPose, LaserPoint
from camera_model import CameraModel


def enu_to_wgs84(e_m: float, n_m: float, home_lat: float = 51.049329, home_lon: float = 13.738144) -> Tuple[float, float]:
    """Wandelt lokale metrische ENU-Koordinaten (Meter) exakt in WGS84-GPS (`lat`, `lon`) um."""
    lat = home_lat + (float(n_m) / 111320.0)
    cos_lat = max(0.1, math.cos(math.radians(home_lat)))
    lon = home_lon + (float(e_m) / (111320.0 * cos_lat))
    return round(lat, 6), round(lon, 6)


def _ray_aabb_distance(
    origin: Tuple[float, float, float],
    direction: Tuple[float, float, float],
    box_min: Tuple[float, float, float],
    box_max: Tuple[float, float, float],
) -> Optional[float]:
    """Exakter Slab-Test: kürzeste positive Schnittdistanz eines 3D-Strahls mit einem AABB-Quader."""
    tmin = 0.05
    tmax = 250.0
    for i in range(3):
        d = direction[i]
        o = origin[i]
        if abs(d) < 1e-9:
            if o < box_min[i] or o > box_max[i]:
                return None
        else:
            inv_d = 1.0 / d
            t1 = (box_min[i] - o) * inv_d
            t2 = (box_max[i] - o) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    return float(tmin) if tmin > 0.05 else None


class SimulatedWorldSensorRig:
    """
    Simuliert ein vollständig kalibriertes Kamera + GPS + 5-Strahl-Abstandslaser-Rig
    auf Basis der exakten Blender-3D-Weltmaße (`traj_*.json`).
    """

    # 3 reale LRF-Abstandslaser-Strahlen als 3D-Dreieck auf dem Boden der Gasse (nicht auf Budendächern!)
    DEFAULT_BEAMS: List[Tuple[str, float, float]] = [
        ("lrf_nah", 0.50, 0.78),
        ("lrf_links", 0.43, 0.44),
        ("lrf_rechts", 0.57, 0.44),
    ]
    REL_SCALE_FACTOR: float = 1.75  # Unbekannte relative Tiefenskala (wie Depth Anything V2)

    def __init__(
        self,
        pose: CameraPose,
        home_gps: Tuple[float, float] = (51.049329, 13.738144),
        static_blocks: Optional[List[List[Any]]] = None,
        beams: Optional[List[Tuple[str, float, float]]] = None,
        seed: int = 42,
    ) -> None:
        self.pose = pose
        self.home_lat = float(home_gps[0])
        self.home_lon = float(home_gps[1])
        self.static_blocks = list(static_blocks or [])
        self.beams = list(beams) if beams else list(self.DEFAULT_BEAMS)
        self._rng = random.Random(seed)
        self._cam = CameraModel(
            width_px=max(16, int(pose.width_px)),
            height_px=max(16, int(pose.height_px)),
            height_m=max(1.5, float(pose.enu_m[2])),
            pitch_deg=float(pose.pitch_deg),
            fov_h_deg=float(pose.fov_h_deg),
            yaw_deg=float(pose.yaw_deg),
        )
        self._aabbs: List[Tuple[str, Tuple[float, float, float], Tuple[float, float, float]]] = []
        for b in self.static_blocks:
            if len(b) < 8:
                continue
            bid, _kind, e, n, z0, w, l, h = str(b[0]), str(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]), float(b[6]), float(b[7])
            self._aabbs.append((
                bid,
                (e - w * 0.5, n - l * 0.5, z0),
                (e + w * 0.5, n + l * 0.5, z0 + h),
            ))
        self.cam_gps: Tuple[float, float] = enu_to_wgs84(pose.enu_m[0], pose.enu_m[1], self.home_lat, self.home_lon)
        self.depth_map_rel: np.ndarray = self._build_relative_depth_map(dw=96, dh=54)

    @classmethod
    def from_blender_traj(cls, traj_json: Path, width_px: int = 1280, height_px: int = 720) -> Optional["SimulatedWorldSensorRig"]:
        p = Path(traj_json)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        pd = data.get("pose") or {}
        enu = pd.get("enu_m") or [0.0, 0.0, 12.5]
        pose = CameraPose(
            cam_id=str(pd.get("cam_id") or "sim_cam_0"),
            kind="blender_sim_gps_lrf",
            enu_m=(float(enu[0]), float(enu[1]), float(enu[2])),
            yaw_deg=float(pd.get("yaw_deg", 0.0)),
            pitch_deg=float(pd.get("pitch_deg", -32.0)),
            fov_h_deg=float(pd.get("fov_h_deg", 72.0)),
            width_px=width_px,
            height_px=height_px,
        )
        hg = data.get("home_gps") or [51.049329, 13.738144]
        raw_beams = data.get("laser_beams")
        beams = [(str(b[0]), float(b[1]), float(b[2])) for b in raw_beams] if raw_beams else None
        return cls(pose=pose, home_gps=(float(hg[0]), float(hg[1])), static_blocks=data.get("static_blocks") or [], beams=beams)

    def _ray_enu_dir(self, u_norm: float, v_norm: float) -> Tuple[float, float, float]:
        u_px = float(np.clip(u_norm, 0.0, 1.0)) * self._cam.width_px
        v_px = float(np.clip(v_norm, 0.0, 1.0)) * self._cam.height_px
        r, f, u = self._cam.ray_components(np.array([u_px]), np.array([v_px]))
        e_d, n_d = self._cam._to_enu(r, f)
        vec = np.array([float(e_d[0]), float(n_d[0]), float(u[0])], dtype=np.float64)
        nrm = float(np.linalg.norm(vec))
        if nrm < 1e-9:
            return (0.0, 1.0, -0.5)
        return (float(vec[0] / nrm), float(vec[1] / nrm), float(vec[2] / nrm))

    def cast_laser(self, u_norm: float, v_norm: float, noise_m: float = 0.02) -> Optional[Dict[str, Any]]:
        """Berechnet exakten 3D-Schnittpunkt eines Abstandslaser-Strahls mit Boden + 3D-Strukturen."""
        ox, oy, oz = self.pose.enu_m
        dx, dy, dz = self._ray_enu_dir(u_norm, v_norm)
        best_t: Optional[float] = None
        hit_target = "boden"

        # 1) Schnitt mit Bodenebene z = 0
        if dz < -1e-4:
            t_g = (0.0 - oz) / dz
            if 1.0 <= t_g <= 180.0:
                best_t = t_g

        # 2) Schnitt mit allen 3D-Buden/Gebäuden
        for bid, bmin, bmax in self._aabbs:
            t_b = _ray_aabb_distance((ox, oy, oz), (dx, dy, dz), bmin, bmax)
            if t_b is not None and (best_t is None or t_b < best_t):
                best_t = t_b
                hit_target = bid

        if best_t is None:
            return None
        meas_d = max(0.8, best_t + (self._rng.uniform(-noise_m, noise_m) if noise_m > 0 else 0.0))
        he, hn, hz = ox + dx * best_t, oy + dy * best_t, max(0.0, oz + dz * best_t)
        hlat, hlon = enu_to_wgs84(he, hn, self.home_lat, self.home_lon)
        return {
            "u_norm": round(float(u_norm), 4),
            "v_norm": round(float(v_norm), 4),
            "distance_m": round(meas_d, 2),
            "true_distance_m": round(best_t, 2),
            "enu_m": [round(he, 2), round(hn, 2), round(hz, 2)],
            "gps": [hlat, hlon],
            "target": hit_target,
        }

    def sample_laser_points(self, noise_m: float = 0.02) -> Tuple[List[LaserPoint], List[Dict[str, Any]]]:
        """Liefert alle 5 Abstandslaser-Messungen als `LaserPoint`-Objekte + Metadaten (inkl. GPS & Ziel)."""
        lpts: List[LaserPoint] = []
        meta: List[Dict[str, Any]] = []
        for sid, u_n, v_n in self.beams:
            hit = self.cast_laser(u_n, v_n, noise_m=noise_m)
            if hit is None:
                continue
            lpts.append(
                LaserPoint(
                    u_norm=hit["u_norm"],
                    v_norm=hit["v_norm"],
                    distance_m=hit["distance_m"],
                    quality=0.98,
                    sensor_id=sid,
                )
            )
            hit["sensor_id"] = sid
            meta.append(hit)
        return lpts, meta

    def _build_relative_depth_map(self, dw: int = 96, dh: int = 54) -> np.ndarray:
        """Berechnet einmalig die relative 3D-Tiefenkarte der Szene (skaliert mit 1/1.75 für echte Laser-Eichung)."""
        dm = np.full((dh, dw), 60.0 / self.REL_SCALE_FACTOR, dtype=np.float32)
        for iy in range(dh):
            v_n = (iy + 0.5) / float(dh)
            for ix in range(dw):
                u_n = (ix + 0.5) / float(dw)
                hit = self.cast_laser(u_n, v_n, noise_m=0.0)
                if hit is not None:
                    dm[iy, ix] = float(hit["true_distance_m"]) / self.REL_SCALE_FACTOR
        return dm

    def gps_summary(self) -> Dict[str, Any]:
        return {
            "home_gps": [self.home_lat, self.home_lon],
            "cam_gps": [self.cam_gps[0], self.cam_gps[1]],
            "cam_alt_m": round(float(self.pose.enu_m[2]), 2),
            "cam_pitch_deg": round(float(self.pose.pitch_deg), 1),
            "cam_yaw_deg": round(float(self.pose.yaw_deg), 1),
            "cam_fov_h_deg": round(float(self.pose.fov_h_deg), 1),
        }
