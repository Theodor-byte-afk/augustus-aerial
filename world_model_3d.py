#!/usr/bin/env python3
"""
Persistentes 3D-Weltmodell (`world_model_3d.py`):
1. **World-Space 3D-ENU Tracking (statt flackerndem 2D-IoU):**
   - Verknüpft neue Erkennungen primär über ihre globale 3D-Position im ENU-System
     (Radius 2,5 m für Autos/Personen/Masten, 5,5 m für Bäume, 10 m für Häuser) mit
     >= 90 s (dauerhafter) Track-Persistenz -> stabile numerische IDs (`#1, #2, ...`),
     kein ID-Springen und kein `NEW_OBJECT`-Dauerfeuer mehr!
2. **False-Motion-Filter (EMA + Deadband + Netto-Verschiebung):**
   - Glättet Tiefe & 3D-Position pro Track per EMA (`alpha = 0.25`).
   - Geschwindigkeiten `< 0.9 m/s` werden hart auf `0.0 m/s` (`stationary`) gesetzt.
   - Status `moving` erst bei `> 2.0 m` kontinuierlicher Netto-Verschiebung über `>= 2.0 s`!
3. **Stationäres 2D-Semantik-Belegungsgitter (0,5 m Rasterzellen):**
   - SegFormer-Flächen (`road_paved`, `open_field`, `vegetation`, `fence_wall`, `water_body`)
     werden sauber ins 0,5m-ENU-Grid eingetragen statt als flackernde Einzel-IDs in den Objekt-Tracker!
4. **Automatischer 3D-Dach-Landepunkt (`roof_landing_enu`):**
   - Leitet aus jeder erkannten `building_wall` + Gebäudetiefe automatisch einen 3D-Dachzielpunkt
     für `fly_over_and_land` ab.
5. **Echte 3D-JSON-Karte (`dataset/world_map_3d.json`):**
   - Speichert Landmarks, 2D-Semantik-Grid, `roof_targets`, Ego-Zonen (`VOR_UNS`, `HINTER_UNS`,
     `LINKS`, `RECHTS`, `UNTER_UNS`) & Flugpfad alle 2 Sekunden atomar auf Festplatte.
"""

import heapq
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SURFACE_CLASSES = {
    "road_paved",
    "dirt_track",
    "open_field",
    "vegetation",
    "water_body",
    "terrain_anomaly",
    "fence_wall",
    "building_roof",
}

# 2.5D UGV-Befahrbarkeitskosten pro 0.5m-Zelle (999.0 = strikt blockiert für Boden-UGV!)
UGV_SURFACE_COSTS: Dict[str, float] = {
    "road_paved": 1.0,
    "dirt_track": 1.6,
    "open_field": 2.2,
    "vegetation": 5.5,
    "terrain_anomaly": 8.0,
    "fence_wall": 999.0,
    "water_body": 999.0,
    "building_wall": 999.0,
    "building_roof": 999.0,
    "tree_single": 999.0,
    "forest_edge": 999.0,
    "power_pole": 999.0,
    "pylon": 999.0,
}

# Footprint-Radius in 0.5m-Rasterzellen für Hindernis-Eintrag ins 2.5D-Grid
OBSTACLE_FOOTPRINT_CELLS: Dict[str, int] = {
    "power_pole": 1,
    "pylon": 2,
    "fence_wall": 1,
    "tree_single": 2,
    "forest_edge": 4,
    "building_wall": 4,
}

DYNAMIC_CLASSES = {
    "person",
    "head",
    "car",
    "van",
    "truck",
    "bus",
    "tractor_machinery",
    "bicycle_motorcycle",
    "bicycle",
    "motorcycle",
    "boat",
    "wildlife_large",
    "wildlife_small",
}

# 3D-ENU Matching-Radius (Meter) für World-Space-Tracking
WORLD_MATCH_RADIUS_M: Dict[str, float] = {
    "person": 2.5,
    "car": 2.5,
    "van": 3.0,
    "truck": 3.8,
    "tractor_machinery": 3.5,
    "bicycle_motorcycle": 2.5,
    "wildlife_large": 2.5,
    "wildlife_small": 2.0,
    "power_pole": 2.5,
    "pylon": 4.0,
    "tree_single": 5.5,
    "forest_edge": 10.0,
    "building_wall": 9.5,
    "building_roof": 9.5,
}

SECTOR_NAMES = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def _bearing_to_sector_idx(deg: float) -> int:
    return int(((deg % 360.0) + 22.5) // 45.0) % 8


def _rel_angle_deg(target_bearing: float, heading_deg: float) -> float:
    return round(((target_bearing - heading_deg + 180.0) % 360.0) - 180.0, 1)


def _classify_ego_zone(rel_deg: float, horiz_d: float, dz_m: float) -> str:
    if horiz_d < 3.2 and dz_m < -1.0:
        return "UNTER_UNS"
    a = abs(rel_deg)
    if a <= 35.0:
        return "VOR_UNS"
    if a >= 145.0:
        return "HINTER_UNS"
    if rel_deg > 0:
        if a <= 75.0:
            return "VORNE_RECHTS"
        if a <= 115.0:
            return "RECHTS"
        return "HINTEN_RECHTS"
    if a <= 75.0:
        return "VORNE_LINKS"
    if a <= 115.0:
        return "LINKS"
    return "HINTEN_LINKS"


class WorldModel3D:
    """3D-ENU World-Space Tracker, False-Motion-Filter, 0.5m-Semantik-Grid & JSON-Umgebungskarte."""

    FOV_H_DEG = 78.8
    EMA_ALPHA = 0.25
    SPEED_DEADBAND_MPS = 0.75        # < 0.75 m/s -> hart stationary (0.0 m/s)
    MIN_NET_DISPLACEMENT_M = 1.4     # > 1.4 m Netto-Verschiebung
    MIN_MOVE_DURATION_S = 1.2        # über mindestens 1.2 s -> erst dann "moving"
    MAX_TRAIL_POINTS = 120           # Bis zu 120 3D-Trajektorienpunkte pro bewegtem Objekt
    LIVE_TRACKS_SAVE_INTERVAL_SEC = 1.0
    TRACK_PERSIST_SEC = 90.0         # mind. 90s Persistenz im ENU-Speicher (statische Objekte dauerhaft!)
    DYNAMIC_EXPIRE_SEC = 90.0        # Dynamische Objekte (person/car/...) laufen nach 90s ohne Sichtung ab
    DYNAMIC_RADAR_MAX_AGE_SEC = 15.0 # Im 360°-Kollisionsradar zählen nur frische dynamische Objekte (<=15s)
    MOVING_STALE_SEC = 5.0           # Nach >5s ohne Sichtung wird motion_state sauber auf stationary gesetzt
    MAX_LANDMARKS = 220
    GRID_RES_M = 0.5                 # 0.5 m Rasterzellen für 2.5D-Semantik- & Höhen-Costmap
    MAX_GRID_CELLS = 12000           # Bis zu 3.000 m² persistente Stadt-/Geländekarte!
    MAX_PATH_POINTS = 600
    SECTOR_DECAY_SEC = 25.0
    AUTOSAVE_INTERVAL_SEC = 2.0

    def __init__(
        self,
        osm_prior: Any = None,
        map_path: str = "dataset/world_map_3d.json",
    ) -> None:
        self.lock = threading.RLock()
        self.osm_prior = osm_prior
        self.map_path = Path(map_path)
        self.map_path.parent.mkdir(parents=True, exist_ok=True)
        self.live_tracks_path = self.map_path.with_name("live_tracks.json")
        self.live_tracks_log_path = self.map_path.with_name("live_tracks_history.jsonl")
        self._last_live_tracks_save_ts: float = 0.0

        self.home_lat: Optional[float] = None
        self.home_lon: Optional[float] = None
        # FIX-3: Nach clear_map()/Sim-Reset erst nach kurzer Wartezeit mit FRISCHEM GPS neu verankern.
        self._home_anchor_not_before: float = 0.0
        self.drone_enu: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.drone_heading_deg: float = 0.0
        self.drone_gimbal_deg: float = 0.0

        # Persistente 3D-ENU-Tracks / Landmarks: numeric id (1, 2, 3...) -> dict
        self._landmarks: Dict[int, Dict[str, Any]] = {}
        self._next_id: int = 1
        # AP3: Genau diese Landmark-ID darf beim Präzisionslanden im Seitenradar übersprungen werden
        self.landing_target_id: Optional[int] = None

        # Stationäres 2D-Semantik-Belegungsgitter (0.5 m Zellen): (gx, gy) -> {label, z_m, hits}
        self._grid: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._grid_version: int = 0
        self._derived_cache: Dict[str, Any] = {
            "version": -1,
            "ts": 0.0,
            "landing_zones": [],
            "frontiers": [],
            "grid_compact": [],
            "mean_u": 1.0,
            "trav_cells": 0,
            "place_graph": None,
        }

        # 3D-Flugpfad in ENU [[e, n, u, hdg], ...]
        self._flight_path: List[List[float]] = []
        self._last_planned_route: Optional[Dict[str, Any]] = None
        self._ghosts_cleared: int = 0
        self._vo_fallback_enu: List[float] = [0.0, 0.0, 0.0]
        self._last_save_ts: float = 0.0

        self._sectors: List[Dict[str, Any]] = [
            {"sector": name, "dist_m": 40.0, "height_m": 0.0, "source": "clear", "updated_ts": 0.0}
            for name in SECTOR_NAMES
        ]
        self.last_relations: Dict[str, Any] = {
            "vertical_clearance_m": None,
            "corridor_width_m": None,
            "nearest_obstacle_m": None,
            "nearest_sector": None,
            "ground_clearance_m": None,
            "drone_enu": [0.0, 0.0, 0.0],
        }

    def attach_osm_prior(self, osm_prior: Any) -> None:
        with self.lock:
            self.osm_prior = osm_prior

    def _new_cell(
        self,
        label: str,
        z_m: float,
        max_obs_z: float,
        ugv_cost: float,
        log_odds: float,
        views: int = 1,
        hits: int = 1,
        pose_sigma_m: float = 1.5,
        last_seen_ts: Optional[float] = None,
        cls_conf: float = 0.78,
    ) -> Dict[str, Any]:
        """MN5: Einheitliches Zell-Schema an EINER Stelle (alle Zellen tragen Alter, cls_p & Sicht-Maske)."""
        return {
            "label": str(label),
            "cls_p": {str(label): float(cls_conf)},
            "z_m": round(float(z_m), 1),
            "max_obs_z": round(float(max_obs_z), 1),
            "ugv_cost": float(ugv_cost),
            "log_odds": round(float(log_odds), 2),
            "views": int(views),
            "last_seen_ts": time.monotonic() if last_seen_ts is None else float(last_seen_ts),
            "pose_sigma_m": float(pose_sigma_m),
            "hits": int(hits),
        }

    def _relabel_cell(
        self,
        cell_dict: Dict[str, Any],
        label: str,
        ugv_cost: float,
        log_odds: float,
        max_obs_z: float,
        hits: int = 1,
        reset_cls_p: bool = False,
    ) -> None:
        """MN5: Sauberes Umklassifizieren inkl. Reset von cls_p bei Geisterbereinigung (kein Zurückkippen!)."""
        cell_dict["label"] = str(label)
        cell_dict["ugv_cost"] = float(ugv_cost)
        cell_dict["log_odds"] = round(float(log_odds), 2)
        cell_dict["max_obs_z"] = round(float(max_obs_z), 1)
        cell_dict["hits"] = int(hits)
        if reset_cls_p:
            cell_dict["cls_p"] = {str(label): 0.78}

    def mapped_area_m2(self) -> float:
        """MN3: O(1) Flächenabfrage (< 0,01 ms statt 30 ms über get_world_intelligence!)."""
        with self.lock:
            return round(len(self._grid) * self.GRID_RES_M * self.GRID_RES_M, 1)

    def clear_map(self) -> Dict[str, Any]:
        with self.lock:
            self.home_lat = None
            self.home_lon = None
            self._home_anchor_not_before = time.monotonic() + 1.5
            self.drone_enu = (0.0, 0.0, 0.0)
            self._landmarks.clear()
            self._grid.clear()
            self._grid_version += 1
            self._derived_cache["version"] = -1
            self._derived_cache["ts"] = 0.0
            self._flight_path.clear()
            self._last_planned_route = None
            self._ghosts_cleared = 0
            self._vo_fallback_enu = [0.0, 0.0, 0.0]
            self._next_id = 1
            for s in self._sectors:
                s["dist_m"] = 40.0
                s["height_m"] = 0.0
                s["source"] = "clear"
                s["updated_ts"] = 0.0
        return {"ok": True, "message": "3D-Umgebungskarte & 2D-Belegungsgitter zurückgesetzt."}

    def apply_vo_delta(self, de_m: float, dn_m: float, alt_m: float) -> Tuple[float, float, float]:
        """Integriert Visual-Odometry-Verschiebung als GPS-freies Dead-Reckoning (für GPS-schwache Gassen / Sub-Drohnen)."""
        with self.lock:
            self._vo_fallback_enu[0] = round(self._vo_fallback_enu[0] + float(de_m), 2)
            self._vo_fallback_enu[1] = round(self._vo_fallback_enu[1] + float(dn_m), 2)
            self._vo_fallback_enu[2] = round(max(0.0, float(alt_m)), 2)
            return (self._vo_fallback_enu[0], self._vo_fallback_enu[1], self._vo_fallback_enu[2])

    def gps_to_enu(self, lat: Optional[float], lon: Optional[float], alt_m: float) -> Tuple[float, float, float]:
        if lat is None or lon is None or (abs(lat) < 1e-6 and abs(lon) < 1e-6):
            # Ohne gültiges GPS: nutze nahtlos die CPU-Visual-Odometry-Position!
            with self.lock:
                self._vo_fallback_enu[2] = round(max(0.0, float(alt_m)), 2)
                return (self._vo_fallback_enu[0], self._vo_fallback_enu[1], self._vo_fallback_enu[2])
        if self.home_lat is None or self.home_lon is None:
            if time.monotonic() < self._home_anchor_not_before:
                # FIX-3: Telemetrie kann noch von VOR dem Reset stammen -> noch nicht verankern.
                return (0.0, 0.0, round(float(alt_m), 2))
            self.home_lat = float(lat)
            self.home_lon = float(lon)
        cos_lat = math.cos(math.radians(self.home_lat))
        east = (float(lon) - self.home_lon) * 111320.0 * cos_lat
        north = (float(lat) - self.home_lat) * 110540.0
        with self.lock:
            self._vo_fallback_enu = [round(east, 2), round(north, 2), round(float(alt_m), 2)]
        return round(east, 2), round(north, 2), round(float(alt_m), 2)

    @classmethod
    def project_pixel_to_enu(
        cls,
        u_norm: float,
        v_norm: float,
        depth_m: float,
        aspect_wh: float,
        drone_enu: Tuple[float, float, float],
        heading_deg: float,
        gimbal_pitch_deg: float,
    ) -> Tuple[float, float, float, float]:
        fx = 0.5 / math.tan(math.radians(cls.FOV_H_DEG / 2.0))
        fy = fx * max(0.5, aspect_wh)

        x_cam = ((u_norm - 0.5) / fx) * depth_m
        y_cam = ((v_norm - 0.5) / fy) * depth_m
        z_cam = depth_m

        theta = math.radians(gimbal_pitch_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        forward = z_cam * cos_t + y_cam * sin_t
        up_delta = z_cam * sin_t - y_cam * cos_t
        right = x_cam

        psi = math.radians(heading_deg)
        sin_p, cos_p = math.sin(psi), math.cos(psi)
        east = drone_enu[0] + forward * sin_p + right * cos_p
        north = drone_enu[1] + forward * cos_p - right * sin_p
        up = max(0.0, drone_enu[2] + up_delta)

        bearing_deg = (math.degrees(math.atan2(east - drone_enu[0], north - drone_enu[1])) + 360.0) % 360.0
        return round(float(east), 2), round(float(north), 2), round(float(up), 2), round(float(bearing_deg), 1)

    def _raycast_free_space_locked(
        self, drone_enu: Tuple[float, float, float], hit_e: float, hit_n: float, hit_u: float
    ) -> None:
        """
        Multi-View Bayes/Log-Odds Raycasting:
        Jeder 3D-Sichtstrahl von der Kamera bis kurz vor den Treffpunkt liefert Freiraum-Evidenz (-0.55 Log-Odds).
        Wird eine alte Geister-Hinderniszelle aus einem zweiten Blickwinkel klar durchsehen -> automatisch löschen!
        """
        de = hit_e - drone_enu[0]
        dn = hit_n - drone_enu[1]
        du = hit_u - drone_enu[2]
        horiz = math.hypot(de, dn)
        if horiz < 3.0:
            return
        steps = min(18, int((horiz - 1.2) / 1.2))
        if steps <= 0:
            return
        inv_h = 1.0 / horiz
        for si in range(1, steps + 1):
            dist_s = 1.5 + si * 1.2
            if dist_s >= horiz - 1.2:
                break
            frac = dist_s * inv_h
            re = drone_enu[0] + de * frac
            rn = drone_enu[1] + dn * frac
            ru = drone_enu[2] + du * frac
            ck = (int(math.floor(re / self.GRID_RES_M)), int(math.floor(rn / self.GRID_RES_M)))
            prev = self._grid.get(ck)
            if prev is None or float(prev.get("ugv_cost", 1.0)) < 900.0:
                continue
            # Nur freiräumen, wenn der Strahl tatsächlich UNTERHALB der vermeintlichen Hindernis-Oberkante durchgeht!
            if ru < float(prev.get("max_obs_z", 0.0)) - 0.6:
                lo = max(-4.0, float(prev.get("log_odds", 1.2)) - 0.55)
                prev["log_odds"] = round(lo, 2)
                if lo < -0.5:
                    prev["label"] = "open_field"
                    prev["ugv_cost"] = 2.2
                    prev["max_obs_z"] = 0.0
                    prev["hits"] = 1
                    self._ghosts_cleared += 1

    def update_semantic_grid(
        self,
        aerial_map: Optional[np.ndarray],
        class_names: List[str],
        depth_map_m: Optional[np.ndarray],
        telemetry: Dict[str, Any],
        aspect_wh: float = 16.0 / 9.0,
    ) -> None:
        """
        Schreibt SegFormer-Flächen (`road_paved`, `open_field`, `vegetation`, `fence_wall`,
        `dirt_track`, `water_body`) als stationäre 0,5 m Rasterzellen mit Log-Odds-Konfidenz
        ins 2.5D-Belegungsgitter inkl. Multi-View-Raycasting gegen Geister-Hindernisse!
        """
        if aerial_map is None or depth_map_m is None or aerial_map.size == 0 or depth_map_m.size == 0:
            return
        mh, mw = aerial_map.shape[:2]
        dh, dw = depth_map_m.shape[:2]
        alt_m = float(telemetry.get("rel_alt_m") or 0.0)
        heading_deg = float(telemetry.get("heading_deg") or 0.0)
        gimbal_deg = float(telemetry.get("gimbal_pitch_deg") or 0.0)
        drone_enu = self.gps_to_enu(telemetry.get("lat"), telemetry.get("lon"), alt_m)

        # Grobes 12×8 Raster im unteren/mittleren Bildbereich sampeln (<1 ms in Python!)
        with self.lock:
            ray_idx = 0
            for gy_i in range(2, 10):
                vn = (gy_i + 0.5) / 10.0
                my = min(mh - 1, int(vn * mh))
                dy = min(dh - 1, int(vn * dh))
                for gx_i in range(12):
                    un = (gx_i + 0.5) / 12.0
                    mx = min(mw - 1, int(un * mw))
                    dx = min(dw - 1, int(un * dw))
                    ci = int(aerial_map[my, mx])
                    if ci <= 0 or ci >= len(class_names):
                        continue
                    lbl = class_names[ci]
                    if lbl not in SURFACE_CLASSES:
                        continue
                    d_m = float(depth_map_m[dy, dx])
                    if not (1.0 <= d_m <= 42.0):
                        continue
                    e_m, n_m, u_m, _ = self.project_pixel_to_enu(
                        un, vn, d_m, aspect_wh, drone_enu, heading_deg, gimbal_deg
                    )
                    # Jeden 3. Strahl für schnelles Multi-View-Freiraum-Raycasting nutzen (<0.4 ms!)
                    ray_idx += 1
                    if (ray_idx % 3) == 0:
                        self._raycast_free_space_locked(drone_enu, e_m, n_m, u_m)

                    cell = (int(math.floor(e_m / self.GRID_RES_M)), int(math.floor(n_m / self.GRID_RES_M)))
                    cost = UGV_SURFACE_COSTS.get(lbl, 3.0)
                    is_obs = cost >= 900.0
                    view_sec = _bearing_to_sector_idx((math.degrees(math.atan2(e_m - drone_enu[0], n_m - drone_enu[1])) + 360.0) % 360.0)
                    view_bit = 1 << view_sec
                    now_grid = time.monotonic()
                    pose_sig = 2.5 if telemetry.get("sim_realism") else 0.8
                    prev = self._grid.get(cell)
                    if prev is None:
                        self._grid[cell] = self._new_cell(
                            label=lbl,
                            z_m=u_m,
                            max_obs_z=u_m if is_obs else 0.0,
                            ugv_cost=cost,
                            log_odds=1.2 if is_obs else -0.8,
                            views=view_bit,
                            hits=1,
                            pose_sigma_m=pose_sig,
                            last_seen_ts=now_grid,
                        )
                        self._grid_version += 1
                    else:
                        prev["views"] = int(prev.get("views", 0)) | view_bit
                        prev["last_seen_ts"] = now_grid
                        prev["pose_sigma_m"] = min(float(prev.get("pose_sigma_m", pose_sig)), pose_sig)
                        # Bayes-/EMA-Update der Top-3-Klassenverteilung statt blindem Überschreiben
                        cp = dict(prev.get("cls_p") or {prev["label"]: 0.7})
                        for k_c in list(cp.keys()):
                            cp[k_c] = cp[k_c] * 0.82
                        cp[lbl] = cp.get(lbl, 0.0) + 0.28
                        top3 = sorted(cp.items(), key=lambda x: -x[1])[:3]
                        tot_p = max(1e-6, sum(v for _, v in top3))
                        prev["cls_p"] = {k_c: round(v / tot_p, 3) for k_c, v in top3}

                        if prev.get("ugv_cost", 1.0) >= 900.0 and prev.get("label") in OBSTACLE_FOOTPRINT_CELLS and not is_obs:
                            lo = max(-4.0, float(prev.get("log_odds", 1.5)) - 0.35)
                            prev["log_odds"] = round(lo, 2)
                            if lo < -0.5:
                                # MN5-Fix: Auch cls_p zurücksetzen, damit Geister-Hindernis nie zurückkippt!
                                self._relabel_cell(prev, lbl, cost, lo, 0.0, hits=1, reset_cls_p=True)
                                self._ghosts_cleared += 1
                                self._grid_version += 1
                            continue
                        if prev["label"] == lbl:
                            prev["hits"] = min(60, prev["hits"] + 1)
                            prev["z_m"] = round(0.8 * prev["z_m"] + 0.2 * u_m, 1)
                            prev["log_odds"] = round(
                                min(6.0, float(prev.get("log_odds", 0.0)) + 0.6)
                                if is_obs
                                else max(-4.0, float(prev.get("log_odds", 0.0)) - 0.4),
                                2,
                            )
                            if is_obs:
                                prev["max_obs_z"] = round(max(prev.get("max_obs_z", 0.0), u_m), 1)
                        elif prev["cls_p"].get(lbl, 0.0) > prev["cls_p"].get(prev["label"], 0.0) or prev["hits"] <= 2:
                            self._relabel_cell(
                                prev,
                                lbl,
                                cost,
                                1.2 if is_obs else -0.8,
                                u_m if is_obs else prev.get("max_obs_z", 0.0),
                                hits=max(1, prev["hits"]),
                                reset_cls_p=False,
                            )
                            self._grid_version += 1

            # Speicherdeckel fürs 2.5D-Grid
            if len(self._grid) > self.MAX_GRID_CELLS:
                drop = [k for k, v in self._grid.items() if v["hits"] <= 1 and v.get("ugv_cost", 1.0) < 900.0][
                    : len(self._grid) - self.MAX_GRID_CELLS
                ]
                for k in drop:
                    del self._grid[k]

    def _stamp_obstacle_to_grid_locked(self, lm: Dict[str, Any]) -> None:
        """Stempelt statische 3D-Hindernisse (Gebäude, Bäume, Masten) mit Log-Odds-Evidenz, Höhe & UGV-Sperre ins 2.5D-Grid."""
        lbl = lm.get("label", "")
        rad_cells = OBSTACLE_FOOTPRINT_CELLS.get(lbl)
        if not rad_cells:
            return
        e, n, u = lm["enu_m"]
        top_z = round(max(1.5, float(u) + float(lm.get("height_m") or 4.0)), 1)
        cgx = int(math.floor(e / self.GRID_RES_M))
        cgy = int(math.floor(n / self.GRID_RES_M))
        r2 = rad_cells * rad_cells
        now_stamp = time.monotonic()
        for dx in range(-rad_cells, rad_cells + 1):
            for dy in range(-rad_cells, rad_cells + 1):
                if dx * dx + dy * dy > r2:
                    continue
                cell = (cgx + dx, cgy + dy)
                prev = self._grid.get(cell)
                if prev is None:
                    self._grid[cell] = self._new_cell(
                        label=lbl,
                        z_m=u,
                        max_obs_z=top_z,
                        ugv_cost=999.0,
                        log_odds=1.6,
                        views=1,
                        hits=4,
                        last_seen_ts=now_stamp,
                    )
                    self._grid_version += 1
                else:
                    self._relabel_cell(
                        prev,
                        lbl,
                        999.0,
                        min(6.0, max(0.8, float(prev.get("log_odds", 0.0)) + 1.0)),
                        max(float(prev.get("max_obs_z", 0.0)), top_z),
                        hits=min(60, prev.get("hits", 1) + 1),
                        reset_cls_p=True,
                    )
                    prev["last_seen_ts"] = now_stamp
                    self._grid_version += 1

    def _compute_roof_target(
        self, e_wall: float, n_wall: float, u_wall: float, height_m: Optional[float], is_roof: bool = False
    ) -> List[float]:
        """Leitet aus einer `building_wall`/`building_roof`-3D-Position den 3D-Dach-Landepunkt ab."""
        de = e_wall - self.drone_enu[0]
        dn = n_wall - self.drone_enu[1]
        norm = max(1.0, math.hypot(de, dn))
        inward_m = 2.0 if is_roof else 5.5  # Dach schon sichtbar -> nur 2m hinein; Wand -> 5.5m zur Dachmitte!
        re = round(e_wall + (de / norm) * inward_m, 2)
        rn = round(n_wall + (dn / norm) * inward_m, 2)
        est_roof_z = round(max(5.5, min(11.5, float(u_wall) if is_roof else (float(u_wall) + float(height_m or 7.5)))), 1)
        return [re, rn, est_roof_z]

    def _match_and_update_world_track_locked(
        self, obj: Dict[str, Any], now: float, wall_ts: float, used_ids: set
    ) -> Optional[int]:
        """
        World-Space-Tracking im 3D-ENU-Raum:
        - Primärer Anker: 3D-ENU-Distanz (2,5 m für Autos/Personen, 5,5 m Bäume, 9,5 m Häuser) + Klasse!
        - Lange Persistenz (>= 90 s): nach Kameraschwenk/Verdeckung erhält dasselbe Objekt exakt seine alte ID!
        - False-Motion-Filter: EMA (alpha=0.25), Deadband < 0.9 m/s -> stationary,
          moving erst ab > 2.0 m Netto-Verschiebung über >= 2.0 s!
        """
        enu = obj.get("enu_m")
        if enu is None:
            return None
        label = str(obj.get("label", "unknown"))
        e, n, u = float(enu[0]), float(enu[1]), float(enu[2])
        de0 = e - self.drone_enu[0]
        dn0 = n - self.drone_enu[1]
        d_drone = math.hypot(de0, dn0)
        if d_drone > 72.0:
            return None

        # Distanzskalierter 3D-Matching-Radius: verhindert ID-Explosion bei fernen Fußgängern/Autos (>20m)!
        base_r = WORLD_MATCH_RADIUS_M.get(label, 3.0)
        match_r = max(base_r, min(12.0, d_drone * 0.14)) if d_drone > 18.0 else base_r
        best_id: Optional[int] = None
        best_dist = match_r

        # Primär: 3D-ENU-Distanz-Matching inkl. Bewegungs-Prädiktion (hält Track-ID stabil an fahrenden Autos!)
        for wid, lm in self._landmarks.items():
            if wid in used_ids or lm["label"] != label:
                continue
            d_raw = math.hypot(e - lm["enu_m"][0], n - lm["enu_m"][1])
            d_enu = d_raw
            if label in DYNAMIC_CLASSES:
                dt_p = max(0.0, min(2.5, now - float(lm.get("last_seen_mono", now))))
                p_ve = float(lm.get("raw_ve", 0.0))
                p_vn = float(lm.get("raw_vn", 0.0))
                if abs(p_ve) > 0.2 or abs(p_vn) > 0.2:
                    d_pred = math.hypot(e - (lm["enu_m"][0] + p_ve * dt_p), n - (lm["enu_m"][1] + p_vn * dt_p))
                    d_enu = min(d_raw, d_pred)
            # Falls Objekt sich bewegt (oder dynamisch ist), größeren Suchradius zulassen
            if lm.get("motion_state") == "moving":
                eff_r = max(match_r * 2.2, 6.0)
            elif label in DYNAMIC_CLASSES:
                eff_r = max(match_r * 1.45, 3.8)
            else:
                eff_r = match_r
            if d_enu < eff_r and d_enu < best_dist:
                best_dist = d_enu
                best_id = wid

        # Zweiter Pass für ferne Autos (>25m, wo Tiefenrauschen ±3m sein kann): gleicher Kompass-Strahl (±6°)!
        if best_id is None and label in DYNAMIC_CLASSES and math.hypot(de0, dn0) > 22.0:
            obj_bearing = (math.degrees(math.atan2(de0, dn0)) + 360.0) % 360.0
            for wid, lm in self._landmarks.items():
                if wid in used_ids or lm["label"] != label:
                    continue
                lde = lm["enu_m"][0] - self.drone_enu[0]
                ldn = lm["enu_m"][1] - self.drone_enu[1]
                ld = math.hypot(lde, ldn)
                if ld < 18.0:
                    continue
                lb = (math.degrees(math.atan2(lde, ldn)) + 360.0) % 360.0
                if abs(_rel_angle_deg(obj_bearing, lb)) <= 6.0 and abs(ld - math.hypot(de0, dn0)) <= 7.0:
                    best_id = wid
                    break

        if best_id is not None:
            lm = self._landmarks[best_id]
            dt = max(0.05, now - lm["last_seen_mono"])
            pe, pn, pu = lm["enu_m"]

            # EMA-Glättung (alpha = 0.25) gegen monokulares Tiefenrauschen
            alpha = self.EMA_ALPHA if label in DYNAMIC_CLASSES else max(0.08, min(0.25, 1.0 / (lm["observations"] + 1.0)))
            ne = round((1.0 - alpha) * pe + alpha * e, 2)
            nn = round((1.0 - alpha) * pn + alpha * n, 2)
            nu = round((1.0 - alpha) * pu + alpha * u, 2)

            # Tiefenglättung (d_front_m) per EMA
            if obj.get("d_front_m") is not None:
                prev_d = lm.get("ema_d_front_m")
                sm_d = float(obj["d_front_m"]) if prev_d is None else ((1.0 - self.EMA_ALPHA) * float(prev_d) + self.EMA_ALPHA * float(obj["d_front_m"]))
                lm["ema_d_front_m"] = round(sm_d, 2)
                obj["d_front_m"] = lm["ema_d_front_m"]

            # False-Motion-Filter: Geschwindigkeit + Deadband + 2.0m / 2.0s Netto-Verschiebung!
            ve, vn, speed_ms = 0.0, 0.0, 0.0
            motion_state = "stationary"
            if label in DYNAMIC_CLASSES:
                if dt < 2.0:
                    inst_ve = (ne - pe) / dt
                    inst_vn = (nn - pn) / dt
                    ve = round(0.75 * lm.get("raw_ve", 0.0) + 0.25 * inst_ve, 2)
                    vn = round(0.75 * lm.get("raw_vn", 0.0) + 0.25 * inst_vn, 2)
                    lm["raw_ve"] = ve
                    lm["raw_vn"] = vn
                    raw_speed = math.hypot(ve, vn)
                else:
                    raw_speed = 0.0
                    lm["raw_ve"], lm["raw_vn"] = 0.0, 0.0

                # Netto-Verschiebung gegenüber dem Start-Anker über mind. 2.0 Sekunden prüfen
                ae, an = lm["anchor_enu"]
                net_disp_m = math.hypot(ne - ae, nn - an)
                anchor_age_s = now - lm["anchor_ts"]

                if raw_speed < self.SPEED_DEADBAND_MPS:
                    # Unter 0.9 m/s -> hart stationary!
                    ve, vn, speed_ms = 0.0, 0.0, 0.0
                    motion_state = "stationary"
                    # Wenn über 2.5s keine Netto-Verschiebung > 2m, Anker ruhig mitführen
                    if anchor_age_s > 2.5 and net_disp_m < self.MIN_NET_DISPLACEMENT_M:
                        lm["anchor_enu"] = [ne, nn]
                        lm["anchor_ts"] = now
                else:
                    if anchor_age_s >= self.MIN_MOVE_DURATION_S and net_disp_m > self.MIN_NET_DISPLACEMENT_M:
                        motion_state = "moving"
                        speed_ms = round(min(25.0, raw_speed), 2)
                    else:
                        # Noch nicht 2.0s & >2.0m bewiesen -> bleibt stationary (kein Fehlalarm bei Tiefenzittern!)
                        ve, vn, speed_ms = 0.0, 0.0, 0.0
                        motion_state = "stationary"

            lm["enu_m"] = [ne, nn, nu]
            lm["observations"] += 1
            lm["last_seen_mono"] = now
            lm["last_seen_ts"] = round(wall_ts, 1)
            det_conf = float(obj.get("conf", 0.65))
            lm["conf"] = round(0.70 * float(lm.get("conf", det_conf)) + 0.30 * det_conf, 3)
            v_sec = _bearing_to_sector_idx((math.degrees(math.atan2(ne - self.drone_enu[0], nn - self.drone_enu[1])) + 360.0) % 360.0)
            lm["views_mask"] = int(lm.get("views_mask", 0)) | (1 << v_sec)
            lm["n_views"] = bin(lm["views_mask"]).count("1")
            lm["ve_ms"] = ve
            lm["vn_ms"] = vn
            lm["speed_ms"] = speed_ms
            lm["motion_state"] = motion_state
            if label in DYNAMIC_CLASSES:
                trail = lm.setdefault("trail_enu", [])
                step_d = math.hypot(ne - pe, nn - pn)
                if motion_state == "moving":
                    lm["heading_deg"] = round((math.degrees(math.atan2(ve, vn)) + 360.0) % 360.0, 1)
                    lm["predicted_enu_3s"] = [round(ne + ve * 3.0, 2), round(nn + vn * 3.0, 2), nu]
                    lm["distance_traveled_m"] = round(float(lm.get("distance_traveled_m", 0.0)) + step_d, 2)
                else:
                    lm["predicted_enu_3s"] = [ne, nn, nu]
                last_tp = trail[-1] if trail else None
                last_tp_dist = (
                    math.hypot(ne - last_tp["enu_m"][0], nn - last_tp["enu_m"][1])
                    if last_tp is not None
                    else 99.0
                )
                last_tp_age = (wall_ts - float(last_tp["ts"])) if last_tp is not None else 99.0
                if (not trail) or (motion_state == "moving" and (last_tp_dist >= 0.45 or last_tp_age >= 1.0)):
                    tp = {
                        "ts": round(wall_ts, 2),
                        "t": time.strftime("%H:%M:%S"),
                        "enu_m": [ne, nn, nu],
                        "speed_ms": speed_ms,
                    }
                    trail.append(tp)
                    if len(trail) > self.MAX_TRAIL_POINTS:
                        del trail[: len(trail) - self.MAX_TRAIL_POINTS]
                    if motion_state == "moving":
                        self._append_live_track_jsonl_locked(lm, tp)
            if obj.get("width_m") is not None:
                lm["width_m"] = round(0.75 * float(lm.get("width_m") or obj["width_m"]) + 0.25 * float(obj["width_m"]), 2)
            if obj.get("height_m") is not None:
                lm["height_m"] = round(0.75 * float(lm.get("height_m") or obj["height_m"]) + 0.25 * float(obj["height_m"]), 2)
            if label in ("building_wall", "building_roof"):
                h_est = float(lm.get("height_m") or 0.0)
                w_est = float(lm.get("width_m") or 0.0)
                if label == "building_roof" or (self.drone_gimbal_deg > -62.0 and h_est >= 2.8 and w_est >= 3.5):
                    lm["roof_landing_enu"] = self._compute_roof_target(
                        ne, nn, nu, lm.get("height_m"), is_roof=(label == "building_roof")
                    )
            if obj.get("on_surface"):
                lm["on_surface"] = obj["on_surface"]
            lm["occluded_by"] = obj.get("occluded_by")

            obj["id"] = best_id
            obj["map_id"] = f"M{best_id}"
            obj["enu_m"] = [ne, nn, nu]
            obj["ve_ms"] = ve
            obj["vn_ms"] = vn
            obj["speed_ms"] = speed_ms
            obj["motion_state"] = motion_state
            if lm.get("roof_landing_enu"):
                obj["roof_landing_enu"] = lm["roof_landing_enu"]
            return best_id

        # Neues dauerhaftes 3D-ENU-Landmark anlegen
        wid = self._next_id
        self._next_id += 1
        h_init = float(obj.get("height_m") or 0.0)
        w_init = float(obj.get("width_m") or 0.0)
        roof_pt = (
            self._compute_roof_target(e, n, u, obj.get("height_m"), is_roof=(label == "building_roof"))
            if (
                label == "building_roof"
                or (label == "building_wall" and self.drone_gimbal_deg > -62.0 and h_init >= 2.8 and w_init >= 3.5)
            )
            else None
        )
        self._landmarks[wid] = {
            "id": wid,
            "map_id": f"M{wid}",
            "label": label,
            "category": "dynamic" if label in DYNAMIC_CLASSES else "obstacle",
            "enu_m": [round(e, 2), round(n, 2), round(u, 2)],
            "anchor_enu": [round(e, 2), round(n, 2)],
            "anchor_ts": now,
            "ema_d_front_m": obj.get("d_front_m"),
            "width_m": obj.get("width_m"),
            "height_m": obj.get("height_m"),
            "roof_landing_enu": roof_pt,
            "on_surface": obj.get("on_surface"),
            "occluded_by": obj.get("occluded_by"),
            "raw_ve": 0.0,
            "raw_vn": 0.0,
            "ve_ms": 0.0,
            "vn_ms": 0.0,
            "speed_ms": 0.0,
            "motion_state": "stationary",
            "heading_deg": None,
            "predicted_enu_3s": [round(e, 2), round(n, 2), round(u, 2)],
            "distance_traveled_m": 0.0,
            "trail_enu": (
                [{"ts": round(wall_ts, 2), "t": time.strftime("%H:%M:%S"), "enu_m": [round(e, 2), round(n, 2), round(u, 2)], "speed_ms": 0.0}]
                if label in DYNAMIC_CLASSES
                else []
            ),
            "observations": 1,
            "conf": round(float(obj.get("conf", 0.65)), 3),
            "views_mask": 1 << _bearing_to_sector_idx((math.degrees(math.atan2(de0, dn0)) + 360.0) % 360.0),
            "n_views": 1,
            "first_seen_ts": round(wall_ts, 1),
            "last_seen_ts": round(wall_ts, 1),
            "last_seen_mono": now,
        }
        obj["id"] = wid
        obj["map_id"] = f"M{wid}"
        obj["ve_ms"] = 0.0
        obj["vn_ms"] = 0.0
        obj["speed_ms"] = 0.0
        obj["motion_state"] = "stationary"
        if roof_pt:
            obj["roof_landing_enu"] = roof_pt

        if len(self._landmarks) > self.MAX_LANDMARKS:
            # Erst kurzlebige Einzel-Treffer (>90s nicht mehr gesehen) entfernen
            victim = min(
                self._landmarks.keys(),
                key=lambda k: (self._landmarks[k]["observations"] > 3, self._landmarks[k]["last_seen_mono"]),
            )
            del self._landmarks[victim]
        return wid

    def update(
        self,
        detections: List[Dict[str, Any]],
        depth_map_m: Optional[np.ndarray],
        telemetry: Dict[str, Any],
        frame_wh: Tuple[int, int] = (1280, 720),
    ) -> List[Dict[str, Any]]:
        """
        Verarbeitet NUR diskrete Objekte (YOLO + Gebäude/Bäume/Masten) im 3D-ENU-World-Space-Tracker.
        SegFormer-Flächen landen im stationären 0,5 m 2D-Grid via `update_semantic_grid()`!
        """
        now = time.monotonic()
        wall_ts = time.time()
        w_px, h_px = max(1, int(frame_wh[0])), max(1, int(frame_wh[1]))
        aspect = w_px / float(h_px)
        fx = 0.5 / math.tan(math.radians(self.FOV_H_DEG / 2.0))
        fy = fx * aspect

        alt_m = float(telemetry.get("rel_alt_m") or 0.0)
        ultra_m = telemetry.get("downward_ultrasonic_m")
        front_stereo_m = telemetry.get("front_stereo_m")
        heading_deg = float(telemetry.get("heading_deg") or 0.0)
        gimbal_deg = float(telemetry.get("gimbal_pitch_deg") or 0.0)
        lat = telemetry.get("lat")
        lon = telemetry.get("lon")
        sim_level = telemetry.get("sim_level")
        if sim_level and self.osm_prior is not None and hasattr(self.osm_prior, "set_sim_level"):
            self.osm_prior.set_sim_level(str(sim_level))
        drone_enu = self.gps_to_enu(lat, lon, alt_m)

        enriched: List[Dict[str, Any]] = []

        # 1) 3D-ENU-Projektion & physische Maße pro Detektion
        for det in detections:
            if det.get("label") in SURFACE_CLASSES:
                continue  # Flächen gehören ins stationäre 2D-Grid, NICHT in den Instanz-Tracker!
            item = dict(det)
            bbox = item.get("bbox_norm")
            if not bbox:
                ox = float(item.get("offset_x", 0.0))
                oy = float(item.get("offset_y", 0.0))
                bh = float(item.get("box_h", 0.2))
                bw = float(item.get("box_w", bh * 0.6))
                cxn, cyn = (ox + 1.0) / 2.0, (oy + 1.0) / 2.0
                bbox = (
                    max(0.0, cxn - bw / 2.0),
                    max(0.0, cyn - bh / 2.0),
                    min(1.0, cxn + bw / 2.0),
                    min(1.0, cyn + bh / 2.0),
                )
            x1n, y1n, x2n, y2n = [float(v) for v in bbox]
            bw_n = max(0.005, x2n - x1n)
            bh_n = max(0.005, y2n - y1n)
            d_front = item.get("d_front_m")
            d_center = item.get("d_center_m") or d_front
            contact_u = float(item.get("bottom_u", (x1n + x2n) * 0.5))
            contact_v = float(item.get("bottom_v", y2n))

            if d_center is not None and 0.4 <= float(d_center) <= 75.0:
                dc = float(d_center)
                df = float(d_front if d_front is not None else dc)
                e_m, n_m, u_m, bearing = self.project_pixel_to_enu(
                    contact_u, contact_v, df, aspect, drone_enu, heading_deg, gimbal_deg
                )
                cos_g_h = max(0.25, abs(math.cos(math.radians(gimbal_deg))))
                item["enu_m"] = [e_m, n_m, u_m]
                item["bearing_deg"] = bearing
                item["width_m"] = round(float(bw_n * dc / fx), 2)
                item["height_m"] = round(min(14.0, float(bh_n * dc / fy) * cos_g_h), 2)
            else:
                item["enu_m"] = None
                item["bearing_deg"] = round((heading_deg + float(item.get("offset_x", 0.0)) * (self.FOV_H_DEG / 2.0)) % 360.0, 1)
                item["width_m"] = None
                item["height_m"] = None

            item["on_surface"] = None
            item["occluded_by"] = None
            enriched.append(item)

        with self.lock:
            self.drone_enu = drone_enu
            self.drone_heading_deg = heading_deg
            self.drone_gimbal_deg = gimbal_deg

            # Flugpfad-Breadcrumb alle 1.2 m Bewegung
            if not self._flight_path:
                self._flight_path.append([drone_enu[0], drone_enu[1], drone_enu[2], round(heading_deg, 1)])
            else:
                lp = self._flight_path[-1]
                if math.hypot(drone_enu[0] - lp[0], drone_enu[1] - lp[1]) >= 1.2 or abs(drone_enu[2] - lp[2]) >= 1.0:
                    self._flight_path.append([drone_enu[0], drone_enu[1], drone_enu[2], round(heading_deg, 1)])
                    if len(self._flight_path) > self.MAX_PATH_POINTS:
                        self._flight_path = self._flight_path[-self.MAX_PATH_POINTS :]

            # 2) `on_surface` direkt aus dem 2D-Semantik-Grid abfragen (0.5 m Genauigkeit!)
            for obj in enriched:
                enu = obj.get("enu_m")
                if enu is not None:
                    cell = (int(math.floor(enu[0] / self.GRID_RES_M)), int(math.floor(enu[1] / self.GRID_RES_M)))
                    g_hit = self._grid.get(cell)
                    if g_hit is not None:
                        obj["on_surface"] = g_hit["label"]
                    elif enu[2] < 1.2:
                        obj["on_surface"] = "ground"

            # 3) World-Space 3D-ENU Track-IDs zuweisen + EMA-Glättung + False-Motion-Filter
            used_ids = set()
            for obj in enriched:
                wid = self._match_and_update_world_track_locked(obj, now, wall_ts, used_ids)
                if wid is not None:
                    used_ids.add(wid)
                    lm_ref = self._landmarks.get(wid)
                    if lm_ref is not None and lm_ref.get("label") in OBSTACLE_FOOTPRINT_CELLS:
                        self._stamp_obstacle_to_grid_locked(lm_ref)
                elif "id" not in obj:
                    obj["id"] = 0

            # 3b) Veraltete dynamische Objekte (z.B. person/car vor >90s) sauber aus aktiver Karte entfernen
            #     (Statische Hindernisse wie Gebäude, Bäume, Masten bleiben dauerhaft erhalten!)
            expired_dyn = [
                wid
                for wid, lm in self._landmarks.items()
                if lm.get("category") == "dynamic" and (now - lm["last_seen_mono"]) > self.DYNAMIC_EXPIRE_SEC
            ]
            for wid in expired_dyn:
                del self._landmarks[wid]

            # 4) `occluded_by` Relation
            for i, obj in enumerate(enriched):
                b1 = obj.get("bbox_norm")
                d1 = obj.get("d_front_m")
                if not b1 or d1 is None:
                    continue
                for j, other in enumerate(enriched):
                    if i == j:
                        continue
                    b2 = other.get("bbox_norm")
                    d2 = other.get("d_front_m")
                    if not b2 or d2 is None or (d2 + 0.8) >= d1:
                        continue
                    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        area1 = max(1e-5, (b1[2] - b1[0]) * (b1[3] - b1[1]))
                        if inter / area1 > 0.15:
                            obj["occluded_by"] = f"#{other.get('id')} {other.get('label')}"
                            break

            # 5) Gimbal-korrektes 8-Sektoren-Radar aktualisieren
            self._update_radar_locked(
                now=now,
                depth_map_m=depth_map_m,
                drone_enu=drone_enu,
                heading_deg=heading_deg,
                gimbal_deg=gimbal_deg,
                front_stereo_m=front_stereo_m,
                ultra_m=ultra_m,
                alt_m=alt_m,
            )
            # MN1-Fix: KEIN synchrones Disk-Autosave der großen Karte im Vision-Thread (-42 ms Spitze eliminiert)!
            # Persistenz der Karte erfolgt asynchron über MapStore; kompaktes live_tracks.json (1 Hz) non-blocking:
            need_lt_save = (now - self._last_live_tracks_save_ts) >= self.LIVE_TRACKS_SAVE_INTERVAL_SEC
            if need_lt_save:
                self._last_live_tracks_save_ts = now

        if need_lt_save:
            threading.Thread(
                target=self._save_live_tracks_locked,
                kwargs={"force": True},
                name="LiveTracksSave",
                daemon=True,
            ).start()

        return enriched

    def _update_radar_locked(
        self,
        now: float,
        depth_map_m: Optional[np.ndarray],
        drone_enu: Tuple[float, float, float],
        heading_deg: float,
        gimbal_deg: float,
        front_stereo_m: Optional[float],
        ultra_m: Optional[float],
        alt_m: float,
    ) -> None:
        for s in self._sectors:
            if now - s["updated_ts"] > self.SECTOR_DECAY_SEC:
                s["dist_m"] = 40.0
                s["height_m"] = 0.0
                s["source"] = "clear"

        corridor_width_m: Optional[float] = None
        if depth_map_m is not None and depth_map_m.size > 0 and gimbal_deg > -45.0:
            dh, dw = depth_map_m.shape[:2]
            band = depth_map_m[int(dh * 0.25) : int(dh * 0.68), :]
            cos_g = max(0.35, math.cos(math.radians(gimbal_deg)))
            n_cols = 5
            col_w = max(1, dw // n_cols)
            col_dists: List[float] = []
            for ci in range(n_cols):
                c1 = ci * col_w
                c2 = dw if ci == n_cols - 1 else (ci + 1) * col_w
                d_col = round(float(np.percentile(band[:, c1:c2], 15)) * cos_g, 2)
                col_dists.append(d_col)
                rel_az = ((ci + 0.5) / n_cols - 0.5) * self.FOV_H_DEG
                sec_idx = _bearing_to_sector_idx(heading_deg + rel_az)
                cur = self._sectors[sec_idx]
                if now - cur["updated_ts"] > 0.25 or d_col < cur["dist_m"]:
                    cur["dist_m"] = d_col
                    cur["source"] = "depth_ai"
                    cur["updated_ts"] = now

            ref_d = min(8.0, max(2.0, col_dists[2]))
            free_cols = sum(1 for d in col_dists if d >= min(ref_d * 0.85, 4.0))
            fov_span_m = 2.0 * ref_d * math.tan(math.radians(self.FOV_H_DEG / 2.0))
            corridor_width_m = round((free_cols / float(n_cols)) * fov_span_m, 1)

        fwd_idx = _bearing_to_sector_idx(heading_deg)
        if front_stereo_m is not None and 0.6 <= float(front_stereo_m) <= 29.5:
            fs = round(float(front_stereo_m), 2)
            cur = self._sectors[fwd_idx]
            if now - cur["updated_ts"] > 0.25 or fs < cur["dist_m"]:
                cur["dist_m"] = fs
                cur["source"] = "front_stereo"
                cur["updated_ts"] = now

        max_ahead_obstacle_top = 0.0
        exempt_id = self.landing_target_id
        for lm in self._landmarks.values():
            # AP3: Das aktive Landeziel selbst darf seitliche Zentrierbewegungen nicht blockieren!
            if exempt_id is not None and int(lm["id"]) == int(exempt_id):
                continue
            # Veraltete bewegliche Objekte (>15s nicht gesehen) blockieren das Live-Kollisionsradar nicht mehr!
            if lm.get("category") == "dynamic" and (now - lm["last_seen_mono"]) > self.DYNAMIC_RADAR_MAX_AGE_SEC:
                continue
            e, n, u = lm["enu_m"]
            de = e - drone_enu[0]
            dn = n - drone_enu[1]
            horiz_d = round(math.hypot(de, dn), 2)
            if horiz_d < 0.8 or horiz_d > 45.0:
                continue
            obj_top = float(u) + float(lm.get("height_m") or 2.0)
            bearing = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
            rel = _rel_angle_deg(bearing, heading_deg)
            if abs(rel) <= 35.0 and horiz_d <= 15.0:
                max_ahead_obstacle_top = max(max_ahead_obstacle_top, obj_top)
            if obj_top >= (alt_m - 1.5):
                sec_idx = _bearing_to_sector_idx(bearing)
                cur = self._sectors[sec_idx]
                if horiz_d < cur["dist_m"] or (now - cur["updated_ts"] > 1.5):
                    cur["dist_m"] = min(cur["dist_m"], horiz_d) if (now - cur["updated_ts"] <= 1.5) else horiz_d
                    cur["height_m"] = round(max(cur["height_m"], obj_top), 1)
                    cur["source"] = f"map:{lm['label']}"
                    cur["updated_ts"] = now

        if self.osm_prior is not None and self.home_lat is not None and self.home_lon is not None:
            try:
                osm_hits = self.osm_prior.get_sector_hazards(
                    drone_enu[0], drone_enu[1], self.home_lat, self.home_lon, max_range_m=45.0
                )
                for sec_idx, hit in osm_hits.items():
                    cur = self._sectors[sec_idx]
                    hd = float(hit["dist_m"])
                    hh = float(hit.get("height_m", 0.0))
                    if hh >= (alt_m - 1.5) and hd < cur["dist_m"]:
                        cur["dist_m"] = round(hd, 1)
                        cur["height_m"] = max(cur["height_m"], hh)
                        cur["source"] = f"osm:{hit.get('kind', 'hazard')}"
                        cur["updated_ts"] = now
            except Exception:
                pass

        ground_clear = float(ultra_m) if (ultra_m is not None and ultra_m > 0.05) else alt_m
        vert_clear = round(alt_m - max_ahead_obstacle_top, 2) if max_ahead_obstacle_top > 0.2 else round(ground_clear, 2)
        nearest = min(self._sectors, key=lambda x: x["dist_m"])
        self.last_relations = {
            "vertical_clearance_m": vert_clear,
            "corridor_width_m": corridor_width_m,
            "nearest_obstacle_m": round(nearest["dist_m"], 2),
            "nearest_sector": nearest["sector"],
            "ground_clearance_m": round(ground_clear, 2),
            "drone_enu": [round(drone_enu[0], 2), round(drone_enu[1], 2), round(drone_enu[2], 2)],
        }

    def _compute_landmark_ego_locked(self, lm: Dict[str, Any], now: float) -> Dict[str, Any]:
        e, n, u = lm["enu_m"]
        de = e - self.drone_enu[0]
        dn = n - self.drone_enu[1]
        du = u - self.drone_enu[2]
        horiz_d = round(math.hypot(de, dn), 1)
        dist_3d = round(math.sqrt(de * de + dn * dn + du * du), 1)
        bearing = round((math.degrees(math.atan2(de, dn)) + 360.0) % 360.0, 1)
        rel_deg = _rel_angle_deg(bearing, self.drone_heading_deg)
        zone = _classify_ego_zone(rel_deg, horiz_d, du)
        age_s = round(max(0.0, now - lm["last_seen_mono"]), 1)
        is_stale_motion = age_s > self.MOVING_STALE_SEC
        eff_speed = 0.0 if is_stale_motion else lm.get("speed_ms", 0.0)
        eff_motion = "stationary" if is_stale_motion else lm.get("motion_state", "stationary")
        eff_ve = 0.0 if is_stale_motion else float(lm.get("ve_ms", 0.0))
        eff_vn = 0.0 if is_stale_motion else float(lm.get("vn_ms", 0.0))
        out = {
            "id": lm["id"],
            "map_id": lm["map_id"],
            "label": lm["label"],
            "category": lm["category"],
            "enu_m": lm["enu_m"],
            "dist_m": horiz_d,
            "dist_3d_m": dist_3d,
            "bearing_deg": bearing,
            "rel_angle_deg": rel_deg,
            "zone": zone,
            "in_view": age_s < 1.5,
            "age_s": age_s,
            "observations": lm["observations"],
            "size_m": [lm.get("width_m"), lm.get("height_m")],
            "speed_ms": eff_speed,
            "motion_state": eff_motion,
            "velocity_enu_ms": [round(eff_ve, 2), round(eff_vn, 2)],
            "on_surface": lm.get("on_surface"),
        }
        if lm.get("category") == "dynamic" or lm.get("trail_enu"):
            trail = list(lm.get("trail_enu") or [])
            out["heading_deg"] = lm.get("heading_deg")
            out["predicted_enu_3s"] = lm.get("predicted_enu_3s") or lm["enu_m"]
            out["distance_traveled_m"] = round(float(lm.get("distance_traveled_m", 0.0)), 2)
            out["trail_len"] = len(trail)
            out["trail_enu"] = trail[-40:]
        if lm.get("roof_landing_enu"):
            re, rn, rz = lm["roof_landing_enu"]
            rde, rdn = re - self.drone_enu[0], rn - self.drone_enu[1]
            rb = round((math.degrees(math.atan2(rde, rdn)) + 360.0) % 360.0, 1)
            out["roof_landing_enu"] = lm["roof_landing_enu"]
            out["roof_dist_m"] = round(math.hypot(rde, rdn), 1)
            out["roof_turn_deg"] = _rel_angle_deg(rb, self.drone_heading_deg)
        return out

    def set_landing_target_id(self, target_id: Optional[int]) -> None:
        """AP3: Setzt das aktive Landeziel (wird vom Seitenradar sofort ausgenommen; alle anderen Objekte bremsen weiter!)."""
        new_id = int(target_id) if target_id is not None else None
        with self.lock:
            changed = (self.landing_target_id != new_id)
            self.landing_target_id = new_id
            if changed:
                # Alte gecachte Map-Sektoren sofort zurücksetzen, damit der Ziel-Sektor nicht 10s nachklebt!
                for sec in self._sectors:
                    if str(sec.get("source", "")).startswith("map:"):
                        sec["dist_m"] = 40.0
                        sec["height_m"] = 0.0
                        sec["source"] = "none"
                        sec["updated_ts"] = 0.0

    def get_landmark_by_id(self, target_id: int) -> Optional[Dict[str, Any]]:
        """AP4/AP5: Thread-sicherer Zugriff auf die aktuelle 3D-Ego-Projektion eines Landmarks per ID."""
        now = time.monotonic()
        with self.lock:
            lm = self._landmarks.get(int(target_id))
            if lm is None:
                return None
            out = self._compute_landmark_ego_locked(lm, now)
            out["height_m"] = float(lm.get("height_m") or 0.0)
            out["width_m"] = float(lm.get("width_m") or 0.0)
            return out

    def road_overlap_ratio(self, e0: float, n0: float, e1: float, n1: float) -> float:
        """
        Prüft anhand des SegFormer-2D-Semantikgitters (`road_paved`/`dirt_track`),
        ob der Zielbereich `(e1, n1)` bzw. der Flugkorridor dorthin über eine Straße führt (0.0..1.0).
        Verhindert, dass eine Dachsuche statt auf ein Haus einfach entlang einer Straße fliegt!
        """
        de = float(e1) - float(e0)
        dn = float(n1) - float(n0)
        dist = math.hypot(de, dn)
        if dist < 2.0:
            return 0.0
        road_hits = 0
        total_samples = 0
        with self.lock:
            # 1) Zielbereich (3×3 m um target_enu) doppelt gewichten
            ce_t = int(math.floor(float(e1) / self.GRID_RES_M))
            cn_t = int(math.floor(float(n1) / self.GRID_RES_M))
            for ox in (-2, 0, 2):
                for oy in (-2, 0, 2):
                    cell = self._grid.get((ce_t + ox, cn_t + oy))
                    if cell is not None:
                        total_samples += 1
                        if cell.get("label") in ("road_paved", "dirt_track"):
                            road_hits += 1
            # 2) Korridor entlang der zweiten Streckenhälfte (50%..100%)
            for frac in (0.50, 0.65, 0.80, 0.95):
                pe = float(e0) + de * frac
                pn = float(n0) + dn * frac
                ck = (int(math.floor(pe / self.GRID_RES_M)), int(math.floor(pn / self.GRID_RES_M)))
                cell = self._grid.get(ck)
                if cell is not None:
                    total_samples += 1
                    if cell.get("label") in ("road_paved", "dirt_track"):
                        road_hits += 1
        if total_samples == 0:
            return 0.0
        return round(road_hits / total_samples, 3)

    def get_best_roof_target(
        self, preferred_zone: str = "VOR_UNS", exclude_ids: Optional[set] = None
    ) -> Optional[Dict[str, Any]]:
        """Liefert den besten frisch bestätigten 3D-Hausdach-Landepunkt (filtert niedrige Mauern/Bordsteine aus!)."""
        now = time.monotonic()
        excl = exclude_ids or set()
        cands: List[Dict[str, Any]] = []
        with self.lock:
            for lm in self._landmarks.values():
                if lm["id"] in excl:
                    continue
                if lm["label"] not in ("building_wall", "building_roof") or not lm.get("roof_landing_enu"):
                    continue
                if lm.get("unconfirmed"):
                    continue  # Keine alten unbestätigten Geister-Gebäude aus geladenen Karten!
                # Niedrige Gartenmauern/Bordsteine (<2.8m Höhe oder <3.5m Breite) STRIKT ausschließen!
                h_m = float(lm.get("height_m") or 0.0)
                w_m = float(lm.get("width_m") or 0.0)
                if lm["label"] == "building_wall" and (h_m < 2.8 or w_m < 3.5):
                    continue
                ego = self._compute_landmark_ego_locked(lm, now)
                if ego.get("age_s", 999.0) > 90.0:
                    continue
                if 6.0 <= ego.get("roof_dist_m", 999.0) <= 45.0:
                    ego["_area_score"] = h_m * w_m
                    cands.append(ego)
        if not cands:
            return None
        # Bevorzugt echte große Häuser mit mehreren Sichtungen in guter Anflugdistanz
        cands.sort(
            key=lambda c: (
                0 if int(c.get("observations") or 1) >= 2 else 1,
                c.get("roof_dist_m", 99.0) - min(12.0, float(c.get("_area_score") or 0.0) * 0.05),
            )
        )
        return cands[0]

    def get_ego_summary(self, max_per_zone: int = 4, max_dist_m: float = 65.0) -> Dict[str, List[str]]:
        now = time.monotonic()
        buckets: Dict[str, List[Tuple[float, str]]] = {
            "vor_uns": [],
            "hinter_uns": [],
            "links": [],
            "rechts": [],
            "unter_uns": [],
        }
        with self.lock:
            for lm in self._landmarks.values():
                ego = self._compute_landmark_ego_locked(lm, now)
                if ego["dist_m"] > max_dist_m:
                    continue
                z = ego["zone"]
                if z == "VOR_UNS":
                    bkey = "vor_uns"
                elif z in ("HINTER_UNS", "HINTEN_LINKS", "HINTEN_RECHTS"):
                    bkey = "hinter_uns"
                elif z in ("LINKS", "VORNE_LINKS"):
                    bkey = "links"
                elif z in ("RECHTS", "VORNE_RECHTS"):
                    bkey = "rechts"
                else:
                    bkey = "unter_uns"
                vis = "LIVE" if ego["in_view"] else f"vor {int(ego['age_s'])}s"
                mot = f", MOVING {ego['speed_ms']}m/s" if ego["motion_state"] == "moving" else ""
                roof_txt = f", Dach={ego['roof_dist_m']}m@{ego['roof_turn_deg']:+.0f}°" if ego.get("roof_landing_enu") else ""
                entry = f"#{ego['id']} {ego['label']} ({ego['dist_m']}m, {ego['rel_angle_deg']:+.0f}°, {vis}{mot}{roof_txt})"
                prio = (0 if ego["category"] == "dynamic" else 1, ego["dist_m"])
                buckets[bkey].append((prio[0] * 1000.0 + prio[1], entry))

        out: Dict[str, List[str]] = {}
        for k, items in buckets.items():
            items.sort(key=lambda x: x[0])
            out[k] = [txt for _, txt in items[:max_per_zone]]
        return out

    def query_map(
        self, filter_label: str = "", zone: str = "all", max_dist_m: float = 80.0, limit: int = 20
    ) -> Dict[str, Any]:
        now = time.monotonic()
        fl = filter_label.strip().lower()
        zf = zone.strip().upper()
        matches: List[Dict[str, Any]] = []
        with self.lock:
            total = len(self._landmarks)
            for lm in self._landmarks.values():
                if fl and fl not in lm["label"].lower():
                    continue
                ego = self._compute_landmark_ego_locked(lm, now)
                if ego["dist_m"] > max_dist_m:
                    continue
                if zf not in ("ALL", ""):
                    if zf == "HINTER_UNS" and ego["zone"] not in ("HINTER_UNS", "HINTEN_LINKS", "HINTEN_RECHTS"):
                        continue
                    elif zf == "LINKS" and ego["zone"] not in ("LINKS", "VORNE_LINKS", "HINTEN_LINKS"):
                        continue
                    elif zf == "RECHTS" and ego["zone"] not in ("RECHTS", "VORNE_RECHTS", "HINTEN_RECHTS"):
                        continue
                    elif zf not in ("HINTER_UNS", "LINKS", "RECHTS") and ego["zone"] != zf:
                        continue
                matches.append(ego)
        matches.sort(key=lambda x: x["dist_m"])
        return {
            "ok": True,
            "map_file": str(self.map_path),
            "total_landmarks": total,
            "grid_cells_count": len(self._grid),
            "drone_enu": list(self.drone_enu),
            "drone_heading_deg": round(self.drone_heading_deg, 1),
            "best_roof_target": self.get_best_roof_target(),
            "ego_summary": self.get_ego_summary(),
            "matches": matches[:limit],
        }

    # ------------------------------------------------------------------
    # PHASE 2.1: KONFIDENZ & UNSICHERHEITSKARTE (U in [0, 1])
    # ------------------------------------------------------------------
    @staticmethod
    def cell_uncertainty(cell: Optional[Dict[str, Any]], now: Optional[float] = None) -> float:
        """
        Berechnet die Unsicherheit U in [0, 1] einer 0.5m-Zelle nach Phase 2.1:
        U = 0.35 * H(cls_p) + 0.30 * exp(-|log_odds|) + 0.20 * (1 - views/8) + 0.15 * min(1, age/600).
        Unbekannte Zellen haben U = 1.0!
        """
        if cell is None:
            return 1.0
        now_t = time.monotonic() if now is None else float(now)
        cp = cell.get("cls_p") or {cell.get("label", "unknown"): 0.75}
        probs = [max(1e-6, float(v)) for v in cp.values()]
        s = sum(probs)
        probs = [p / s for p in probs]
        if len(probs) <= 1:
            h_norm = 0.15
        else:
            ent = -sum(p * math.log(p) for p in probs)
            h_norm = min(1.0, ent / math.log(max(2, len(probs))))
        lo = abs(float(cell.get("log_odds", 0.5)))
        u_lo = math.exp(-lo)
        n_views = bin(int(cell.get("views", 1))).count("1")
        u_views = max(0.0, 1.0 - (n_views / 8.0))
        age_s = max(0.0, now_t - float(cell.get("last_seen_ts", now_t)))
        u_age = min(1.0, age_s / 600.0)
        u = 0.35 * h_norm + 0.30 * u_lo + 0.20 * u_views + 0.15 * u_age
        return round(max(0.0, min(1.0, u)), 3)

    def get_uncertainty_grid(self, radius_m: float = 30.0) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Liefert ein 2D-NumPy-Array (float32, Werte 0..1) der Zell-Unsicherheit im Radius um die Drohne."""
        now_t = time.monotonic()
        r_cells = max(4, int(round(radius_m / self.GRID_RES_M)))
        size = 2 * r_cells + 1
        arr = np.ones((size, size), dtype=np.float32)
        with self.lock:
            cgx = int(math.floor(self.drone_enu[0] / self.GRID_RES_M))
            cgy = int(math.floor(self.drone_enu[1] / self.GRID_RES_M))
            for (gx, gy), cell in self._grid.items():
                dx = gx - cgx
                dy = gy - cgy
                if -r_cells <= dx <= r_cells and -r_cells <= dy <= r_cells:
                    arr[dy + r_cells, dx + r_cells] = self.cell_uncertainty(cell, now_t)
        return arr, (cgx - r_cells, cgy - r_cells)

    def get_low_conf_landmarks(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Phase 2.3: Liefert kritische Landmarken mit unsicherer Konfidenz (0.3 <= conf <= 0.6) zum gezielten Nachsehen."""
        watch_cls = {"person", "power_pole", "pylon", "building_roof"}
        now_t = time.monotonic()
        out: List[Dict[str, Any]] = []
        with self.lock:
            for lm in self._landmarks.values():
                if lm.get("label") not in watch_cls:
                    continue
                c = float(lm.get("conf", 0.7))
                if 0.30 <= c <= 0.60 and (now_t - lm["last_seen_mono"]) < 25.0:
                    ego = self._compute_landmark_ego_locked(lm, now_t)
                    ego["conf"] = c
                    ego["n_views"] = lm.get("n_views", 1)
                    out.append(ego)
        out.sort(key=lambda x: x["dist_m"])
        return out[:limit]

    # ------------------------------------------------------------------
    # OVERWATCH WELTVERSTÄNDNIS & MULTI-AGENT-PLANUNG (UGV + UAV-Scout)
    # ------------------------------------------------------------------
    def get_landing_zones(self, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Findet sichere, ebene 2×2 m Lande-/Rendezvous-Zonen (`open_field` / `road_paved`)
        ohne blockierte Hinderniszellen im 2.5 m Radius (ideal für UGV-Rendezvous & Sub-Drohnen-LZ).
        """
        with self.lock:
            grid = self._grid
            if len(grid) < 12:
                return []
            blocked = {k for k, v in grid.items() if float(v.get("ugv_cost", 3.0)) >= 900.0}
            candidates: List[Tuple[float, Dict[str, Any]]] = []
            seen_clusters: List[Tuple[int, int]] = []

            # Grobes 2-Zellen-Raster (1.0 m Schrittweite) für <2 ms Laufzeit
            for (gx, gy), cell in grid.items():
                if (gx % 2) != 0 or (gy % 2) != 0:
                    continue
                lbl = cell.get("label", "")
                if lbl not in ("open_field", "road_paved", "dirt_track"):
                    continue
                if float(cell.get("ugv_cost", 9.0)) > 2.5 or cell.get("hits", 0) < 2:
                    continue
                # Abstand zu bereits gefundenen LZs (>= 6 m auseinander -> diverse Optionen)
                if any((gx - sx) ** 2 + (gy - sy) ** 2 < 144 for sx, sy in seen_clusters):
                    continue
                # Mindestens 4 freie Nachbarzellen im 3×3 Kern & KEIN Hindernis im 5-Zellen-Radius (2.5 m)
                free_core = 0
                has_blocker = False
                for dx in range(-5, 6):
                    for dy in range(-5, 6):
                        if dx * dx + dy * dy > 25:
                            continue
                        nk = (gx + dx, gy + dy)
                        if nk in blocked:
                            has_blocker = True
                            break
                        if abs(dx) <= 1 and abs(dy) <= 1:
                            nv = grid.get(nk)
                            if nv is not None and float(nv.get("ugv_cost", 9.0)) <= 2.5:
                                free_core += 1
                    if has_blocker:
                        break
                if has_blocker or free_core < 4:
                    continue

                e_m = round((gx + 0.5) * self.GRID_RES_M, 1)
                n_m = round((gy + 0.5) * self.GRID_RES_M, 1)
                de, dn = e_m - self.drone_enu[0], n_m - self.drone_enu[1]
                dist_m = round(math.hypot(de, dn), 1)
                if not (4.0 <= dist_m <= 65.0):
                    continue
                bearing = round((math.degrees(math.atan2(de, dn)) + 360.0) % 360.0, 1)
                rel_deg = _rel_angle_deg(bearing, self.drone_heading_deg)
                seen_clusters.append((gx, gy))
                score = (0.0 if lbl == "open_field" else 3.0) + dist_m * 0.25 - free_core * 0.8
                candidates.append(
                    (
                        score,
                        {
                            "enu_m": [e_m, n_m, round(float(cell.get("z_m", 0.0)), 1)],
                            "surface": lbl,
                            "dist_m": dist_m,
                            "bearing_deg": bearing,
                            "rel_angle_deg": rel_deg,
                            "clearance_m": 2.5,
                            "recommended_for": "UGV_RENDEZVOUS_AND_SUBDRONE_LZ",
                        },
                    )
                )
        candidates.sort(key=lambda x: x[0])
        return [c[1] for c in candidates[:limit]]

    def get_exploration_frontiers(self, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Erkennt aktiv unkartierte Grenzbereiche (Frontiers / blinde Flecken) rund um die bekannte 2.5D-Karte
        und schlägt je Sektor das beste Ziel für UAV-1 (Overwatch) oder UAV-2 (Scout) vor.
        """
        with self.lock:
            grid = self._grid
            if not grid:
                return []
            # Pro Kompass-Sektor den stärksten Frontier-Cluster sammeln
            sector_best: Dict[int, Tuple[float, Dict[str, Any]]] = {}
            for (gx, gy), cell in grid.items():
                if (gx % 3) != 0 or (gy % 3) != 0:
                    continue
                e_m = (gx + 0.5) * self.GRID_RES_M
                n_m = (gy + 0.5) * self.GRID_RES_M
                de, dn = e_m - self.drone_enu[0], n_m - self.drone_enu[1]
                dist_m = math.hypot(de, dn)
                if not (8.0 <= dist_m <= 55.0):
                    continue
                unk_neighbors = 0
                near_obstacle = float(cell.get("ugv_cost", 1.0)) >= 900.0
                for dx in (-2, 0, 2):
                    for dy in (-2, 0, 2):
                        if dx == 0 and dy == 0:
                            continue
                        nk = (gx + dx, gy + dy)
                        if nk not in grid:
                            unk_neighbors += 1
                        elif float(grid[nk].get("ugv_cost", 1.0)) >= 900.0:
                            near_obstacle = True
                if unk_neighbors < 3:
                    continue
                bearing = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
                sec_idx = _bearing_to_sector_idx(bearing)
                rel_deg = _rel_angle_deg(bearing, self.drone_heading_deg)
                # Bevorzuge dichte Grenzen in mittlerer Entfernung (15–35 m)
                score = unk_neighbors * 4.0 - abs(dist_m - 22.0) * 0.25
                prev = sector_best.get(sec_idx)
                if prev is None or score > prev[0]:
                    sector_best[sec_idx] = (
                        score,
                        {
                            "sector": SECTOR_NAMES[sec_idx],
                            "enu_m": [round(e_m, 1), round(n_m, 1), 0.0],
                            "dist_m": round(dist_m, 1),
                            "bearing_deg": round(bearing, 1),
                            "turn_deg": rel_deg,
                            "unknown_score": unk_neighbors,
                            "occluded_area": near_obstacle,
                            "suggested_role": "UAV2_SCOUT" if near_obstacle else "UAV1_OVERWATCH",
                        },
                    )
        ranked = sorted(sector_best.values(), key=lambda x: -x[0])
        return [item[1] for item in ranked[:limit]]

    @staticmethod
    def _simplify_waypoints(pts: List[List[float]], min_step_m: float = 2.0) -> List[List[float]]:
        """Reduziert rohe 0.5m-A*-Zellen auf saubere, kollinear geglättete ENU-Wegpunkte."""
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        for p in pts[1:-1]:
            last = out[-1]
            if math.hypot(p[0] - last[0], p[1] - last[1]) >= min_step_m:
                out.append(p)
        if math.hypot(pts[-1][0] - out[-1][0], pts[-1][1] - out[-1][1]) >= 0.4:
            out.append(pts[-1])
        return out

    def plan_route(
        self,
        agent_type: str = "ugv",
        target_enu: Optional[Tuple[float, float]] = None,
        target_landmark_id: Optional[int] = None,
        preset: str = "none",
        cruise_alt_m: float = 10.0,
        start_enu: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """
        Deterministischer lokaler 2D/2.5D-A*-Routenplaner auf dem 0.5m-Semantik- & Höhen-Grid (<10 ms, 0 € LLM-Kosten!):
        - `ugv`: Bodenroute mit 0.5 m Sicherheits-Inflation um Gebäude/Bäume/Zäune/Wasser; bevorzugt Straße > Feldweg > Wiese.
        - `uav_scout` / `uav_overwatch`: 2.5D-Luftkorridor auf `cruise_alt_m` (umfliegt nur Hindernisse >= `cruise_alt_m - 2 m`).
        """
        t0 = time.monotonic()
        atype = str(agent_type or "ugv").strip().lower()
        if atype not in ("ugv", "uav_scout", "uav_overwatch"):
            atype = "ugv"
        alt_req = float(cruise_alt_m) if atype != "ugv" else 0.0
        if atype == "uav_overwatch" and alt_req < 20.0:
            alt_req = 28.0
        elif atype == "uav_scout" and alt_req < 4.0:
            alt_req = 10.0

        with self.lock:
            se, sn = (
                (float(start_enu[0]), float(start_enu[1]))
                if start_enu is not None
                else (self.drone_enu[0], self.drone_enu[1])
            )
            goal_label = "custom_enu"
            te, tn = None, None
            if target_landmark_id is not None and int(target_landmark_id) in self._landmarks:
                lm = self._landmarks[int(target_landmark_id)]
                te, tn = float(lm["enu_m"][0]), float(lm["enu_m"][1])
                goal_label = f"#{lm['id']} {lm['label']}"
            elif preset == "best_landing_zone":
                lzs = self.get_landing_zones(limit=1)
                if lzs:
                    te, tn = float(lzs[0]["enu_m"][0]), float(lzs[0]["enu_m"][1])
                    goal_label = f"LZ ({lzs[0]['surface']})"
            elif preset == "best_frontier":
                frs = self.get_exploration_frontiers(limit=1)
                if frs:
                    te, tn = float(frs[0]["enu_m"][0]), float(frs[0]["enu_m"][1])
                    goal_label = f"Frontier {frs[0]['sector']}"
            elif target_enu is not None:
                te, tn = float(target_enu[0]), float(target_enu[1])

            if te is None or tn is None:
                return {"ok": False, "error": "Kein gültiges Routenziel gefunden (erst etwas Umgebung kartieren oder Ziel-ENU angeben)."}

            # Zielreichweite auf 75 m kappen -> A* bleibt garantiert <10 ms!
            straight_m = math.hypot(te - se, tn - sn)
            if straight_m < 1.0:
                return {"ok": True, "agent_type": atype, "goal_label": goal_label, "waypoints_enu": [[round(te, 1), round(tn, 1)]], "distance_m": round(straight_m, 1), "latency_ms": 0}
            if straight_m > 75.0:
                scale = 75.0 / straight_m
                te = se + (te - se) * scale
                tn = sn + (tn - sn) * scale

            grid = dict(self._grid)

        sg = (int(math.floor(se / self.GRID_RES_M)), int(math.floor(sn / self.GRID_RES_M)))
        gg = (int(math.floor(te / self.GRID_RES_M)), int(math.floor(tn / self.GRID_RES_M)))

        # Bounding-Box für schnelle Suche (+24 Zellen Puffer = 12 m Umwegspielraum)
        min_x, max_x = min(sg[0], gg[0]) - 24, max(sg[0], gg[0]) + 24
        min_y, max_y = min(sg[1], gg[1]) - 24, max(sg[1], gg[1]) + 24

        # Sicherheits-Inflation für UGV: alle Zellen direkt neben einem geblockten Hindernis (+0.5 m) sperren
        inflated_blocked = set()
        if atype == "ugv":
            for (gx, gy), cell in grid.items():
                if float(cell.get("ugv_cost", 3.0)) >= 900.0:
                    if min_x - 2 <= gx <= max_x + 2 and min_y - 2 <= gy <= max_y + 2:
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                inflated_blocked.add((gx + dx, gy + dy))
            inflated_blocked.discard(sg)
            inflated_blocked.discard(gg)

        def _cell_cost(cx: int, cy: int) -> float:
            if atype == "ugv":
                if (cx, cy) in inflated_blocked:
                    return 999.0
                c = grid.get((cx, cy))
                if c is None:
                    return 3.4  # Unbekanntes Gelände: vorsichtig begehbar (höhere Kosten als Straße/Wiese!)
                return float(c.get("ugv_cost", 3.0))
            # UAV 2.5D-Korridor: blockiert nur, wenn Hindernis bis in unsere Flughöhe ragt!
            c = grid.get((cx, cy))
            if c is None:
                return 1.2
            obs_z = float(c.get("max_obs_z", 0.0))
            if obs_z >= (alt_req - 2.0):
                return 999.0
            return 1.0 + (0.6 if obs_z >= (alt_req - 5.0) else 0.0)

        # 8-Nachbarn A*
        dirs = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
        ]
        open_heap: List[Tuple[float, float, Tuple[int, int]]] = []
        heapq.heappush(open_heap, (math.hypot(gg[0] - sg[0], gg[1] - sg[1]), 0.0, sg))
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {sg: 0.0}
        found = False
        best_node = sg
        best_h = math.hypot(gg[0] - sg[0], gg[1] - sg[1])
        expansions = 0

        while open_heap and expansions < 4500:
            _, cur_g, cur = heapq.heappop(open_heap)
            if cur == gg:
                found = True
                best_node = cur
                break
            expansions += 1
            ch = math.hypot(gg[0] - cur[0], gg[1] - cur[1])
            if ch < best_h:
                best_h = ch
                best_node = cur
            for dx, dy, step_len in dirs:
                nx, ny = cur[0] + dx, cur[1] + dy
                if nx < min_x or nx > max_x or ny < min_y or ny > max_y:
                    continue
                cc = _cell_cost(nx, ny)
                if cc >= 900.0:
                    continue
                ng = cur_g + step_len * cc
                if ng < g_score.get((nx, ny), 1e12):
                    g_score[(nx, ny)] = ng
                    came_from[(nx, ny)] = cur
                    f = ng + math.hypot(gg[0] - nx, gg[1] - ny)
                    heapq.heappush(open_heap, (f, ng, (nx, ny)))

        # Pfad rekonstruieren (auch bei Teilpfad bis zum nächstmöglichen sicheren Punkt)
        raw_cells: List[Tuple[int, int]] = []
        cur = best_node
        while cur in came_from:
            raw_cells.append(cur)
            cur = came_from[cur]
        raw_cells.append(sg)
        raw_cells.reverse()

        pts_enu: List[List[float]] = []
        surf_counts: Dict[str, int] = {}
        max_corridor_obs_z = 0.0
        for gx, gy in raw_cells:
            pts_enu.append([round((gx + 0.5) * self.GRID_RES_M, 1), round((gy + 0.5) * self.GRID_RES_M, 1)])
            c = grid.get((gx, gy))
            lbl = c.get("label", "unknown") if c else "unknown"
            surf_counts[lbl] = surf_counts.get(lbl, 0) + 1
            if c is not None:
                max_corridor_obs_z = max(max_corridor_obs_z, float(c.get("max_obs_z", 0.0)))

        total_dist_m = 0.0
        for i in range(1, len(pts_enu)):
            total_dist_m += math.hypot(pts_enu[i][0] - pts_enu[i - 1][0], pts_enu[i][1] - pts_enu[i - 1][1])
        waypoints = self._simplify_waypoints(pts_enu, min_step_m=2.2)
        total_cells = max(1, len(raw_cells))
        surf_pct = {k: round(100.0 * v / total_cells, 0) for k, v in sorted(surf_counts.items(), key=lambda x: -x[1])[:4]}
        ms = int((time.monotonic() - t0) * 1000)

        result = {
            "ok": True,
            "agent_type": atype,
            "goal_label": goal_label,
            "reached_exact_goal": found,
            "cruise_alt_m": round(alt_req, 1),
            "min_safe_uav_alt_m": round(max(6.0, max_corridor_obs_z + 3.5), 1),
            "distance_m": round(total_dist_m, 1),
            "straight_line_m": round(math.hypot(te - se, tn - sn), 1),
            "waypoint_count": len(waypoints),
            "waypoints_enu": waypoints,
            "surface_breakdown_pct": surf_pct,
            "expansions": expansions,
            "latency_ms": ms,
        }
        with self.lock:
            self._last_planned_route = result
        return result

    def build_place_graph(self) -> Dict[str, Any]:
        """
        Semantischer topologischer Orts-Graph (Orte, Engstellen & UGV-Verbindungen statt nur Roh-Koordinaten):
        - Clustert Straßen/Kreuzungen, Landeplätze (LZ), Gebäudeblöcke, Baumgruppen & Engstellen (<4 m Durchfahrt).
        - Verbindet befahrbare Orte mit Kanten (`dist_m`, `ugv_passable`, `min_safe_uav_alt_m`).
        """
        with self.lock:
            grid = dict(self._grid)
            lms = list(self._landmarks.values())
            drone_e, drone_n = self.drone_enu[0], self.drone_enu[1]

        nodes: List[Dict[str, Any]] = []
        chokepoints: List[Dict[str, Any]] = []
        blocked = {k for k, v in grid.items() if float(v.get("ugv_cost", 3.0)) >= 900.0}

        # 1) Straßen- & Kreuzungs-Komponenten per BFS über grobe 1m-Superzellen
        road_super = {
            (gx // 2, gy // 2)
            for (gx, gy), v in grid.items()
            if v.get("label") in ("road_paved", "dirt_track") and float(v.get("ugv_cost", 9.0)) < 3.0
        }
        visited_r = set()
        road_idx = 0
        for sc in list(road_super):
            if sc in visited_r:
                continue
            comp = []
            stack = [sc]
            visited_r.add(sc)
            while stack:
                cx, cy = stack.pop()
                comp.append((cx, cy))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                    nk = (cx + dx, cy + dy)
                    if nk in road_super and nk not in visited_r:
                        visited_r.add(nk)
                        stack.append(nk)
            if len(comp) < 4:
                continue
            xs = [c[0] for c in comp]
            ys = [c[1] for c in comp]
            span_x = (max(xs) - min(xs) + 1) * (self.GRID_RES_M * 2.0)
            span_y = (max(ys) - min(ys) + 1) * (self.GRID_RES_M * 2.0)
            ce = round((sum(xs) / len(comp) + 0.5) * (self.GRID_RES_M * 2.0), 1)
            cn = round((sum(ys) / len(comp) + 0.5) * (self.GRID_RES_M * 2.0), 1)
            area_m2 = round(len(comp) * 1.0, 1)
            is_cross = min(span_x, span_y) >= 6.0 and area_m2 >= 30.0
            road_idx += 1
            nodes.append(
                {
                    "place_id": f"{'Kreuzung' if is_cross else 'Straße'}_{road_idx}",
                    "kind": "intersection" if is_cross else "road_corridor",
                    "navigable": True,
                    "enu_m": [ce, cn, 0.0],
                    "area_m2": area_m2,
                    "dist_m": round(math.hypot(ce - drone_e, cn - drone_n), 1),
                }
            )
            if road_idx >= 4:
                break

        # 2) Sichere Lande- / UGV-Rendezvous-Zonen
        lzs = self.get_landing_zones(limit=3)
        for i, lz in enumerate(lzs, 1):
            nodes.append(
                {
                    "place_id": f"Landeplatz_{i}",
                    "kind": "open_lz",
                    "navigable": True,
                    "surface": lz["surface"],
                    "enu_m": lz["enu_m"],
                    "clearance_m": lz["clearance_m"],
                    "dist_m": lz["dist_m"],
                }
            )

        # 3) Gebäudeblöcke & Baumgruppen clustern
        def _cluster_landmarks(target_labels: set, radius_m: float, prefix: str, kind: str, max_n: int = 3) -> None:
            pts = [lm for lm in lms if lm.get("label") in target_labels]
            used = set()
            c_idx = 0
            for idx, lm in enumerate(pts):
                if idx in used:
                    continue
                grp = [lm]
                used.add(idx)
                for j, other in enumerate(pts):
                    if j in used:
                        continue
                    if math.hypot(lm["enu_m"][0] - other["enu_m"][0], lm["enu_m"][1] - other["enu_m"][1]) <= radius_m:
                        grp.append(other)
                        used.add(j)
                ce = round(sum(x["enu_m"][0] for x in grp) / len(grp), 1)
                cn = round(sum(x["enu_m"][1] for x in grp) / len(grp), 1)
                max_h = round(max(float(x.get("height_m") or 4.0) for x in grp), 1)
                c_idx += 1
                nodes.append(
                    {
                        "place_id": f"{prefix}_{c_idx}",
                        "kind": kind,
                        "navigable": False,
                        "enu_m": [ce, cn, 0.0],
                        "member_count": len(grp),
                        "max_height_m": max_h,
                        "dist_m": round(math.hypot(ce - drone_e, cn - drone_n), 1),
                    }
                )
                if c_idx >= max_n:
                    break

        _cluster_landmarks({"building_wall", "building_roof"}, 14.0, "Gebäudeblock", "building_block", max_n=3)
        _cluster_landmarks({"tree_single", "forest_edge"}, 10.0, "Baumgruppe", "tree_grove", max_n=3)

        # 4) Engstellen-Erkennung (Chokepoints): befahrbare Zelle mit Hindernissen auf BEIDEN gegenüberliegenden Seiten
        cp_cells: List[Tuple[int, int]] = []
        for (gx, gy), v in grid.items():
            if (gx % 2) != 0 or (gy % 2) != 0:
                continue
            if float(v.get("ugv_cost", 9.0)) > 3.0:
                continue
            if any((gx - px) ** 2 + (gy - py) ** 2 < 144 for px, py in cp_cells):
                continue
            # Prüfe Ost-West und Nord-Süd Durchfahrtsbreite (in 0.5m-Zellen, max 7 Zellen = 3.5m je Seite)
            best_w = None
            for ax, ay in ((1, 0), (0, 1)):
                d_pos = None
                d_neg = None
                for step in range(1, 8):
                    if d_pos is None and (gx + ax * step, gy + ay * step) in blocked:
                        d_pos = step * self.GRID_RES_M
                    if d_neg is None and (gx - ax * step, gy - ay * step) in blocked:
                        d_neg = step * self.GRID_RES_M
                if d_pos is not None and d_neg is not None:
                    w_m = round(d_pos + d_neg, 1)
                    if 0.8 <= w_m <= 4.5:
                        best_w = w_m if best_w is None else min(best_w, w_m)
            if best_w is not None:
                cp_cells.append((gx, gy))
                ce = round((gx + 0.5) * self.GRID_RES_M, 1)
                cn = round((gy + 0.5) * self.GRID_RES_M, 1)
                chokepoints.append(
                    {
                        "place_id": f"Engstelle_{len(chokepoints) + 1}",
                        "enu_m": [ce, cn, 0.0],
                        "width_m": best_w,
                        "ugv_status": "PASSABLE" if best_w >= 1.8 else "TIGHT",
                        "dist_m": round(math.hypot(ce - drone_e, cn - drone_n), 1),
                    }
                )
                if len(chokepoints) >= 4:
                    break

        # 5) Topologische Kanten zwischen navigierbaren Orten (Straße / Kreuzung / Landeplatz)
        nav_nodes = [n for n in nodes if n.get("navigable")]
        edges: List[Dict[str, Any]] = []
        for i in range(len(nav_nodes)):
            for j in range(i + 1, len(nav_nodes)):
                a, b = nav_nodes[i], nav_nodes[j]
                dist = math.hypot(b["enu_m"][0] - a["enu_m"][0], b["enu_m"][1] - a["enu_m"][1])
                if dist < 2.0 or dist > 40.0:
                    continue
                steps = max(3, int(dist / 1.0))
                blocked_hits = 0
                max_z = 0.0
                for s in range(1, steps):
                    f = s / float(steps)
                    pe = a["enu_m"][0] + (b["enu_m"][0] - a["enu_m"][0]) * f
                    pn = a["enu_m"][1] + (b["enu_m"][1] - a["enu_m"][1]) * f
                    ck = (int(math.floor(pe / self.GRID_RES_M)), int(math.floor(pn / self.GRID_RES_M)))
                    cv = grid.get(ck)
                    if cv is not None:
                        if float(cv.get("ugv_cost", 1.0)) >= 900.0:
                            blocked_hits += 1
                        max_z = max(max_z, float(cv.get("max_obs_z", 0.0)))
                edges.append(
                    {
                        "from": a["place_id"],
                        "to": b["place_id"],
                        "dist_m": round(dist, 1),
                        "ugv_direct_clear": blocked_hits == 0,
                        "min_safe_uav_alt_m": round(max(6.0, max_z + 3.5), 1),
                    }
                )

        summary_parts = [
            f"{sum(1 for n in nodes if n['kind'] in ('road_corridor', 'intersection'))} Straßen/Kreuzungen",
            f"{sum(1 for n in nodes if n['kind'] == 'open_lz')} Landeplätze",
            f"{sum(1 for n in nodes if n['kind'] == 'building_block')} Gebäudeblöcke",
            f"{sum(1 for n in nodes if n['kind'] == 'tree_grove')} Baumgruppen",
            f"{len(chokepoints)} Engstellen",
            f"{len(edges)} Verbindungen",
        ]
        return {
            "nodes": nodes,
            "edges": edges[:12],
            "chokepoints": chokepoints,
            "summary": "Orts-Graph: " + ", ".join(summary_parts),
        }

    def get_world_intelligence(self) -> Dict[str, Any]:
        """
        Kompaktes Overwatch-Weltverständnis für DeepSeek & Multi-Agent-Planung:
        Kartierte Fläche, UGV-Befahrbarkeit, Raycasting-Geisterbereinigung, sichere Lande-/Rendezvous-Zonen,
        unkartierte Frontiers (blinde Flecken) und semantischer Orts-Graph!
        """
        with self.lock:
            total_cells = len(self._grid)
            trav_cells = sum(1 for v in self._grid.values() if float(v.get("ugv_cost", 3.0)) <= 3.0)
            road_cells = sum(1 for v in self._grid.values() if v.get("label") in ("road_paved", "dirt_track"))
            blocked_cells = sum(1 for v in self._grid.values() if float(v.get("ugv_cost", 3.0)) >= 900.0)
            ghosts_cleared = self._ghosts_cleared
            class_counts: Dict[str, int] = {}
            for lm in self._landmarks.values():
                lbl = lm.get("label", "unknown")
                class_counts[lbl] = class_counts.get(lbl, 0) + 1
            last_route = self._last_planned_route

        derived = self._get_derived_cached(include_place_graph=True)
        lzs = derived["landing_zones"]
        frontiers = derived["frontiers"]
        place_graph = derived["place_graph"]
        cell_area = self.GRID_RES_M * self.GRID_RES_M
        return {
            "ok": True,
            "mapped_area_m2": round(total_cells * cell_area, 1),
            "ugv_traversable_m2": round(trav_cells * cell_area, 1),
            "ugv_road_m2": round(road_cells * cell_area, 1),
            "blocked_obstacle_m2": round(blocked_cells * cell_area, 1),
            "traversable_pct": round(100.0 * trav_cells / max(1, total_cells), 1),
            "raycast_ghosts_cleared": ghosts_cleared,
            "landmark_counts": class_counts,
            "landing_zones": lzs,
            "exploration_frontiers": frontiers,
            "place_graph": place_graph,
            "best_roof_target": self.get_best_roof_target(),
            "last_planned_route": {
                "agent_type": last_route["agent_type"],
                "goal_label": last_route["goal_label"],
                "distance_m": last_route["distance_m"],
                "reached_exact_goal": last_route["reached_exact_goal"],
                "waypoint_count": last_route["waypoint_count"],
                "surface_breakdown_pct": last_route["surface_breakdown_pct"],
            }
            if last_route
            else None,
        }

    def _get_derived_cached(self, include_place_graph: bool = False) -> Dict[str, Any]:
        """MN2: Versions- & Zeit-Cache (<= 0,5 Hz Neuberechnung) für LZs, Frontiers, Grid-Export & Orts-Graph."""
        now = time.monotonic()
        with self.lock:
            ver = self._grid_version
            c = self._derived_cache
            need_base = (c["version"] != ver and (now - c["ts"]) >= 2.0) or c["ts"] == 0.0
            if need_base:
                grid_items = sorted(
                    self._grid.items(),
                    key=lambda kv: (-int(kv[1].get("ugv_cost", 1.0) >= 900.0), -kv[1]["hits"]),
                )[:550]
                grid_compact = [
                    [
                        round((gx + 0.5) * self.GRID_RES_M, 1),
                        round((gy + 0.5) * self.GRID_RES_M, 1),
                        v["label"],
                        round(float(v.get("ugv_cost", 2.0)), 1),
                        self.cell_uncertainty(v, now),
                    ]
                    for (gx, gy), v in grid_items
                ]
                mean_u = round(sum(x[4] for x in grid_compact) / max(1, len(grid_compact)), 3) if grid_compact else 1.0
                trav_cells = sum(1 for v in self._grid.values() if float(v.get("ugv_cost", 3.0)) <= 3.0)
            else:
                grid_compact = c["grid_compact"]
                mean_u = c["mean_u"]
                trav_cells = c["trav_cells"]
                lzs = c["landing_zones"]
                frontiers = c["frontiers"]
                pg = c["place_graph"]

        if need_base:
            lzs = self.get_landing_zones(limit=4)
            frontiers = self.get_exploration_frontiers(limit=5)
            pg = self.build_place_graph() if include_place_graph else None
            with self.lock:
                self._derived_cache.update(
                    {
                        "version": ver,
                        "ts": now,
                        "grid_compact": grid_compact,
                        "mean_u": mean_u,
                        "trav_cells": trav_cells,
                        "landing_zones": lzs,
                        "frontiers": frontiers,
                        "place_graph": pg,
                    }
                )
        elif include_place_graph and pg is None:
            pg = self.build_place_graph()
            with self.lock:
                self._derived_cache["place_graph"] = pg

        return {
            "grid_compact": grid_compact,
            "mean_u": mean_u,
            "trav_cells": trav_cells,
            "landing_zones": lzs,
            "frontiers": frontiers,
            "place_graph": pg,
        }

    def export_map_dict(self, include_place_graph: bool = False) -> Dict[str, Any]:
        """MN2: Nutzt den Versions-Cache — UI-Polls kosten < 2 ms statt 38-46 ms!"""
        now = time.monotonic()
        derived = self._get_derived_cached(include_place_graph=include_place_graph)
        with self.lock:
            lms = [self._compute_landmark_ego_locked(lm, now) for lm in self._landmarks.values()]
            lms.sort(key=lambda x: x["dist_m"])
            roof_targets = [x for x in lms if x.get("roof_landing_enu")][:6]
            total_cells = len(self._grid)
            last_route = self._last_planned_route
            flight_path = list(self._flight_path)
            ghosts = self._ghosts_cleared
            relations = dict(self.last_relations)
        cell_area = self.GRID_RES_M * self.GRID_RES_M
        return {
            "schema": "mavic_world_map_3d_v3",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "home_gps": {"lat": self.home_lat, "lon": self.home_lon},
            "drone_pose": {
                "enu_m": [round(self.drone_enu[0], 2), round(self.drone_enu[1], 2), round(self.drone_enu[2], 2)],
                "heading_deg": round(self.drone_heading_deg, 1),
                "gimbal_pitch_deg": round(self.drone_gimbal_deg, 1),
            },
            "landmark_count": len(lms),
            "moving_count": sum(1 for x in lms if x.get("motion_state") == "moving"),
            "moving_objects": [
                x for x in lms
                if x.get("motion_state") == "moving" or float(x.get("distance_traveled_m") or 0.0) >= 1.5
            ],
            "grid_cell_res_m": self.GRID_RES_M,
            "grid_cells_total": total_cells,
            "mapped_area_m2": round(total_cells * cell_area, 1),
            "ugv_traversable_m2": round(derived["trav_cells"] * cell_area, 1),
            "mean_uncertainty": derived["mean_u"],
            "low_conf_landmarks": self.get_low_conf_landmarks(limit=4),
            "raycast_ghosts_cleared": ghosts,
            "ego_zones": self.get_ego_summary(max_per_zone=6),
            "roof_targets": roof_targets,
            "landing_zones": derived["landing_zones"],
            "frontiers": derived["frontiers"],
            "place_graph": derived["place_graph"],
            "last_planned_route": last_route,
            "radar_8": self.get_radar_8(),
            "relations": relations,
            "landmarks": lms,
            "semantic_grid_2d": derived["grid_compact"],
            "flight_path_enu": flight_path,
        }

    def _append_live_track_jsonl_locked(self, lm: Dict[str, Any], tp: Dict[str, Any]) -> None:
        """Schreibt jede neue Position eines bewegten Objekts live als JSONL-Zeile in dataset/live_tracks_history.jsonl."""
        try:
            rec = {
                "ts": tp["ts"],
                "t": tp["t"],
                "id": lm["id"],
                "map_id": lm["map_id"],
                "label": lm["label"],
                "motion_state": lm.get("motion_state", "moving"),
                "enu_m": tp["enu_m"],
                "velocity_enu_ms": [round(float(lm.get("ve_ms", 0.0)), 2), round(float(lm.get("vn_ms", 0.0)), 2)],
                "speed_ms": tp["speed_ms"],
                "heading_deg": lm.get("heading_deg"),
                "predicted_enu_3s": lm.get("predicted_enu_3s"),
                "distance_traveled_m": lm.get("distance_traveled_m", 0.0),
            }
            with self.live_tracks_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def export_live_tracks_dict(self) -> Dict[str, Any]:
        """Spezialisierter Live-JSON-Export für alle bewegten & dynamischen Objekte inkl. Trajektorie."""
        now = time.monotonic()
        with self.lock:
            dyn_lms = [
                self._compute_landmark_ego_locked(lm, now)
                for lm in self._landmarks.values()
                if lm.get("category") == "dynamic" or lm.get("motion_state") == "moving" or lm.get("trail_enu")
            ]
        dyn_lms.sort(key=lambda x: (0 if x.get("motion_state") == "moving" else 1, x.get("dist_m", 999.0)))
        moving_only = [x for x in dyn_lms if x.get("motion_state") == "moving"]
        return {
            "schema": "mavic_live_tracks_v1",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_ts": round(time.time(), 2),
            "drone_pose": {
                "enu_m": [round(self.drone_enu[0], 2), round(self.drone_enu[1], 2), round(self.drone_enu[2], 2)],
                "heading_deg": round(self.drone_heading_deg, 1),
                "gimbal_pitch_deg": round(self.drone_gimbal_deg, 1),
            },
            "moving_count": len(moving_only),
            "tracked_dynamic_count": len(dyn_lms),
            "live_tracks_file": str(self.live_tracks_path),
            "history_jsonl_file": str(self.live_tracks_log_path),
            "moving_objects": moving_only,
            "all_dynamic_tracks": dyn_lms,
        }

    def _save_live_tracks_locked(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_live_tracks_save_ts) < self.LIVE_TRACKS_SAVE_INTERVAL_SEC:
            return
        self._last_live_tracks_save_ts = now
        try:
            payload = self.export_live_tracks_dict()
            tmp = self.live_tracks_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.live_tracks_path)
        except Exception:
            pass

    def _save_map_locked(self, force: bool = False) -> None:
        self._save_live_tracks_locked(force=force)
        now = time.monotonic()
        if not force and (now - self._last_save_ts) < self.AUTOSAVE_INTERVAL_SEC:
            return
        self._last_save_ts = now
        try:
            payload = self.export_map_dict()
            tmp = self.map_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.map_path)
        except Exception:
            pass

    def get_radar_8(self) -> List[Dict[str, Any]]:
        with self.lock:
            return [
                {
                    "sector": s["sector"],
                    "dist_m": round(float(s["dist_m"]), 1),
                    "height_m": round(float(s["height_m"]), 1),
                    "source": s["source"],
                }
                for s in self._sectors
            ]

    def get_snapshot(self, limit: int = 12) -> Dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            lms = [self._compute_landmark_ego_locked(lm, now) for lm in self._landmarks.values()]
            lms.sort(key=lambda x: (0 if x["in_view"] else 1, x["dist_m"]))
            cell_area = self.GRID_RES_M * self.GRID_RES_M
            total_cells = len(self._grid)
            trav_cells = sum(1 for v in self._grid.values() if float(v.get("ugv_cost", 3.0)) <= 3.0)
            return {
                "landmark_count": len(lms),
                "grid_cells_total": total_cells,
                "mapped_area_m2": round(total_cells * cell_area, 1),
                "ugv_traversable_m2": round(trav_cells * cell_area, 1),
                "map_file": str(self.map_path),
                "drone_pose": {
                    "enu_m": list(self.drone_enu),
                    "heading_deg": round(self.drone_heading_deg, 1),
                },
                "best_roof_target": self.get_best_roof_target(),
                "landing_zones": self.get_landing_zones(limit=2),
                "top_frontiers": self.get_exploration_frontiers(limit=2),
                "ego_zones": self.get_ego_summary(max_per_zone=4),
                "radar_8": self.get_radar_8(),
                "relations": dict(self.last_relations),
                "objects_3d": lms[:limit],
            }
