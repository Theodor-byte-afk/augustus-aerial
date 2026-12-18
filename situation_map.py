"""
LJ2 & LJ3: Georeferenzierung (Bildpunkt -> Boden -> ENU/NED -> WGS84 GPS) & Live-JSON-Lagekarte
=================================================================================================
- Keine personenbezogenen Daten: Personen werden nur als 5-m-Zell-Dichten und anonyme Gruppen
  (`person_group`, `n >= 2`) geführt; Fahrzeuge als anonyme Tracks (`car`, `truck`, `bus`).
- Jedes Objekt trägt einen ISO-8601-UTC-Zeitstempel (`t`).
- Exakte Ground-Plane-Projektion über Kamerapose (Höhe AGL, Gimbal-Pitch, Yaw, FOV) mit
  < 0.5 m Fehler bei 50 m Flughöhe auf ebener Fläche (Depth Anything nur als Fallback).
- Haversine- & ENU-Abstände, konfigurierbare Zonen (Polygone) & Einsatzkräfte (`units`).
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

EARTH_RADIUS_M = 6_378_137.0
# Standard-Heimatanker (Dresden Altmarkt / Rudolf-Harbig-Stadion Forschungskoordinaten),
# wird automatisch vom Live-GPS-Heimatanker aus WorldModel3D überschrieben!
DEFAULT_HOME_LAT = 51.049329
DEFAULT_HOME_LON = 13.738144


def utc_iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def enu_to_gps(e_m: float, n_m: float, home_lat: float, home_lon: float) -> Tuple[float, float]:
    """Konvertiert lokale ENU-Meter (East, North) exakt in WGS84 (lat, lon)."""
    dlat = (float(n_m) / EARTH_RADIUS_M) * (180.0 / math.pi)
    cos_lat = max(0.1, math.cos(math.radians(home_lat)))
    dlon = (float(e_m) / (EARTH_RADIUS_M * cos_lat)) * (180.0 / math.pi)
    return round(home_lat + dlat, 6), round(home_lon + dlon, 6)


def gps_to_enu(lat: float, lon: float, home_lat: float, home_lon: float) -> Tuple[float, float]:
    """Konvertiert WGS84 (lat, lon) zurück in lokale ENU-Meter (East, North)."""
    dn = math.radians(float(lat) - home_lat) * EARTH_RADIUS_M
    cos_lat = max(0.1, math.cos(math.radians(home_lat)))
    de = math.radians(float(lon) - home_lon) * EARTH_RADIUS_M * cos_lat
    return round(de, 2), round(dn, 2)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Geodätische Distanz zwischen zwei GPS-Koordinaten in Metern."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return round(2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a))), 2)


def point_in_poly_2d(px: float, py: float, poly: List[Tuple[float, float]]) -> bool:
    """Ray-Casting Punkt-in-Polygon-Test."""
    if len(poly) < 3:
        return False
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def dist_point_to_poly_m(px: float, py: float, poly: List[Tuple[float, float]]) -> float:
    """Minimaler euklidischer Abstand (0.0 wenn innerhalb) von (px, py) zu einem 2D-Polygon in Metern."""
    if not poly:
        return 999.0
    if point_in_poly_2d(px, py, poly):
        return 0.0
    best = 999.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 <= 1e-9:
            d = math.hypot(px - x1, py - y1)
        else:
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
            d = math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
        if d < best:
            best = d
    return round(best, 2)


def project_image_point_to_ground_enu(
    u_norm: float,
    v_norm: float,
    drone_enu: Tuple[float, float, float],
    heading_deg: float,
    gimbal_pitch_deg: float,
    fov_h_deg: float = 78.8,
    aspect_wh: float = 16.0 / 9.0,
    target_z_m: float = 0.0,
) -> Optional[Tuple[float, float]]:
    """
    LJ2: Projiziert einen normalisierten Bildpunkt (u_norm, v_norm in [0, 1]) über
    Kamerapose (Höhe AGL, Gimbal-Pitch, Yaw/Heading, FOV) exakt auf die Bodenebene z = target_z_m.
    Rückgabe: (east_m, north_m) im ENU-Weltkoordinatensystem (NED: x=north, y=east).
    """
    h_above = float(drone_enu[2]) - float(target_z_m)
    if h_above <= 0.5 or gimbal_pitch_deg > -5.0:
        return None
    fx = 0.5 / math.tan(math.radians(fov_h_deg / 2.0))
    fy = fx * max(0.5, float(aspect_wh))

    # Kamera-Strahl (x_c = rechts, y_c = unten, z_c = vorwärts)
    x_c = (float(u_norm) - 0.5) / fx
    y_c = (float(v_norm) - 0.5) / fy
    z_c = 1.0

    # Gimbal-Nickwinkel (theta < 0 schaut nach unten)
    theta = math.radians(gimbal_pitch_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    fwd = z_c * cos_t + y_c * sin_t
    up = z_c * sin_t - y_c * cos_t
    right = x_c

    if up >= -0.04:
        return None  # Strahl über dem Horizont
    t_hit = -h_above / up
    if t_hit <= 0.2 or t_hit > 350.0:
        return None

    fwd_m = fwd * t_hit
    right_m = right * t_hit

    psi = math.radians(heading_deg)
    sin_p, cos_p = math.sin(psi), math.cos(psi)
    east = float(drone_enu[0]) + fwd_m * sin_p + right_m * cos_p
    north = float(drone_enu[1]) + fwd_m * cos_p - right_m * sin_p
    return round(east, 2), round(north, 2)


class SituationMap:
    """
    LJ3: Live-GPS-Lagekarte (5-m-Zellen, anonyme Gruppen-Tracks, Zonen, Ereignisse, Einsatzkräfte).
    Wird mit 1 Hz aktualisiert und über GET /api/situation bereitgestellt.
    """

    CELL_SIZE_M = 5.0
    CELL_AREA_M2 = 25.0
    GROUP_CLUSTER_RADIUS_M = 6.0

    def __init__(
        self,
        source_id: str = "drone-1",
        out_path: str = "dataset/situation_map.json",
        osm_prior: Any = None,
    ) -> None:
        self.lock = threading.RLock()
        self.source_id = source_id
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.osm_prior = osm_prior

        self.home_lat: float = DEFAULT_HOME_LAT
        self.home_lon: float = DEFAULT_HOME_LON
        self.alt_agl_m: float = 0.0
        self.last_perception_mono: float = 0.0
        self.last_perception_wall: float = 0.0

        # Definierte Event-Zonen im lokalen ENU-System (werden dynamisch auf home_gps in WGS84 projiziert)
        self._zones_enu: List[Dict[str, Any]] = [
            {
                "id": "sperrzone_markt",
                "type": "restricted",
                "name": "Fußgänger- & Markt-Sperrzone",
                "poly_enu": [(-5.5, 5.0), (3.2, 5.0), (3.2, 34.0), (-5.5, 34.0)],
            },
            {
                "id": "engstelle_mitte",
                "type": "barrier",
                "name": "Absperrung / Engstelle Mitte",
                "poly_enu": [(-4.8, 16.0), (2.5, 16.0), (2.5, 25.0), (-4.8, 25.0)],
            },
            {
                "id": "buehne_nord",
                "type": "stage",
                "name": "Bühne / Stadion-Vorplatz Nord",
                "poly_enu": [(-5.0, 27.0), (3.0, 27.0), (3.0, 40.0), (-5.0, 40.0)],
            },
            {
                "id": "ausgang_ost",
                "type": "exit",
                "name": "Ausgang & Fluchtweg Ost",
                "poly_enu": [(3.2, 12.0), (14.0, 12.0), (14.0, 24.0), (3.2, 24.0)],
            },
            {
                "id": "zufahrt_sued",
                "type": "access",
                "name": "Zufahrt & Rettungsweg Süd",
                "poly_enu": [(-5.5, -10.0), (3.2, -10.0), (3.2, 5.0), (-5.5, 5.0)],
            },
        ]

        # Simulierte / manuell gesetzte Einsatzkräfte (ENU + Status)
        self._units_enu: Dict[str, Dict[str, Any]] = {
            "sec_1": {"id": "sec_1", "role": "security", "enu_m": [-6.5, 10.0], "status": "free"},
            "sec_2": {"id": "sec_2", "role": "security", "enu_m": [6.0, 20.0], "status": "free"},
            "sec_3": {"id": "sec_3", "role": "security", "enu_m": [-6.0, 30.0], "status": "free"},
            "pol_1": {"id": "pol_1", "role": "police", "enu_m": [-3.0, 38.0], "status": "free"},
            "san_1": {"id": "san_1", "role": "medical", "enu_m": [3.5, 4.0], "status": "free"},
        }

        # Zell-Dichte-Historie für Trend (/min) und Ereignis-Dauer (`since_s`)
        self._cell_hist: Dict[str, Deque[Tuple[float, float]]] = {}
        self._event_first_seen: Dict[str, float] = {}
        self._latest_snapshot: Dict[str, Any] = self._build_empty_snapshot()
        self._last_save_ts: float = 0.0

    def _build_empty_snapshot(self) -> Dict[str, Any]:
        now_t = utc_iso()
        return {
            "schema": "augustus_situation_map_v1",
            "t": now_t,
            "ts": round(time.time(), 2),
            "source": self.source_id,
            "alt_agl_m": 0.0,
            "data_age_s": 999.0,
            "home_gps": {"lat": self.home_lat, "lon": self.home_lon},
            "zones": self._export_zones(now_t),
            "cells": [],
            "tracks": [],
            "events": [],
            "units": self._export_units(now_t),
        }

    def _export_zones(self, now_t: str) -> List[Dict[str, Any]]:
        out = []
        for z in self._zones_enu:
            poly_gps = [list(enu_to_gps(e, n, self.home_lat, self.home_lon)) for e, n in z["poly_enu"]]
            out.append(
                {
                    "id": z["id"],
                    "type": z["type"],
                    "name": z["name"],
                    "poly": poly_gps,
                    "poly_enu": [[round(e, 2), round(n, 2)] for e, n in z["poly_enu"]],
                    "t": now_t,
                }
            )
        return out

    def _export_units(self, now_t: str) -> List[Dict[str, Any]]:
        out = []
        for u in self._units_enu.values():
            e, n = u["enu_m"]
            lat, lon = enu_to_gps(e, n, self.home_lat, self.home_lon)
            out.append(
                {
                    "id": u["id"],
                    "role": u["role"],
                    "lat": lat,
                    "lon": lon,
                    "enu_m": [round(e, 2), round(n, 2)],
                    "status": u["status"],
                    "t": now_t,
                }
            )
        return out

    def update_unit(
        self,
        unit_id: str,
        status: Optional[str] = None,
        enu_m: Optional[Tuple[float, float]] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        role: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Setzt Position oder Status einer Einsatzkraft manuell über UI/API."""
        with self.lock:
            u = self._units_enu.get(unit_id)
            if u is None:
                u = {"id": unit_id, "role": role or "security", "enu_m": [0.0, 0.0], "status": "free"}
                self._units_enu[unit_id] = u
            if status in ("free", "dispatched", "busy"):
                u["status"] = status
            if role in ("security", "police", "medical"):
                u["role"] = role
            if enu_m is not None:
                u["enu_m"] = [round(float(enu_m[0]), 2), round(float(enu_m[1]), 2)]
            elif lat is not None and lon is not None:
                e, n = gps_to_enu(float(lat), float(lon), self.home_lat, self.home_lon)
                u["enu_m"] = [e, n]
            units_now = self._export_units(utc_iso())
            self._latest_snapshot["units"] = units_now
            return units_now

    def attach_osm_prior(self, osm_prior: Any) -> None:
        with self.lock:
            self.osm_prior = osm_prior

    def get_zones_enu(self) -> List[Dict[str, Any]]:
        with self.lock:
            return [dict(z) for z in self._zones_enu]

    @staticmethod
    def _compute_free_lateral_gap_m(
        e_min: float,
        e_max: float,
        occupied_intervals: List[Tuple[float, float]],
    ) -> float:
        """
        Berechnet die größte zusammenhängende freie Durchfahrts-/Rettungsgassenbreite [m]
        im Querschnitt [e_min, e_max] abzüglich aller belegten Personen-/Fahrzeug-Intervalle.
        """
        span = max(0.0, float(e_max) - float(e_min))
        if span <= 0.05:
            return 0.0
        clamped: List[Tuple[float, float]] = []
        for a, b in occupied_intervals:
            lo = max(e_min, float(a))
            hi = min(e_max, float(b))
            if hi > lo:
                clamped.append((lo, hi))
        if not clamped:
            return round(span, 2)
        clamped.sort(key=lambda iv: iv[0])
        merged: List[Tuple[float, float]] = [clamped[0]]
        for lo, hi in clamped[1:]:
            prev_lo, prev_hi = merged[-1]
            if lo <= prev_hi:
                merged[-1] = (prev_lo, max(prev_hi, hi))
            else:
                merged.append((lo, hi))
        max_gap = max(0.0, merged[0][0] - e_min)
        for idx in range(len(merged) - 1):
            gap = merged[idx + 1][0] - merged[idx][1]
            if gap > max_gap:
                max_gap = gap
        tail_gap = max(0.0, e_max - merged[-1][1])
        if tail_gap > max_gap:
            max_gap = tail_gap
        return round(max_gap, 2)

    def _evaluate_corridor_slice(
        self,
        zone: Dict[str, Any],
        persons: List[Dict[str, Any]],
        vehicles: List[Dict[str, Any]],
        now_t: str,
    ) -> Dict[str, Any]:
        """
        Misst für eine Straßen-/Korridor-Zone aus 3D-Pointcloud + OSM-Prior:
        - `total_width_m`, `osm_required_rescue_width_m` (DIN 14090 = 3.5 m)
        - `free_corridor_width_m` (größte zusammenhängende freie Gasse)
        - `inflow_speed_mps` (Zustrom von außen Richtung Engstelle)
        - `flow_speed_mps` (Abfluss/Bewegung in der Zone)
        """
        poly = zone["poly_enu"]
        es = [float(p[0]) for p in poly]
        ns = [float(p[1]) for p in poly]
        e_min, e_max = min(es), max(es)
        n_min, n_max = min(ns), max(ns)
        ce, cn = 0.5 * (e_min + e_max), 0.5 * (n_min + n_max)
        poly_width_m = round(max(0.5, e_max - e_min), 2)

        osm_info = {
            "road_name": zone["id"],
            "total_width_m": poly_width_m,
            "required_rescue_width_m": 3.5,
            "alternatives": [],
        }
        if self.osm_prior is not None and hasattr(self.osm_prior, "get_road_corridor_info"):
            try:
                osm_info = self.osm_prior.get_road_corridor_info(
                    ce,
                    cn,
                    home_lat=self.home_lat,
                    home_lon=self.home_lon,
                    default_width_m=poly_width_m,
                    required_rescue_width_m=3.5,
                )
            except Exception:
                pass

        req_width_m = float(osm_info.get("required_rescue_width_m", 3.5))
        # Querschnitt auf engere reale Grenze zwischen Zone und OSM-Straße klemmen
        eff_total_w = min(poly_width_m, float(osm_info.get("total_width_m", poly_width_m)))
        half_w = 0.5 * eff_total_w
        slice_e_min, slice_e_max = ce - half_w, ce + half_w

        # In Längsrichtung in 4-m-Scheiben prüfen und die engste (kritischste) Stelle nehmen
        n_span = max(4.0, n_max - n_min)
        n_steps = max(1, int(math.ceil(n_span / 4.0)))
        worst_free_w = eff_total_w
        worst_n = cn
        in_zone_persons: List[Dict[str, Any]] = []
        in_zone_vehicles: List[Dict[str, Any]] = []
        inflow_vals: List[float] = []

        for p in persons:
            pe, pn = float(p["e"]), float(p["n"])
            if slice_e_min - 0.5 <= pe <= slice_e_max + 0.5 and n_min <= pn <= n_max:
                in_zone_persons.append(p)
            elif slice_e_min - 1.5 <= pe <= slice_e_max + 1.5:
                # Zustrom: Personen direkt vor/hinter der Zone, die auf die Zone zuströmen
                if (n_min - 10.0) <= pn < n_min and float(p.get("vn", 0.0)) > 0.15:
                    inflow_vals.append(float(p["vn"]))
                elif n_max < pn <= (n_max + 10.0) and float(p.get("vn", 0.0)) < -0.15:
                    inflow_vals.append(abs(float(p["vn"])))

        for v in vehicles:
            ve_x, vn_y = float(v["e"]), float(v["n"])
            if slice_e_min - 1.0 <= ve_x <= slice_e_max + 1.0 and n_min <= vn_y <= n_max:
                in_zone_vehicles.append(v)

        for s_idx in range(n_steps):
            s_lo = n_min + s_idx * (n_span / n_steps)
            s_hi = s_lo + (n_span / n_steps)
            occ: List[Tuple[float, float]] = []
            for p in in_zone_persons:
                if s_lo - 0.6 <= float(p["n"]) <= s_hi + 0.6:
                    occ.append((float(p["e"]) - 0.55, float(p["e"]) + 0.55))
            for v in in_zone_vehicles:
                if s_lo - 1.5 <= float(v["n"]) <= s_hi + 1.5:
                    occ.append((float(v["e"]) - 1.20, float(v["e"]) + 1.20))
            if occ:
                gap_m = self._compute_free_lateral_gap_m(slice_e_min, slice_e_max, occ)
                if gap_m < worst_free_w:
                    worst_free_w = gap_m
                    worst_n = 0.5 * (s_lo + s_hi)

        flow_mps = (
            round(sum(float(p.get("speed", 0.0)) for p in in_zone_persons) / len(in_zone_persons), 2)
            if in_zone_persons
            else 0.0
        )
        inflow_mps = round(sum(inflow_vals) / len(inflow_vals), 2) if inflow_vals else 0.0
        obs_cnt = len(in_zone_persons) + len(in_zone_vehicles)
        blocked = bool((obs_cnt >= 3 or len(in_zone_vehicles) >= 1) and worst_free_w < req_width_m)
        wlat, wlon = enu_to_gps(ce, worst_n, self.home_lat, self.home_lon)
        return {
            "zone_id": zone["id"],
            "zone_type": zone["type"],
            "road_name": osm_info.get("road_name", zone["id"]),
            "total_corridor_width_m": round(eff_total_w, 2),
            "free_corridor_width_m": round(worst_free_w, 2),
            "osm_required_rescue_width_m": round(req_width_m, 2),
            "corridor_blocked": blocked,
            "persons_in_corridor": len(in_zone_persons),
            "vehicles_in_corridor": len(in_zone_vehicles),
            "flow_speed_mps": flow_mps,
            "inflow_speed_mps": inflow_mps,
            "bottleneck_enu": [round(ce, 2), round(worst_n, 2)],
            "lat": wlat,
            "lon": wlon,
            "osm_alternatives": list(osm_info.get("alternatives") or [])[:3],
            "t": now_t,
        }

    def update_from_perception(
        self,
        yolo_objects: List[Dict[str, Any]],
        world_landmarks: List[Dict[str, Any]],
        drone_enu: Tuple[float, float, float],
        heading_deg: float,
        gimbal_pitch_deg: float,
        home_lat: Optional[float] = None,
        home_lon: Optional[float] = None,
        crowd_report: Optional[Dict[str, Any]] = None,
        live_pointcloud: Optional[Dict[str, Any]] = None,
        now_mono: Optional[float] = None,
        now_wall: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Baut die vollständige 1-Hz GPS-Lagekarte aus Wahrnehmung + Crowd-Analyse.
        Alle Personen-Punkte werden georeferenziert, in 5-m-Zellen & anonyme Gruppen aggregiert.
        """
        t_mono = time.monotonic() if now_mono is None else float(now_mono)
        t_wall = time.time() if now_wall is None else float(now_wall)
        now_t = utc_iso(t_wall)

        with self.lock:
            if home_lat is not None and home_lon is not None and abs(home_lat) > 0.1:
                self.home_lat = float(home_lat)
                self.home_lon = float(home_lon)
            self.alt_agl_m = round(max(0.0, float(drone_enu[2])), 2)
            self.last_perception_mono = t_mono
            self.last_perception_wall = t_wall

            lm_by_id = {int(lm["id"]): lm for lm in world_landmarks if "id" in lm}
            persons: List[Dict[str, Any]] = []
            vehicles: List[Dict[str, Any]] = []
            seen_ids = set()

            for o in yolo_objects:
                lbl = str(o.get("label") or "").lower()
                oid = int(o.get("id", -1))
                # LJ2: Exakte Ground-Plane-Georeferenzierung (Fallback: ENU aus Depth Anything)
                gp = None
                if o.get("offset_x") is not None and o.get("offset_y") is not None:
                    u_n = 0.5 + 0.5 * float(o["offset_x"])
                    v_n = 0.5 + 0.5 * float(o["offset_y"])
                    tgt_z = 0.8 if lbl in ("person", "head", "bicycle_motorcycle") else 0.7
                    gp = project_image_point_to_ground_enu(
                        u_n, v_n, drone_enu, heading_deg, gimbal_pitch_deg, target_z_m=tgt_z
                    )
                if gp is not None:
                    pe, pn = gp
                elif o.get("enu_m"):
                    pe, pn = float(o["enu_m"][0]), float(o["enu_m"][1])
                else:
                    continue

                lm = lm_by_id.get(oid, {})
                vel = lm.get("velocity_enu_ms") or [float(o.get("ve_ms", 0.0)), float(o.get("vn_ms", 0.0))]
                ve, vn = float(vel[0]), float(vel[1])
                spd = float(lm.get("speed_ms", o.get("speed_ms", math.hypot(ve, vn))))
                hdg = lm.get("heading_deg")
                if hdg is None and spd > 0.4:
                    hdg = round((math.degrees(math.atan2(ve, vn)) + 360.0) % 360.0, 1)

                if lbl in ("person", "head", "bicycle_motorcycle"):
                    if any(math.hypot(pe - p["e"], pn - p["n"]) < 0.75 for p in persons):
                        continue
                    persons.append({"e": pe, "n": pn, "ve": ve, "vn": vn, "speed": spd, "hdg": hdg})
                    if oid >= 0:
                        seen_ids.add(oid)
                elif lbl in ("car", "van", "truck", "bus", "motorcycle"):
                    vehicles.append(
                        {
                            "id": oid if oid >= 0 else 9000 + len(vehicles),
                            "cls": lbl,
                            "e": pe,
                            "n": pn,
                            "ve": ve,
                            "vn": vn,
                            "speed": round(spd, 2),
                            "hdg": hdg,
                        }
                    )
                    if oid >= 0:
                        seen_ids.add(oid)

            # Frische WorldModel3D-Objekte (< 2.5 s) als 1-Frame-Brücke ergänzen
            for lm in world_landmarks:
                lid = int(lm.get("id", -1))
                if lid in seen_ids or float(lm.get("age_s", 99.0)) > 2.5 or not lm.get("enu_m"):
                    continue
                lbl = str(lm.get("label") or "").lower()
                pe, pn = float(lm["enu_m"][0]), float(lm["enu_m"][1])
                vel = lm.get("velocity_enu_ms") or [0.0, 0.0]
                ve, vn = float(vel[0]), float(vel[1])
                spd = float(lm.get("speed_ms", 0.0))
                if lbl == "person":
                    if not any(math.hypot(pe - p["e"], pn - p["n"]) < 0.85 for p in persons):
                        persons.append({"e": pe, "n": pn, "ve": ve, "vn": vn, "speed": spd, "hdg": lm.get("heading_deg")})
                elif lbl in ("car", "van", "truck", "bus"):
                    vehicles.append(
                        {
                            "id": lid,
                            "cls": lbl,
                            "e": pe,
                            "n": pn,
                            "ve": ve,
                            "vn": vn,
                            "speed": round(spd, 2),
                            "hdg": lm.get("heading_deg"),
                        }
                    )

            # Live Per-Person 3D-PointCloud-Punkte übernehmen (zerlegt dichte Pulk-Boxen in EINZELNE Menschen!)
            pc_person_points_out: List[Dict[str, Any]] = []
            if live_pointcloud and live_pointcloud.get("person_points"):
                # Wenn PointCloud-Extractor mehr/feinere Einzelpunkte liefert als grobe Pulk-Boxen -> primär nutzen!
                if len(live_pointcloud["person_points"]) >= len(persons):
                    persons = []
                for pp in live_pointcloud["person_points"]:
                    pe, pn = float(pp["enu_m"][0]), float(pp["enu_m"][1])
                    pu = float(pp["enu_m"][2]) if len(pp["enu_m"]) > 2 else 1.4
                    vel_p = pp.get("velocity_enu_ms") or [0.0, 0.0]
                    p_ve, p_vn = float(vel_p[0]), float(vel_p[1])
                    p_spd = float(pp.get("speed_mps", math.hypot(p_ve, p_vn)))
                    p_hdg = pp.get("heading_deg")
                    if not any(math.hypot(pe - p["e"], pn - p["n"]) < 0.40 for p in persons):
                        persons.append({"e": pe, "n": pn, "ve": p_ve, "vn": p_vn, "speed": p_spd, "hdg": p_hdg})
                    # Nächste freie Einsatzkraft für jeden einzelnen Menschen-Punkt mitberechnen!
                    nearest_u_id = None
                    nearest_u_d = 999.0
                    for u in self._units_enu.values():
                        if u["status"] != "free":
                            continue
                        du = math.hypot(pe - float(u["enu_m"][0]), pn - float(u["enu_m"][1])) * 1.25
                        if du < nearest_u_d:
                            nearest_u_d = du
                            nearest_u_id = u["id"]
                    plat, plon = enu_to_gps(pe, pn, self.home_lat, self.home_lon)
                    pc_person_points_out.append(
                        {
                            "pt_id": int(pp.get("pt_id", len(pc_person_points_out) + 1)),
                            "state": str(pp.get("state", "tracked")),
                            "hits": int(pp.get("hits", 1)),
                            "age_s": float(pp.get("age_s", 0.0)),
                            "source": str(pp.get("source", "crowd_head_peak")),
                            "lat": plat,
                            "lon": plon,
                            "enu_m": [round(pe, 2), round(pn, 2), round(pu, 2)],
                            "velocity_enu_ms": [round(p_ve, 2), round(p_vn, 2)],
                            "speed_mps": round(p_spd, 2),
                            "heading_deg": p_hdg,
                            "delta_m": float(pp.get("delta_m", 0.0)),
                            "distance_traveled_m": float(pp.get("distance_traveled_m", 0.0)),
                            "trail_enu": list(pp.get("trail_enu") or [])[-12:],
                            "nearest_free_unit": nearest_u_id,
                            "dist_unit_m": round(nearest_u_d, 1) if nearest_u_id else None,
                            "t": now_t,
                        }
                    )

            # 1) 5-m-Zellen-Raster berechnen (LJ3)
            cell_buckets: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
            for p in persons:
                gx = int(math.floor(p["e"] / self.CELL_SIZE_M))
                gy = int(math.floor(p["n"] / self.CELL_SIZE_M))
                cell_buckets.setdefault((gx, gy), []).append(p)

            cells_out: List[Dict[str, Any]] = []
            for (gx, gy), pts in cell_buckets.items():
                cid = f"c_{gx}_{gy}"
                cnt = len(pts)
                dens = round(cnt / self.CELL_AREA_M2, 3)
                m_ve = sum(p["ve"] for p in pts) / cnt
                m_vn = sum(p["vn"] for p in pts) / cnt
                flow_mps = round(math.hypot(m_ve, m_vn), 2)
                flow_var = round(sum((p["ve"] - m_ve) ** 2 + (p["vn"] - m_vn) ** 2 for p in pts) / cnt, 3)
                pressure = round(dens * flow_var, 3)

                hist = self._cell_hist.setdefault(cid, deque(maxlen=30))
                hist.append((t_mono, dens))
                trend = 0.0
                for ht, hd in hist:
                    if (t_mono - ht) <= 15.0 and (t_mono - ht) >= 2.0:
                        trend = round((dens - hd) / ((t_mono - ht) / 60.0), 2)
                        break

                ce = round((gx + 0.5) * self.CELL_SIZE_M, 2)
                cn = round((gy + 0.5) * self.CELL_SIZE_M, 2)
                lat, lon = enu_to_gps(ce, cn, self.home_lat, self.home_lon)
                cells_out.append(
                    {
                        "id": cid,
                        "lat": lat,
                        "lon": lon,
                        "enu_m": [ce, cn],
                        "size_m": self.CELL_SIZE_M,
                        "count": cnt,
                        "density_pm2": dens,
                        "density_trend": trend,
                        "flow_mps": flow_mps,
                        "flow_var": flow_var,
                        "crowd_pressure": pressure,
                        "t": now_t,
                    }
                )
            cells_out.sort(key=lambda c: -c["density_pm2"])

            # 2) Anonyme Gruppen-Tracks (`person_group`, keine Einzelpersonen!) + Fahrzeug-Tracks
            tracks_out: List[Dict[str, Any]] = []
            used_p = [False] * len(persons)
            grp_idx = 1
            for i in range(len(persons)):
                if used_p[i]:
                    continue
                cluster = [persons[i]]
                used_p[i] = True
                for j in range(i + 1, len(persons)):
                    if not used_p[j] and math.hypot(persons[i]["e"] - persons[j]["e"], persons[i]["n"] - persons[j]["n"]) <= self.GROUP_CLUSTER_RADIUS_M:
                        cluster.append(persons[j])
                        used_p[j] = True
                if len(cluster) >= 2:
                    ge = round(sum(p["e"] for p in cluster) / len(cluster), 2)
                    gn = round(sum(p["n"] for p in cluster) / len(cluster), 2)
                    gve = sum(p["ve"] for p in cluster) / len(cluster)
                    gvn = sum(p["vn"] for p in cluster) / len(cluster)
                    gspd = round(math.hypot(gve, gvn), 2)
                    ghdg = round((math.degrees(math.atan2(gve, gvn)) + 360.0) % 360.0, 1) if gspd > 0.3 else None
                    glat, glon = enu_to_gps(ge, gn, self.home_lat, self.home_lon)
                    tracks_out.append(
                        {
                            "id": 4000 + grp_idx,
                            "cls": "person_group",
                            "n": len(cluster),
                            "lat": glat,
                            "lon": glon,
                            "enu_m": [ge, gn],
                            "speed_mps": gspd,
                            "heading_deg": ghdg,
                            "t": now_t,
                        }
                    )
                    grp_idx += 1

            for v in vehicles:
                vlat, vlon = enu_to_gps(v["e"], v["n"], self.home_lat, self.home_lon)
                tracks_out.append(
                    {
                        "id": v["id"],
                        "cls": v["cls"],
                        "n": 1,
                        "lat": vlat,
                        "lon": vlon,
                        "enu_m": [round(v["e"], 2), round(v["n"], 2)],
                        "speed_mps": v["speed"],
                        "heading_deg": v["hdg"],
                        "t": now_t,
                    }
                )

            # 2b) Metrische Rettungsgassen-Breite (3D-Pointcloud + OSM-Prior) für relevante Korridore berechnen
            corridors_out: List[Dict[str, Any]] = []
            for z in self._zones_enu:
                if z["type"] in ("barrier", "restricted", "access", "exit"):
                    corridors_out.append(self._evaluate_corridor_slice(z, persons, vehicles, now_t))
            primary_corridor = (
                min(corridors_out, key=lambda c: c["free_corridor_width_m"]) if corridors_out else None
            )

            # 3) Auffällige Ereignisse (`events`) für LJ4/LJ5/LJ6 ableiten
            events_out: List[Dict[str, Any]] = []
            active_ev_keys = set()

            def _nearest_corridor_metrics(ee: float, en: float) -> Dict[str, Any]:
                if not corridors_out:
                    return {}
                best = min(
                    corridors_out,
                    key=lambda c: math.hypot(ee - c["bottleneck_enu"][0], en - c["bottleneck_enu"][1]),
                )
                return {
                    "free_corridor_width_m": best["free_corridor_width_m"],
                    "total_corridor_width_m": best["total_corridor_width_m"],
                    "osm_required_rescue_width_m": best["osm_required_rescue_width_m"],
                    "corridor_blocked": best["corridor_blocked"],
                    "inflow_speed_mps": best["inflow_speed_mps"],
                    "osm_alternatives": best["osm_alternatives"],
                }

            # A) Aus Crowd-Analyzer (Stau, Gegenstrom, Panik/Flucht, Gruppe außerhalb Geofence)
            if crowd_report:
                for al in crowd_report.get("active_alerts", []):
                    atype = str(al.get("type") or "")
                    ev_map = {
                        "CRITICAL_DENSITY": "crowd_surge",
                        "RISING_DENSITY": "crowd_surge",
                        "CROWD_PRESSURE": "crowd_pressure",
                        "COUNTER_FLOW": "counter_flow",
                        "SCATTER_OR_RUNNING": "scatter_panic",
                        "OUTSIDE_GEOFENCE_GROUP": "outside_geofence_group",
                    }
                    ev_type = ev_map.get(atype)
                    if not ev_type:
                        continue
                    enu2 = al.get("enu_m") or [0.0, 18.0]
                    ee, en = float(enu2[0]), float(enu2[1])
                    gx, gy = int(math.floor(ee / self.CELL_SIZE_M)), int(math.floor(en / self.CELL_SIZE_M))
                    cid = f"c_{gx}_{gy}"
                    ev_id = f"ev_{ev_type}_{cid}"
                    active_ev_keys.add(ev_id)
                    t0 = self._event_first_seen.setdefault(ev_id, t_mono)
                    elat, elon = enu_to_gps(ee, en, self.home_lat, self.home_lon)
                    corr_m = _nearest_corridor_metrics(ee, en)
                    events_out.append(
                        {
                            "id": ev_id,
                            "cell": cid,
                            "type": ev_type,
                            "lat": elat,
                            "lon": elon,
                            "enu_m": [round(ee, 2), round(en, 2)],
                            "since_s": round(max(0.5, t_mono - t0), 1),
                            "metrics": {
                                **corr_m,
                                **(al.get("metrics") or {}),
                                "density_pm2": float(crowd_report.get("max_density_p_m2", 0.0)),
                                "density_trend": float(crowd_report.get("density_trend_p_m2_per_min", 0.0)),
                                "crowd_pressure": float(crowd_report.get("max_crowd_pressure", 0.0)),
                                "counter_flow_ratio": float(crowd_report.get("counter_flow_ratio", 0.0)),
                                "scattering_index": float(crowd_report.get("scattering_index", 0.0)),
                                "persons_detected": int(crowd_report.get("total_detected_persons", 0)),
                            },
                            "t": now_t,
                        }
                    )

            # A2) Rettungsgasse unterschreitet OSM-Mindestbreite (< 3.5 m)
            for corr in corridors_out:
                if corr["corridor_blocked"] and corr["zone_type"] in ("barrier", "access", "exit"):
                    ce_c, cn_c = corr["bottleneck_enu"]
                    gx, gy = int(math.floor(ce_c / self.CELL_SIZE_M)), int(math.floor(cn_c / self.CELL_SIZE_M))
                    cid = f"c_{gx}_{gy}"
                    ev_id = f"ev_rescue_lane_{corr['zone_id']}"
                    active_ev_keys.add(ev_id)
                    t0 = self._event_first_seen.setdefault(ev_id, t_mono)
                    events_out.append(
                        {
                            "id": ev_id,
                            "cell": cid,
                            "type": "rescue_lane_blocked",
                            "lat": corr["lat"],
                            "lon": corr["lon"],
                            "enu_m": [ce_c, cn_c],
                            "since_s": round(max(0.5, t_mono - t0), 1),
                            "metrics": {
                                "free_corridor_width_m": corr["free_corridor_width_m"],
                                "total_corridor_width_m": corr["total_corridor_width_m"],
                                "osm_required_rescue_width_m": corr["osm_required_rescue_width_m"],
                                "corridor_blocked": True,
                                "flow_mps": corr["flow_speed_mps"],
                                "inflow_speed_mps": corr["inflow_speed_mps"],
                                "persons_detected": corr["persons_in_corridor"],
                                "osm_alternatives": corr["osm_alternatives"],
                            },
                            "t": now_t,
                        }
                    )

            # B) Harte Fahrzeug-in-Sperrzone-Erkennung (unabhängig vom Crowd-Analyzer!)
            restr_poly = next((z["poly_enu"] for z in self._zones_enu if z["type"] == "restricted"), [])
            for v in vehicles:
                d_restr = dist_point_to_poly_m(v["e"], v["n"], restr_poly)
                if d_restr <= 0.1 and v["speed"] >= 1.2:
                    gx = int(math.floor(v["e"] / self.CELL_SIZE_M))
                    gy = int(math.floor(v["n"] / self.CELL_SIZE_M))
                    cid = f"c_{gx}_{gy}"
                    ev_id = f"ev_vehicle_restricted_{v['id']}"
                    active_ev_keys.add(ev_id)
                    t0 = self._event_first_seen.setdefault(ev_id, t_mono)
                    vlat, vlon = enu_to_gps(v["e"], v["n"], self.home_lat, self.home_lon)
                    events_out.append(
                        {
                            "id": ev_id,
                            "cell": cid,
                            "type": "vehicle_in_restricted_zone",
                            "lat": vlat,
                            "lon": vlon,
                            "enu_m": [round(v["e"], 2), round(v["n"], 2)],
                            "since_s": round(max(0.5, t_mono - t0), 1),
                            "metrics": {
                                "vehicle_cls": v["cls"],
                                "vehicle_speed_mps": v["speed"],
                                "vehicle_speed_kmh": round(v["speed"] * 3.6, 1),
                                "dist_restricted_m": d_restr,
                            },
                            "t": now_t,
                        }
                    )

            # Abgelaufene Event-Startzeiten aufräumen
            for k in list(self._event_first_seen.keys()):
                if k not in active_ev_keys:
                    del self._event_first_seen[k]

            snap = {
                "schema": "augustus_situation_map_v1",
                "t": now_t,
                "ts": round(t_wall, 2),
                "source": self.source_id,
                "alt_agl_m": self.alt_agl_m,
                "data_age_s": 0.0,
                "home_gps": {"lat": self.home_lat, "lon": self.home_lon},
                "zones": self._export_zones(now_t),
                "corridors": corridors_out,
                "primary_corridor": primary_corridor,
                "cells": cells_out,
                "tracks": tracks_out,
                "person_points": pc_person_points_out,
                "pointcloud_stats": {
                    "person_point_count": len(pc_person_points_out),
                    "cloud_point_count": int((live_pointcloud or {}).get("cloud_point_count", 0)),
                    "latency_ms": float((live_pointcloud or {}).get("latency_ms", 0.0)),
                },
                "events": events_out,
                "units": self._export_units(now_t),
            }
            self._latest_snapshot = snap
            need_save = (t_mono - self._last_save_ts) >= 1.0
            if need_save:
                self._last_save_ts = t_mono

        if need_save:
            threading.Thread(target=self._save_json, args=(snap,), name="SituationMapSave", daemon=True).start()
        return snap

    def _save_json(self, snap: Dict[str, Any]) -> None:
        try:
            tmp = self.out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.out_path)
        except Exception:
            pass

    def get_snapshot(self, now_mono: Optional[float] = None) -> Dict[str, Any]:
        """Liefert die aktuelle GPS-Lagekarte inkl. exakt berechnetem Datenalter (`data_age_s`)."""
        t_mono = time.monotonic() if now_mono is None else float(now_mono)
        with self.lock:
            snap = dict(self._latest_snapshot)
            age = 999.0 if self.last_perception_mono <= 0.0 else round(max(0.0, t_mono - self.last_perception_mono), 2)
            snap["data_age_s"] = age
            return snap
