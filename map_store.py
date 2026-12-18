#!/usr/bin/env python3
"""
Phase 4.2 – Persistente Karten je Ort (`map_store.py`):
- Kodiert den Heimpunkt als 7-stelligen Geohash (`site_id`, ~150 m Zelle) -> `maps/<site_id>.json`.
- Lädt vorhandene Orts-Karten beim Start, lässt Zellen altern (Unsicherheit U steigt automatisch)
  und markiert alte Landmarken als `unconfirmed`.
- 2D-Landmarken-Abgleich (ICP / Translations-Schätzung bis ±5 m) korrigiert GPS-Tagesversatz!
- Erkennt echte Weltveränderungen (`MAP_CHANGE`, z. B. neues Auto oder umgestürzter Baum).
"""

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_GEOHASH_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"


def encode_geohash(lat: float, lon: float, precision: int = 7) -> str:
    """Reines Python Geohash-Encoding (7 Zeichen ≈ 150 m × 150 m)."""
    lat_lo, lat_hi = -90.0, 90.0
    lon_lo, lon_hi = -180.0, 180.0
    is_lon = True
    bit = 0
    ch = 0
    out: List[str] = []
    while len(out) < precision:
        if is_lon:
            mid = (lon_lo + lon_hi) * 0.5
            if lon >= mid:
                ch |= 1 << (4 - bit)
                lon_lo = mid
            else:
                lon_hi = mid
        else:
            mid = (lat_lo + lat_hi) * 0.5
            if lat >= mid:
                ch |= 1 << (4 - bit)
                lat_lo = mid
            else:
                lat_hi = mid
        is_lon = not is_lon
        if bit < 4:
            bit += 1
        else:
            out.append(_GEOHASH_BASE32[ch])
            bit = 0
            ch = 0
    return "".join(out)


class MapStore:
    """Persistente Orts-Karten (`maps/<site_id>.json`) inkl. 2D-Versatzkorrektur & MAP_CHANGE."""

    STATIC_ALIGN_CLASSES = {"building_wall", "building_roof", "tree_single", "power_pole", "pylon"}

    def __init__(self, maps_dir: str = "maps") -> None:
        self.maps_dir = Path(maps_dir)
        self.maps_dir.mkdir(parents=True, exist_ok=True)
        self.current_site_id: str = "default"
        self.alignment_offset_en: Tuple[float, float] = (0.0, 0.0)
        self._prior_cells: Dict[Tuple[int, int], str] = {}

    def site_id_for(self, lat: Optional[float], lon: Optional[float], namespace: str = "") -> str:
        if lat is None or lon is None or (abs(lat) < 1e-6 and abs(lon) < 1e-6):
            gh = "default"
        else:
            gh = encode_geohash(float(lat), float(lon), precision=7)
        ns = "".join(c for c in str(namespace or "").lower() if c.isalnum())
        return f"{ns}_{gh}" if ns else gh

    def save_site(self, world: Any, lat: Optional[float], lon: Optional[float], namespace: str = "") -> Path:
        sid = self.site_id_for(lat, lon, namespace=namespace)
        self.current_site_id = sid
        p = self.maps_dir / f"{sid}.json"
        with world.lock:
            grid_dump = [
                [gx, gy, v.get("label"), v.get("z_m", 0.0), v.get("max_obs_z", 0.0), v.get("ugv_cost", 2.0), v.get("log_odds", 0.0), v.get("views", 1)]
                for (gx, gy), v in list(world._grid.items())[:8000]
            ]
            lms_dump = [
                {
                    "label": lm["label"],
                    "category": lm["category"],
                    "enu_m": lm["enu_m"],
                    "width_m": lm.get("width_m"),
                    "height_m": lm.get("height_m"),
                    "conf": lm.get("conf", 0.65),
                    "observations": lm.get("observations", 1),
                }
                for lm in world._landmarks.values()
                if lm.get("category") != "dynamic"
            ]
        payload = {
            "site_id": sid,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "home_gps": {"lat": lat, "lon": lon},
            "grid": grid_dump,
            "static_landmarks": lms_dump,
        }
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
        return p

    def load_site(self, world: Any, lat: Optional[float], lon: Optional[float], namespace: str = "") -> Dict[str, Any]:
        sid = self.site_id_for(lat, lon, namespace=namespace)
        self.current_site_id = sid
        p = self.maps_dir / f"{sid}.json"
        if not p.exists():
            return {"ok": False, "site_id": sid, "loaded": False}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"ok": False, "site_id": sid, "error": str(exc)}

        now_m = time.monotonic()
        old_ts = now_m - 900.0  # Gealtert -> U steigt automatisch nach Phase 2.1!
        # MN1-Fix: ENU-Ursprungsversatz zwischen gespeichertem und neuem Heimpunkt berechnen!
        shift_e, shift_n = 0.0, 0.0
        saved_home = data.get("home_gps") or {}
        s_lat, s_lon = saved_home.get("lat"), saved_home.get("lon")
        if (
            lat is not None and lon is not None and s_lat is not None and s_lon is not None
            and abs(float(lat)) > 1e-6 and abs(float(s_lat)) > 1e-6
        ):
            shift_n = (float(s_lat) - float(lat)) * 111320.0
            shift_e = (float(s_lon) - float(lon)) * 111320.0 * math.cos(math.radians(float(lat)))
        shift_gx = int(round(shift_e / world.GRID_RES_M))
        shift_gy = int(round(shift_n / world.GRID_RES_M))

        loaded_cells = 0
        loaded_lms = 0
        self._prior_cells.clear()
        max_lms = int(getattr(world, "MAX_LANDMARKS", 220))
        with world.lock:
            for row in data.get("grid") or []:
                if len(row) < 8:
                    continue
                gx, gy, lbl, zm, maxz, cost, lo, views = row[:8]
                ck = (int(gx) + shift_gx, int(gy) + shift_gy)
                self._prior_cells[ck] = str(lbl)
                # MN1-Fix: setdefault statt Live-Zellen überschreiben + einheitliches _new_cell()-Schema!
                if ck not in world._grid:
                    if hasattr(world, "_new_cell"):
                        world._grid[ck] = world._new_cell(
                            label=str(lbl),
                            z_m=float(zm),
                            max_obs_z=float(maxz),
                            ugv_cost=float(cost),
                            log_odds=round(float(lo) * 0.6, 2),
                            views=int(views),
                            hits=2,
                            pose_sigma_m=3.0,
                            last_seen_ts=old_ts,
                            cls_conf=0.65,
                        )
                    else:
                        world._grid[ck] = {
                            "label": str(lbl),
                            "cls_p": {str(lbl): 0.65},
                            "z_m": float(zm),
                            "max_obs_z": float(maxz),
                            "ugv_cost": float(cost),
                            "log_odds": round(float(lo) * 0.6, 2),
                            "views": int(views),
                            "last_seen_ts": old_ts,
                            "pose_sigma_m": 3.0,
                            "hits": 2,
                        }
                    loaded_cells += 1
            for lm in data.get("static_landmarks") or []:
                if len(world._landmarks) >= max_lms:
                    break
                enu_shifted = [
                    round(float(lm["enu_m"][0]) + shift_e, 2),
                    round(float(lm["enu_m"][1]) + shift_n, 2),
                    round(float(lm["enu_m"][2]), 2),
                ]
                # Deduplizieren gegen bereits vorhandene Live-Landmarken gleicher Klasse (< 2.5 m)
                if any(
                    ex.get("label") == lm["label"]
                    and math.hypot(ex["enu_m"][0] - enu_shifted[0], ex["enu_m"][1] - enu_shifted[1]) < 2.5
                    for ex in world._landmarks.values()
                ):
                    continue
                wid = world._next_id
                world._next_id += 1
                world._landmarks[wid] = {
                    "id": wid,
                    "map_id": f"M{wid}",
                    "label": lm["label"],
                    "category": lm.get("category", "obstacle"),
                    "enu_m": enu_shifted,
                    "anchor_enu": list(enu_shifted[:2]),
                    "anchor_ts": old_ts,
                    "ema_d_front_m": None,
                    "width_m": lm.get("width_m"),
                    "height_m": lm.get("height_m"),
                    "roof_landing_enu": None,
                    "on_surface": None,
                    "occluded_by": None,
                    "raw_ve": 0.0,
                    "raw_vn": 0.0,
                    "ve_ms": 0.0,
                    "vn_ms": 0.0,
                    "speed_ms": 0.0,
                    "motion_state": "stationary",
                    "observations": int(lm.get("observations", 1)),
                    "conf": float(lm.get("conf", 0.55)),
                    "views_mask": 1,
                    "n_views": 1,
                    "unconfirmed": True,
                    "first_seen_ts": time.time() - 900.0,
                    "last_seen_ts": time.time() - 900.0,
                    "last_seen_mono": old_ts,
                }
                loaded_lms += 1
            if loaded_cells or loaded_lms:
                world._grid_version = getattr(world, "_grid_version", 0) + 1
        return {"ok": True, "site_id": sid, "loaded": True, "cells": loaded_cells, "landmarks": loaded_lms}

    def align_2d_offset(self, world: Any, max_shift_m: float = 5.0) -> Tuple[float, float, int]:
        """
        2D-Translations-ICP zwischen frisch beobachteten und gespeicherten statischen Landmarken (±5 m GPS-Drift!).
        Gibt (de_m, dn_m, matched_pairs) zurück.
        """
        now_m = time.monotonic()
        with world.lock:
            fresh = [
                lm for lm in world._landmarks.values()
                if lm.get("label") in self.STATIC_ALIGN_CLASSES and not lm.get("unconfirmed") and (now_m - lm["last_seen_mono"]) < 20.0
            ]
            prior = [
                lm for lm in world._landmarks.values()
                if lm.get("label") in self.STATIC_ALIGN_CLASSES and lm.get("unconfirmed")
            ]
        if not fresh or not prior:
            return 0.0, 0.0, 0
        des: List[float] = []
        dns: List[float] = []
        for f in fresh:
            best = None
            best_d = max_shift_m
            for p in prior:
                if p["label"] != f["label"]:
                    continue
                d = math.hypot(f["enu_m"][0] - p["enu_m"][0], f["enu_m"][1] - p["enu_m"][1])
                if d <= best_d:
                    best_d = d
                    best = p
            if best is not None:
                des.append(best["enu_m"][0] - f["enu_m"][0])
                dns.append(best["enu_m"][1] - f["enu_m"][1])
        if not des:
            return 0.0, 0.0, 0
        des.sort()
        dns.sort()
        mid = len(des) // 2
        de_med = round(des[mid], 2)
        dn_med = round(dns[mid], 2)
        self.alignment_offset_en = (de_med, dn_med)
        return de_med, dn_med, len(des)

    def detect_map_changes(self, world: Any, limit: int = 5) -> List[Dict[str, Any]]:
        """Erkennt Zellen, deren Klasse sich gegenüber der gespeicherten Ortskarte sicher geändert hat (`MAP_CHANGE`)."""
        if not self._prior_cells:
            return []
        changes: List[Dict[str, Any]] = []
        with world.lock:
            for ck, old_lbl in self._prior_cells.items():
                cur = world._grid.get(ck)
                if cur is None or cur.get("hits", 0) < 4:
                    continue
                new_lbl = str(cur.get("label", ""))
                if new_lbl != old_lbl and abs(float(cur.get("log_odds", 0.0))) >= 1.2:
                    changes.append(
                        {
                            "event_type": "MAP_CHANGE",
                            "enu_m": [round((ck[0] + 0.5) * world.GRID_RES_M, 1), round((ck[1] + 0.5) * world.GRID_RES_M, 1)],
                            "old_label": old_lbl,
                            "new_label": new_lbl,
                            "summary": f"Kartenänderung: {old_lbl} -> {new_lbl} bei ENU ({(ck[0]+0.5)*world.GRID_RES_M:.1f}, {(ck[1]+0.5)*world.GRID_RES_M:.1f})",
                        }
                    )
                    if len(changes) >= limit:
                        break
        return changes
