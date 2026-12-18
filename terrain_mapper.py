"""
Augustus Aerial — Geländekartierung für statische Kameras (`terrain_mapper.py`)
==============================================================================
Baut aus der metrischen Tiefenkarte (Depth Anything V2) + EXAKTER Kamerapose (`camera_model.py`) eine
persistente Höhenkarte (Digital Surface Model, 2.5D) der Szene: Boden, Buden, Gebäude, Bäume.

Warum das funktioniert (und die Einzelbild-Rekonstruktion vorher nicht):
  1. Skalenkalibrierung über die Bodenebene. Das Tiefennetz liefert Meter nur ungefähr. Für jedes Pixel
     unter dem Horizont kennt die Geometrie die Tiefe, die es HÄTTE, wenn dort Boden läge (`t_ground`).
     Alles was höher als der Boden ist, ist näher (Verhältnis < 1). Boden-Pixel bilden daher die OBERE
     Kante der Verhältnis-Verteilung → robuste Skala `s = P80(pred / t_ground)` (zeitlich geglättet).
  2. Höhe über Boden je Pixel: `z = h_cam + up·d/s`, Position aus Strahl × Tiefe.
  3. Zeitliche Fusion pro Zelle: Strukturen sind statisch, Menschen bewegen sich. Das 35. Perzentil der
     Höhe über die Zeit lässt Passanten verschwinden und hält Buden/Häuser/Bäume.

Grenzen (ehrlich): Nur sichtbare Oberflächen (Vorderseiten/Dächer), keine Rückseiten. Tiefe wird vom Netz bei
80 m gekappt → ferne Fassaden fehlen. Die absolute Skala hängt an der angegebenen Kamerahöhe.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from camera_model import CameraModel

STRUCT_MIN_H_M = 2.4      # ab dieser Höhe (über Boden) gilt eine Zelle als Struktur (Menschen ≤ ~2 m)
BUILDING_MIN_H_M = 5.0    # darüber: Gebäude, darunter: Bude/Stand
MAX_DEPTH_TRUST_M = 74.0  # Netz kappt bei 80 m → Pixel nahe der Kappung sind unbrauchbar


class TerrainMapper:
    """Akkumuliert eine Höhenkarte einer festen Kamera in Zellen der Größe `cell_m` (Welt-ENU, Kamera bei 0,0)."""

    GRID_W, GRID_H = 192, 108
    MIN_HITS = 3
    MAX_RANGE_M = 105.0
    HIST = 14                       # Zeitfenster je Zelle

    def __init__(self, cell_m: float = 2.0) -> None:
        self.cell_m = float(cell_m)
        self._lock = threading.RLock()
        self._cells: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._frames = 0
        self._rev = 0
        self._pose_sig: Optional[Tuple[float, float, float]] = None
        self._scale: Optional[float] = None   # Netz-Skala s (Tiefe_netz = s · Tiefe_real)
        self.last_scale_obs: Optional[float] = None

    def reset(self) -> None:
        with self._lock:
            self._cells.clear()
            self._frames = 0
            self._rev += 1
            self._pose_sig = None
            self._scale = None
            self.last_scale_obs = None

    @property
    def revision(self) -> int:
        return self._rev

    @property
    def scale(self) -> Optional[float]:
        return self._scale

    def stats(self) -> Dict[str, Any]:
        ground, structs = self.export()
        return {
            "frames": self._frames,
            "ground_cells": len(ground),
            "struct_cells": len(structs),
            "depth_scale": None if self._scale is None else round(self._scale, 3),
        }

    # ------------------------------------------------------------------------------------------
    def update_depth(
        self,
        cam: CameraModel,
        depth_map: np.ndarray,
        aerial_map: Optional[np.ndarray] = None,
        aerial_list: Optional[List[str]] = None,
    ) -> None:
        """Eine Tiefenbeobachtung (Meter, beliebige Auflösung, volles Bild) einarbeiten."""
        if depth_map is None or depth_map.size == 0:
            return
        sig = (round(cam.height_m, 2), round(cam.pitch_deg, 2), round(cam.fov_h_deg, 2))
        gw, gh = self.GRID_W, self.GRID_H
        d_net = cv2.resize(depth_map.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)

        us = (np.arange(gw, dtype=np.float64) + 0.5) * (cam.width_px / gw)
        vs = (np.arange(gh, dtype=np.float64) + 0.5) * (cam.height_px / gh)
        uu, vv = np.meshgrid(us, vs)
        right_r, fwd_r, up_r = cam.ray_components(uu, vv)

        # --- 1) Skala aus der Bodenebene ---------------------------------------------------------
        with np.errstate(divide="ignore", invalid="ignore"):
            t_ground = np.where(up_r < -1e-4, -cam.height_m / up_r, np.inf)
        sel = (vv > cam.horizon_v_px + 20.0) & (t_ground > 8.0) & (t_ground < 62.0) & (d_net < MAX_DEPTH_TRUST_M)
        scale_obs: Optional[float] = None
        if int(sel.sum()) >= 400:
            ratio = d_net[sel] / t_ground[sel]
            scale_obs = float(np.percentile(ratio, 80.0))
            self.last_scale_obs = scale_obs

        with self._lock:
            if self._pose_sig is not None and self._pose_sig != sig:
                self._cells.clear()
                self._frames = 0
                self._scale = None
            self._pose_sig = sig
            if scale_obs is not None and 0.25 <= scale_obs <= 4.0:
                self._scale = scale_obs if self._scale is None else 0.85 * self._scale + 0.15 * scale_obs
            s = self._scale
        if s is None:
            return

        # --- 2) Weltpunkte & Höhe über Boden -----------------------------------------------------
        d_m = d_net / s
        valid = (d_net < MAX_DEPTH_TRUST_M) & (d_m > 3.0)
        r_w = right_r * d_m
        f_w = fwd_r * d_m
        z_w = cam.height_m + up_r * d_m
        e_w, n_w = cam._to_enu(r_w, f_w)
        rng = np.hypot(r_w, f_w)
        valid &= (rng < self.MAX_RANGE_M) & (z_w > -3.0) & (z_w < 60.0)
        if not np.any(valid):
            return

        tree_pix = np.zeros((gh, gw), dtype=bool)
        if aerial_map is not None and aerial_list:
            lab = cv2.resize(aerial_map.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST)
            tree_ids = [i for i, n in enumerate(aerial_list) if str(n) in ("tree_single", "vegetation")]
            if tree_ids:
                tree_pix = np.isin(lab, tree_ids)

        # --- 3) Je Zelle: robuste Höhe dieses Frames (85. Perzentil über die Pixel der Zelle) -----
        cs = self.cell_m
        ix = np.floor(e_w[valid] / cs).astype(np.int64)
        iy = np.floor(n_w[valid] / cs).astype(np.int64)
        zz = z_w[valid]
        tr = tree_pix[valid]
        key = (ix + 4096) * 8192 + (iy + 4096)
        order = np.argsort(key, kind="stable")
        key_s, z_s, tr_s, ix_s, iy_s = key[order], zz[order], tr[order], ix[order], iy[order]
        bounds = np.nonzero(np.diff(key_s))[0] + 1
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(key_s)]])

        frame_obs: List[Tuple[Tuple[int, int], float, float]] = []
        for a, b in zip(starts.tolist(), ends.tolist()):
            if b - a < 2:
                continue
            frame_obs.append(((int(ix_s[a]), int(iy_s[a])), float(np.percentile(z_s[a:b], 85.0)), float(tr_s[a:b].mean())))

        with self._lock:
            self._frames += 1
            for k, h85, tfrac in frame_obs:
                rec = self._cells.get(k)
                if rec is None:
                    rec = {"hs": [], "tree": [], "hits": 0}
                    self._cells[k] = rec
                rec["hs"].append(h85)
                rec["tree"].append(tfrac)
                if len(rec["hs"]) > self.HIST:
                    del rec["hs"][0]
                    del rec["tree"][0]
                rec["hits"] += 1
            self._rev += 1

    def height_grid(self, cam: CameraModel, depth_map: np.ndarray) -> Optional[np.ndarray]:
        """
        Höhe über Boden (m) je Rasterpixel (GRID_H × GRID_W) aus der aktuellen Tiefenkarte mit der gelernten
        Skala. Dient als Plausibilitätsprobe: Ein Kopf muss auf ~1.0–2.4 m Höhe liegen – Lichterketten an Dächern,
        Riesenrad oder Fassaden liegen deutlich höher. NaN = unbekannt.
        """
        s = self._scale
        if s is None or depth_map is None or depth_map.size == 0:
            return None
        gw, gh = self.GRID_W, self.GRID_H
        d_net = cv2.resize(depth_map.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        us = (np.arange(gw, dtype=np.float64) + 0.5) * (cam.width_px / gw)
        vs = (np.arange(gh, dtype=np.float64) + 0.5) * (cam.height_px / gh)
        uu, vv = np.meshgrid(us, vs)
        _r, _f, up_r = cam.ray_components(uu, vv)
        z = cam.height_m + up_r * (d_net / s)
        z[d_net >= MAX_DEPTH_TRUST_M] = np.nan
        return z.astype(np.float32)

    # ------------------------------------------------------------------------------------------
    def export(self) -> Tuple[Set[Tuple[int, int]], Dict[Tuple[int, int], Dict[str, Any]]]:
        """(Bodenzellen, Strukturzellen). Struktur = zeitlich stabil höher als STRUCT_MIN_H_M."""
        ground: Set[Tuple[int, int]] = set()
        structs: Dict[Tuple[int, int], Dict[str, Any]] = {}
        with self._lock:
            for k, rec in self._cells.items():
                if rec["hits"] < self.MIN_HITS:
                    continue
                h_stable = float(np.percentile(rec["hs"], 35.0))   # Passanten (bewegt) fallen heraus
                if h_stable >= STRUCT_MIN_H_M:
                    if float(np.mean(rec["tree"])) >= 0.5 and h_stable >= 3.0:
                        kind = "tree"
                    elif h_stable >= BUILDING_MIN_H_M:
                        kind = "building"
                    else:
                        kind = "stall"
                    structs[k] = {"kind": kind, "h": round(min(h_stable, 45.0), 2), "hits": int(rec["hits"])}
                else:
                    ground.add(k)
        return ground, structs
