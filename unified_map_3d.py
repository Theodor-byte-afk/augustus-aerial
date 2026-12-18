"""
Augustus Aerial — Gemeinsame Ultraleichte 3D-JSON-Karte aus echter Kamera-Wahrnehmung
=====================================================================================
Schema: `augustus_map3d_lite_v1`

WICHTIG: Keine vorgefertigten Fake-Gebaeude! Die 3D-Karte wird ausschliesslich aus dem
aufgebaut, was die Kamera / Drohne tatsaechlich sieht:
  - Depth Anything V2 (metrische Tiefe je Pixel)
  - SegFormer ADE20K (Gebaeude/Huetten, Baeume, Zaeune, begehbare Strassen/Plaetze, Menschenmengen, Autos)
  - YOLO + Head-YOLO (praezise Fahrzeug-, Personen- & Kopf-Detektionen)

Kompaktes 3D-JSON-Format (typisch 2–10 KB roh, 1–3 KB Gzip):
  - `S.b`: Beobachtete 3D-Strukturen `[id, kind, e, n, z0, w, l, h, yaw]` (`building`, `stall`, `tree`, `barrier`)
  - `S.g`: Beobachtete begehbare Boden-/Platz-Zellen `[[ix, iy], ...]`
  - `S.z`: Optionale Sicherheitszonen (nur wenn konfiguriert)
  - `D.c`: Dynamische Crowd-Dichte-Zellen `[ix, iy, density_pm2, trend, vx, vy, conf, age_s]`
  - `D.p`: Dynamische 3D-Objekte `[id, cls_code, e, n, z, vx, vy]` (`head`, `person`, `car`, `van`, `truck`, `bus`)
  - `D.k`: Aktive Kameras & PTZ-Strahl `[cam_id, kind, e, n, z, yaw, pitch, fov, zoom, te, tn]`
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from camera_hub import CameraConfig, MultiCameraHub
from ptz_scheduler import ActivePTZScheduler
from situation_map import DEFAULT_HOME_LAT, DEFAULT_HOME_LON, point_in_poly_2d, utc_iso

CLS_CODES = {"head": 0, "person": 1, "car": 2, "van": 3, "truck": 4, "bus": 5, "lying": 6, "unit": 7}
CLS_NAMES = {v: k for k, v in CLS_CODES.items()}


def _fit_line_ransac_2d(
    pts: np.ndarray,
    inlier_thresh_m: float = 2.6,
    max_iters: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Robuster deterministischer 2D-RANSAC-Linienfit auf ENU-Punkten (N x 2).
    Gibt (inlier_mask, unit_dir_2d, mean_pt_2d) zurueck.
    """
    n = int(pts.shape[0])
    if n < 2:
        return np.ones(n, dtype=bool), np.array([1.0, 0.0], dtype=np.float64), pts.mean(axis=0)

    # Deterministische Paar-Auswahl fuer reproduzierbare 3D-Geometrie
    best_inliers = np.zeros(n, dtype=bool)
    best_count = 0
    step_i = max(1, n // 14)
    step_j = max(1, n // 10)
    tested = 0
    for i in range(0, n, step_i):
        for j in range(i + 1, n, step_j):
            if tested >= max_iters:
                break
            d = pts[j] - pts[i]
            norm = float(math.hypot(float(d[0]), float(d[1])))
            if norm < 1.5:
                continue
            tested += 1
            u = d / norm
            # Senkrechter Abstand jedes Punkts zur Geraden
            rel = pts - pts[i]
            perp = np.abs(rel[:, 0] * (-u[1]) + rel[:, 1] * u[0])
            mask = perp <= inlier_thresh_m
            cnt = int(mask.sum())
            if cnt > best_count:
                best_count = cnt
                best_inliers = mask
        if tested >= max_iters:
            break

    if best_count < 2:
        best_inliers = np.ones(n, dtype=bool)

    inlier_pts = pts[best_inliers]
    mean_pt = inlier_pts.mean(axis=0)
    centered = inlier_pts - mean_pt
    if centered.shape[0] >= 2:
        cov = np.cov(centered.T)
        if cov.ndim == 2:
            eigvals, eigvecs = np.linalg.eigh(cov)
            u = eigvecs[:, int(np.argmax(eigvals))]
            nrm = float(math.hypot(float(u[0]), float(u[1])))
            u = u / nrm if nrm > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        else:
            u = np.array([1.0, 0.0], dtype=np.float64)
    else:
        u = np.array([1.0, 0.0], dtype=np.float64)

    # Orientierung kanonisieren: ux >= 0 (oder uy > 0 bei ux == 0)
    if u[0] < 0 or (abs(u[0]) < 1e-6 and u[1] < 0):
        u = -u
    return best_inliers, u, mean_pt


def extract_oriented_structures_from_voxels(
    struct_voxels: Dict[Tuple[int, int], Dict[str, Any]],
    cell_size_m: float = 2.0,
    camera_en: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[List[List[Any]], List[Dict[str, Any]]]:
    """
    Wandelt rohe 2x2m-Struktur-Voxel in saubere, rotierte 3D-Strukturen (`yaw_deg != 0`) um:
      - Gebaeude: 8-Nachbarschaft -> iterativer RANSAC-Fassaden-Linienfit -> schraege 3D-Gebaeudekoerper
        mit exakter gemessener Vorderkante + realistischer Bautiefe weg von der Kamera.
      - Buden/Staende: orientierte Minimum-Area-Boxen (`cv2.minAreaRect`).
      - Baeume: zusammengefasste 3D-Baumkoerper.
    Gibt `(static_blocks, facade_descriptors)` zurueck.
    """
    if not struct_voxels:
        return [], []

    cs = float(cell_size_m)
    cam_e, cam_n = float(camera_en[0]), float(camera_en[1])

    # Nach Typ gruppieren
    by_kind: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {
        "building": {},
        "stall": {},
        "tree": {},
        "barrier": {},
    }
    for k, rec in struct_voxels.items():
        if rec.get("hits", 1) < 1:
            continue
        knd = str(rec.get("kind") or "building")
        if knd not in by_kind:
            knd = "building"
        by_kind[knd][k] = rec

    def _connected_components(vox_map: Dict[Tuple[int, int], Dict[str, Any]]) -> List[List[Tuple[int, int]]]:
        visited: set[Tuple[int, int]] = set()
        comps: List[List[Tuple[int, int]]] = []
        for start in vox_map.keys():
            if start in visited:
                continue
            comp: List[Tuple[int, int]] = []
            stack = [start]
            visited.add(start)
            while stack:
                cx_i, cy_i = stack.pop()
                comp.append((cx_i, cy_i))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nb = (cx_i + dx, cy_i + dy)
                        if nb in vox_map and nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
            comps.append(comp)
        return comps

    blocks: List[List[Any]] = []
    descriptors: List[Dict[str, Any]] = []
    b_idx = 0

    # 1) Gebaeude: Kamera-zugewandte Vorderkante (Azimut-Silhouette) -> iterativer RANSAC-Fassaden-Fit
    # Dadurch werden dicke, radiale Voxel-Baender NICHT in gestapelte Doppelwaende zerschnitten,
    # sondern als echte, nicht-ueberlappende schraege Gebaeudefluegel rekonstruiert!
    for comp in _connected_components(by_kind["building"]):
        if len(comp) < 2:
            continue
        pts_raw = np.array([((ix + 0.5) * cs, (iy + 0.5) * cs) for ix, iy in comp], dtype=np.float64)
        hs_raw = np.array([float(by_kind["building"][k]["h"]) for k in comp], dtype=np.float64)

        # Wenn der Cluster gross ist, zuerst je 2.5°-Azimut-Sektor von der Kamera den naechsten Punkt
        # (= sichtbare Fassaden-Vorderkante) + Sektor-Maximalhoehe extrahieren.
        if len(comp) >= 12:
            d_e = pts_raw[:, 0] - cam_e
            d_n = pts_raw[:, 1] - cam_n
            az_bins = np.floor(np.degrees(np.arctan2(d_e, d_n)) / 2.5).astype(np.int32)
            dists = np.hypot(d_e, d_n)
            front_pts_list: List[np.ndarray] = []
            front_hs_list: List[float] = []
            for b_az in np.unique(az_bins):
                m = az_bins == b_az
                idxs = np.where(m)[0]
                near_i = idxs[int(np.argmin(dists[idxs]))]
                front_pts_list.append(pts_raw[near_i])
                front_hs_list.append(float(np.percentile(hs_raw[idxs], 80)))
            pts_all = np.array(front_pts_list, dtype=np.float64)
            hs_all = np.array(front_hs_list, dtype=np.float64)
        else:
            pts_all = pts_raw
            hs_all = hs_raw

        rem_idx = np.arange(pts_all.shape[0])
        seg_count = 0
        while rem_idx.size >= 3 and seg_count < 5:
            sub_pts = pts_all[rem_idx]
            sub_hs = hs_all[rem_idx]
            inliers, u, mean_pt = _fit_line_ransac_2d(sub_pts, inlier_thresh_m=max(2.6, cs * 1.5))
            if int(inliers.sum()) < 3:
                break

            inl_pts = sub_pts[inliers]
            inl_hs = sub_hs[inliers]
            v = np.array([-u[1], u[0]], dtype=np.float64)  # Normale

            # Projektion entlang Fassade (t) und senkrecht zur Fassade (s)
            rel = inl_pts - mean_pt
            t_proj = rel @ u
            s_proj = rel @ v

            # Ausreisser an den Enden trimmen (4% / 96%)
            t_min = float(np.percentile(t_proj, 4)) - cs * 0.45
            t_max = float(np.percentile(t_proj, 96)) + cs * 0.45
            width_m = max(cs * 1.5, min(52.0, t_max - t_min))
            t_mid = 0.5 * (t_min + t_max)

            # Normale v so ausrichten, dass sie WEG von der Kamera zeigt (in die Gebaeudetiefe hinein)
            mid_on_line = mean_pt + t_mid * u
            cam_vec = mid_on_line - np.array([cam_e, cam_n], dtype=np.float64)
            if float(cam_vec @ v) < 0.0:
                v = -v
                s_proj = -s_proj

            # Vorderkante an der gemessenen Fassadenfront verankern, dahinter realistische Bautiefe extrudieren
            s_front = float(np.percentile(s_proj, 20)) - cs * 0.25
            s_back_meas = float(np.percentile(s_proj, 85)) + cs * 0.25
            meas_depth = max(cs, s_back_meas - s_front)
            depth_m = max(meas_depth, min(15.0, max(10.0, width_m * 0.30)))

            center_2d = mean_pt + t_mid * u + (s_front + 0.5 * depth_m) * v
            front_start = mean_pt + t_min * u + s_front * v
            front_end = mean_pt + t_max * u + s_front * v

            h_m = float(np.clip(np.percentile(inl_hs, 75), 5.0, 26.0))
            yaw_deg = float(math.degrees(math.atan2(float(u[1]), float(u[0]))))
            dist_cam = float(math.hypot(float(mid_on_line[0] - cam_e), float(mid_on_line[1] - cam_n)))

            bid = f"bld_{b_idx:02d}"
            b_idx += 1
            blocks.append([
                bid,
                "building",
                round(float(center_2d[0]), 2),
                round(float(center_2d[1]), 2),
                0.0,
                round(width_m, 2),
                round(depth_m, 2),
                round(h_m, 2),
                round(yaw_deg, 1),
            ])
            descriptors.append({
                "id": bid,
                "kind": "building",
                "facade_start_enu": [round(float(front_start[0]), 1), round(float(front_start[1]), 1)],
                "facade_end_enu": [round(float(front_end[0]), 1), round(float(front_end[1]), 1)],
                "center_enu": [round(float(center_2d[0]), 1), round(float(center_2d[1]), 1)],
                "width_m": round(width_m, 1),
                "measured_depth_m": round(meas_depth, 1),
                "extruded_depth_m": round(depth_m, 1),
                "height_m": round(h_m, 1),
                "yaw_deg": round(yaw_deg, 1),
                "dist_from_cam_m": round(dist_cam, 1),
                "voxels": int(inliers.sum()),
            })

            rem_idx = rem_idx[~inliers]
            seg_count += 1

    # 2) Buden / Marktstaende: orientierte Minimum-Area-Boxen
    s_idx = 0
    for comp in _connected_components(by_kind["stall"]):
        pts_c = np.array([((ix + 0.5) * cs, (iy + 0.5) * cs) for ix, iy in comp], dtype=np.float32)
        hs_c = np.array([float(by_kind["stall"][k]["h"]) for k in comp], dtype=np.float64)
        h_m = float(np.clip(np.percentile(hs_c, 75), 2.6, 5.2))
        if len(comp) >= 3:
            (ce, cn), (rw, rl), ang = cv2.minAreaRect(pts_c)
            w_m = max(cs * 1.1, min(24.0, float(rw) + cs * 0.6))
            l_m = max(cs * 1.1, min(14.0, float(rl) + cs * 0.6))
            yaw_deg = float(ang)
        else:
            ce = float(pts_c[:, 0].mean())
            cn = float(pts_c[:, 1].mean())
            w_m = max(cs * 1.1, float(pts_c[:, 0].max() - pts_c[:, 0].min()) + cs * 0.9)
            l_m = max(cs * 1.1, float(pts_c[:, 1].max() - pts_c[:, 1].min()) + cs * 0.9)
            yaw_deg = 0.0
        sid = f"st_{s_idx:02d}"
        s_idx += 1
        blocks.append([sid, "stall", round(ce, 2), round(cn, 2), 0.0, round(w_m, 2), round(l_m, 2), round(h_m, 2), round(yaw_deg, 1)])
        descriptors.append({
            "id": sid,
            "kind": "stall",
            "center_enu": [round(ce, 1), round(cn, 1)],
            "width_m": round(w_m, 1),
            "depth_m": round(l_m, 1),
            "height_m": round(h_m, 1),
            "yaw_deg": round(yaw_deg, 1),
            "dist_from_cam_m": round(math.hypot(ce - cam_e, cn - cam_n), 1),
            "voxels": len(comp),
        })

    # 3) Baeume: zusammengefasste Cluster
    t_idx = 0
    for comp in _connected_components(by_kind["tree"]):
        pts_c = np.array([((ix + 0.5) * cs, (iy + 0.5) * cs) for ix, iy in comp], dtype=np.float64)
        hs_c = np.array([float(by_kind["tree"][k]["h"]) for k in comp], dtype=np.float64)
        ce, cn = float(pts_c[:, 0].mean()), float(pts_c[:, 1].mean())
        span = max(float(pts_c[:, 0].max() - pts_c[:, 0].min()), float(pts_c[:, 1].max() - pts_c[:, 1].min())) + cs
        diam = float(np.clip(span, 2.8, 12.0))
        h_m = float(np.clip(np.percentile(hs_c, 85), 3.5, 22.0))
        tid = f"tree_{t_idx:02d}"
        t_idx += 1
        blocks.append([tid, "tree", round(ce, 2), round(cn, 2), 0.0, round(diam, 2), round(diam, 2), round(h_m, 2), 0.0])
        descriptors.append({
            "id": tid,
            "kind": "tree",
            "center_enu": [round(ce, 1), round(cn, 1)],
            "diameter_m": round(diam, 1),
            "height_m": round(h_m, 1),
            "dist_from_cam_m": round(math.hypot(ce - cam_e, cn - cam_n), 1),
            "voxels": len(comp),
        })

    # 4) Barrieren
    bar_idx = 0
    for comp in _connected_components(by_kind["barrier"]):
        pts_c = np.array([((ix + 0.5) * cs, (iy + 0.5) * cs) for ix, iy in comp], dtype=np.float32)
        hs_c = np.array([float(by_kind["barrier"][k]["h"]) for k in comp], dtype=np.float64)
        ce, cn = float(pts_c[:, 0].mean()), float(pts_c[:, 1].mean())
        h_m = float(np.clip(np.percentile(hs_c, 75), 1.1, 3.0))
        if len(comp) >= 3:
            (ce, cn), (rw, rl), ang = cv2.minAreaRect(pts_c)
            w_m = max(1.2, float(rw) + cs * 0.4)
            l_m = max(0.8, float(rl) + cs * 0.4)
            yaw_deg = float(ang)
        else:
            w_m, l_m, yaw_deg = cs, cs, 0.0
        barid = f"bar_{bar_idx:02d}"
        bar_idx += 1
        blocks.append([barid, "barrier", round(ce, 2), round(cn, 2), 0.0, round(w_m, 2), round(l_m, 2), round(h_m, 2), round(yaw_deg, 1)])

    return blocks, descriptors


class UnifiedMap3D:
    """Echte, rein wahrnehmungsbasierte ultraleichte 3D-JSON-Karte (Multi-Kamera, Drohne & Einzelbild)."""

    def __init__(
        self,
        camera_hub: Optional[MultiCameraHub] = None,
        ptz_scheduler: Optional[ActivePTZScheduler] = None,
        cell_size_m: float = 2.0,
        decay_tau_s: float = 25.0,
        home_lat: float = DEFAULT_HOME_LAT,
        home_lon: float = DEFAULT_HOME_LON,
    ) -> None:
        self.hub = camera_hub if camera_hub is not None else MultiCameraHub(load_default_market_setup=False)
        self.ptz = ptz_scheduler if ptz_scheduler is not None else ActivePTZScheduler(self.hub, ptz_cam_id="cam_ptz1")
        self.cell_size_m = max(0.5, float(cell_size_m))
        self.decay_tau_s = max(4.0, float(decay_tau_s))
        self.home_lat = float(home_lat)
        self.home_lon = float(home_lon)

        self._lock = threading.Lock()
        self._static_rev: int = 1
        self._source_label: str = "live_perception"

        # Echte beobachtete 3D-Voxel-Strukturen: (ix, iy) -> {"kind": str, "h": float, "hits": int}
        self._struct_voxels: Dict[Tuple[int, int], Dict[str, Any]] = {}
        # Echte beobachtete begehbare Boden-/Platz-Zellen
        self._ground_voxels: set[Tuple[int, int]] = set()
        self._static_blocks: List[List[Any]] = []
        self._static_zones: List[List[Any]] = []
        self._facade_descriptors: List[Dict[str, Any]] = []
        # Orientierte 3D-Fassaden (RANSAC) statt gezackter 2x2m-Voxelwaende standardmaessig aktiv
        self.oriented_mode: bool = True
        # Optionale DeepSeek-3D-Szenen-Rekonstruktion (per Tool-Calling aus gemessenen Fassaden)
        self._ai_refined_blocks: Optional[List[List[Any]]] = None
        self._ai_meta: Optional[Dict[str, Any]] = None
        self._last_camera_en: Tuple[float, float] = (0.0, 0.0)

        # Dynamische Zellen & 3D-Punkte (Multi-Kamera-Fusion ohne Doppelzaehlung)
        self._cells: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._points: Dict[int, List[Any]] = {}

        # Standardmaessig KEINE Fake-Demo-Daten! Nur echte Kamera-/Foto-/Sim-Wahrnehmung.
        self.demo_sim_enabled: bool = False
        self._demo_phase_t0: float = time.time()

    def clear_all(self, source_label: str = "live_perception") -> None:
        with self._lock:
            self._struct_voxels.clear()
            self._ground_voxels.clear()
            self._static_blocks.clear()
            self._static_zones.clear()
            self._facade_descriptors.clear()
            self._ai_refined_blocks = None
            self._ai_meta = None
            self._cells.clear()
            self._points.clear()
            self._source_label = source_label
            self._static_rev += 1

    def set_geometry_mode(self, oriented: bool) -> Dict[str, Any]:
        with self._lock:
            self.oriented_mode = bool(oriented)
            if not self.oriented_mode:
                self._ai_refined_blocks = None
                self._ai_meta = None
            self._rebuild_static_blocks_locked()
            return {"ok": True, "oriented_mode": self.oriented_mode, "blocks": len(self._static_blocks), "rev": self._static_rev}

    def apply_ai_reconstructed_blocks(
        self,
        blocks: List[List[Any]],
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Uebernimmt validierte, schraege 3D-Gebaeudekoerper aus der DeepSeek-Tool-Calling-Rekonstruktion."""
        with self._lock:
            self._ai_refined_blocks = [list(b) for b in blocks]
            self._ai_meta = dict(meta or {})
            self._static_blocks = [list(b) for b in blocks]
            self._static_rev += 1
            return {"ok": True, "blocks": len(self._static_blocks), "rev": self._static_rev}

    def clear_ai_reconstruction(self) -> Dict[str, Any]:
        """Kehrt von der DeepSeek-Rekonstruktion zur laufenden Live-Geometrie zurueck."""
        with self._lock:
            self._ai_refined_blocks = None
            self._ai_meta = None
            self._rebuild_static_blocks_locked()
            return {"ok": True, "blocks": len(self._static_blocks), "rev": self._static_rev}

    def export_geometry_summary_for_ai(self) -> Dict[str, Any]:
        """
        Kompakte, 100% gemessene 3D-Geometrie-Zusammenfassung (< 1200 Tokens)
        fuer die DeepSeek 3D-Szenen-Rekonstruktion per Tool-Calling.
        """
        with self._lock:
            oriented_blocks, descriptors = extract_oriented_structures_from_voxels(
                self._struct_voxels,
                cell_size_m=self.cell_size_m,
                camera_en=self._last_camera_en,
            )
            self._facade_descriptors = descriptors
            cs = self.cell_size_m
            ground_bounds = None
            if self._ground_voxels:
                es = [(ix + 0.5) * cs for ix, _ in self._ground_voxels]
                ns = [(iy + 0.5) * cs for _, iy in self._ground_voxels]
                ground_bounds = {
                    "e_min_m": round(min(es), 1),
                    "e_max_m": round(max(es), 1),
                    "n_min_m": round(min(ns), 1),
                    "n_max_m": round(max(ns), 1),
                    "cells": len(self._ground_voxels),
                }
            crowd_pts = [p for p in self._points.values() if p[1] in (0, 1)]
            crowd_summary = None
            if crowd_pts:
                ces = [p[2] for p in crowd_pts]
                cns = [p[3] for p in crowd_pts]
                crowd_summary = {
                    "count": len(crowd_pts),
                    "centroid_enu": [round(sum(ces) / len(ces), 1), round(sum(cns) / len(cns), 1)],
                    "e_range_m": [round(min(ces), 1), round(max(ces), 1)],
                    "n_range_m": [round(min(cns), 1), round(max(cns), 1)],
                }
            cams = self.hub.export_compact_list()
            return {
                "source": self._source_label,
                "cell_size_m": cs,
                "camera_en": [round(self._last_camera_en[0], 1), round(self._last_camera_en[1], 1)],
                "cameras": cams[:4],
                "ground_bounds": ground_bounds,
                "crowd": crowd_summary,
                "measured_structures": descriptors[:32],
                "raw_struct_voxels": len(self._struct_voxels),
                "oriented_preview_blocks": len(oriented_blocks),
            }

    def _rebuild_static_blocks_locked(self) -> None:
        # Wenn eine explizite KI-3D-Rekonstruktion aktiv ist, nicht durch laufende Voxel-Updates ueberschreiben!
        if self._ai_refined_blocks is not None:
            self._static_blocks = [list(b) for b in self._ai_refined_blocks]
            return

        cs = self.cell_size_m
        if self.oriented_mode and self._struct_voxels:
            blocks, descriptors = extract_oriented_structures_from_voxels(
                self._struct_voxels,
                cell_size_m=cs,
                camera_en=self._last_camera_en,
            )
            self._facade_descriptors = descriptors
            self._static_blocks = blocks
            self._static_rev += 1
            return

        blocks: List[List[Any]] = []
        for idx, ((ix, iy), rec) in enumerate(sorted(self._struct_voxels.items())):
            if rec.get("hits", 1) < 1:
                continue
            ce = round((ix + 0.5) * cs, 2)
            cn = round((iy + 0.5) * cs, 2)
            h = round(float(rec["h"]), 2)
            blocks.append([f"v_{idx:03d}", rec["kind"], ce, cn, 0.0, cs * 0.96, cs * 0.96, h, 0.0])
        # Maximal 1800 Struktur-Bloecke (~100 KB roh, ~15 KB gzip). Bei Ueberlauf bleibt das NAHE Umfeld erhalten
        # (die Kamera steht bei 0,0) – Hoehe als Kriterium warf Buden/Baeume weg und behielt nur ferne Fassaden.
        if len(blocks) > 1800:
            blocks.sort(key=lambda b: b[2] * b[2] + b[3] * b[3])
            blocks = blocks[:1800]
        self._static_blocks = blocks
        self._static_rev += 1

    def reconstruct_from_frame(
        self,
        cam_id: str,
        depth_map: np.ndarray,
        aerial_map: Optional[np.ndarray],
        aerial_list: Optional[List[str]],
        camera_enu: Tuple[float, float, float],
        yaw_deg: float,
        pitch_deg: float,
        fov_h_deg: float = 78.8,
        aspect_wh: float = 16.0 / 9.0,
        yolo_objects: Optional[List[Dict[str, Any]]] = None,
        head_boxes_norm: Optional[List[Tuple[float, float, float, float]]] = None,
        merge: bool = True,
        source_label: str = "live_perception",
        max_range_m: float = 75.0,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Baut die echte 3D-JSON-Karte direkt aus Depth Anything V2 + SegFormer ADE20K + YOLO/Head-YOLO!
        - `merge=False`: baut Karte sauber komplett neu aus diesem einen Bild (Foto-Modus).
        - `merge=True`: akkumuliert neue Beobachtungen inkrementell beim Fliegen/Schwenken.
        """
        t = now if now is not None else time.time()
        if depth_map is None or depth_map.size == 0:
            return {"ok": False, "error": "Keine Tiefenkarte verfuegbar"}

        # Kamera-Sensor im Hub aktualisieren
        self.hub.upsert_camera(
            CameraConfig(
                cam_id=cam_id,
                name="Foto-Kamera" if not merge else ("Mavic Pro (Live)" if cam_id == "drone_1" else cam_id),
                kind="drone" if cam_id == "drone_1" else "fixed_4k",
                pose_enu_m=(float(camera_enu[0]), float(camera_enu[1]), max(2.0, float(camera_enu[2]))),
                yaw_deg=float(yaw_deg) % 360.0,
                pitch_deg=float(pitch_deg),
                fov_h_deg=float(fov_h_deg),
                aspect_wh=float(aspect_wh),
                max_range_m=float(max_range_m),
                enabled=True,
            ),
            start_rtsp=False,
        )

        # 1) Dichtes Raster (72 x 42 = 3024 Strahlen -> < 5 ms in NumPy!)
        gw, gh = 72, 42
        d_grid = cv2.resize(depth_map.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        if aerial_map is not None and aerial_list:
            s_grid = cv2.resize(aerial_map.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST)
        else:
            s_grid = None

        # Pinhole-Kameramatrix (normalisierte Koordinaten u, v in [0, 1])
        fx = 0.5 / math.tan(math.radians(max(15.0, float(fov_h_deg)) / 2.0))
        fy = fx * max(0.5, float(aspect_wh))

        us = (np.arange(gw, dtype=np.float32) + 0.5) / gw
        vs = (np.arange(gh, dtype=np.float32) + 0.5) / gh
        uu, vv = np.meshgrid(us, vs)

        # Tiefe entlang Kamerastrahl -> metrische 3D-Kamera-Koordinaten
        d = np.clip(d_grid, 1.5, max_range_m)

        # Automatische Bodenebenen-Skalenkalibrierung gegen bekannte Kamerahoehe alt_m:
        # Wenn Depth Anything bei Nacht/Weitwinkel zu nah schaetzt, skaliert dieser Faktor
        # die gesamte Punktwolke metrisch sauber auf den Boden z = 0!
        p_rad = math.radians(abs(min(-3.0, float(pitch_deg))))
        cos_p, sin_p = math.cos(p_rad), math.sin(p_rad)
        ce0, cn0, cz0 = float(camera_enu[0]), float(camera_enu[1]), float(camera_enu[2])
        ground_labels = {"road_paved", "open_field", "dirt_track"}
        struct_labels = {"building_wall", "tree_single", "vegetation", "fence_wall", "pylon", "power_pole"}
        veh_labels = {"car", "van", "truck"}

        if cz0 >= 5.0:
            raw_yd = ((vv - 0.5) / fy) * d
            raw_drop = d * sin_p + raw_yd * cos_p  # positive Distanz unterhalb der Kamera
            g_drops = []
            if s_grid is not None and aerial_list:
                for ci, lbl in enumerate(aerial_list):
                    if lbl in ground_labels or lbl == "person":
                        m = (s_grid == ci) & (raw_drop > 1.0)
                        if np.any(m):
                            g_drops.append(raw_drop[m])
            if g_drops:
                med_drop = float(np.median(np.concatenate(g_drops)))
            else:
                low_half = raw_drop[gh // 2 :, :]
                med_drop = float(np.median(low_half[low_half > 1.0])) if np.any(low_half > 1.0) else cz0
            if med_drop > 1.5:
                depth_scale = max(0.55, min(3.2, cz0 / med_drop))
                d = np.clip(d * depth_scale, 1.5, max_range_m * 1.4)

        x_r = ((uu - 0.5) / fx) * d
        y_d = ((vv - 0.5) / fy) * d
        z_f = d

        # Pitch-Rotation (pitch_deg < 0 = Blick nach unten!)
        horiz_fwd = z_f * cos_p - y_d * sin_p
        up_cam = -z_f * sin_p - y_d * cos_p

        # Yaw-Rotation (0 = Nord, 90 = Ost)
        y_rad = math.radians(float(yaw_deg))
        cos_y, sin_y = math.cos(y_rad), math.sin(y_rad)
        e_world = ce0 + horiz_fwd * sin_y + x_r * cos_y
        n_world = cn0 + horiz_fwd * cos_y - x_r * sin_y
        z_world = cz0 + up_cam

        # Gueltige Strahlen (vor der Kamera, innerhalb Reichweite, kein Himmel ganz oben)
        valid = (horiz_fwd > 2.0) & (horiz_fwd < max_range_m * 1.35) & (d_grid > 1.2) & (d_grid < max_range_m)
        if s_grid is not None:
            valid &= (s_grid != 0)  # 0 = background / sky in PanopticSegmenter

        # Bodenebene z_floor robust aus Boden-Pixeln (road/field/track) kalibrieren

        ground_z_samples = []
        if s_grid is not None and aerial_list:
            for ci, lbl in enumerate(aerial_list):
                if lbl in ground_labels:
                    m = valid & (s_grid == ci)
                    if np.any(m):
                        ground_z_samples.append(z_world[m])
        if ground_z_samples:
            z_floor = float(np.median(np.concatenate(ground_z_samples)))
        elif np.any(valid):
            z_floor = float(np.percentile(z_world[valid], 18))
        else:
            z_floor = 0.0

        z_rel = z_world - z_floor  # Boden liegt jetzt sauber bei z = 0.0 m!

        # 2) Voxel-Aggregation pro Zelle (Gebaeude/Huetten, Baeume, Boden, Menschenmenge, Autos)
        cs = self.cell_size_m
        local_structs: Dict[Tuple[int, int], Dict[str, Any]] = {}
        local_ground: set[Tuple[int, int]] = set()
        person_cell_hits: Dict[Tuple[int, int], int] = {}
        seg_car_pts: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}

        ys_idx, xs_idx = np.where(valid)
        for gy, gx in zip(ys_idx.tolist(), xs_idx.tolist()):
            lbl = aerial_list[int(s_grid[gy, gx])] if (s_grid is not None and aerial_list) else "road_paved"
            ew = float(e_world[gy, gx])
            nw = float(n_world[gy, gx])
            zw = float(z_rel[gy, gx])
            ix = int(math.floor(ew / cs))
            iy = int(math.floor(nw / cs))
            key = (ix, iy)

            if lbl in ground_labels:
                local_ground.add(key)
            elif lbl == "person":
                local_ground.add(key)
                person_cell_hits[key] = person_cell_hits.get(key, 0) + 1
            elif lbl in veh_labels:
                local_ground.add(key)
                seg_car_pts.setdefault(key, []).append((ew, nw))
            elif lbl in struct_labels:
                if lbl == "building_wall":
                    h_est = max(2.6, min(16.0, zw if zw > 1.8 else 4.0))
                    kind = "stall" if h_est < 4.6 else "building"
                elif lbl in ("tree_single", "vegetation"):
                    h_est = max(2.2, min(13.0, zw if zw > 1.5 else 5.0))
                    kind = "tree"
                elif lbl == "fence_wall":
                    h_est = max(1.1, min(2.6, zw if zw > 0.8 else 1.6))
                    kind = "barrier"
                else:
                    h_est = max(2.5, min(10.0, zw if zw > 1.5 else 5.0))
                    kind = "barrier"

                cur = local_structs.get(key)
                if cur is None:
                    local_structs[key] = {"kind": kind, "h": h_est, "hits": 1}
                else:
                    cur["hits"] += 1
                    cur["h"] = max(cur["h"], h_est)
                    if kind == "building" and cur["kind"] == "stall":
                        cur["kind"] = "building"

        # 3) Diskrete YOLO-Objekte & Head-YOLO-Boxen per Depth exakt in 3D projizieren
        def project_uv_depth(u_n: float, v_n: float) -> Optional[Tuple[float, float, float]]:
            gx_i = int(np.clip(round(u_n * (gw - 1)), 0, gw - 1))
            gy_i = int(np.clip(round(v_n * (gh - 1)), 0, gh - 1))
            if not valid[gy_i, gx_i]:
                return None
            return float(e_world[gy_i, gx_i]), float(n_world[gy_i, gx_i]), max(0.2, float(z_rel[gy_i, gx_i]))

        pts_out: List[Tuple[int, str, float, float, float, float, float]] = []
        yolo_head_cells: Dict[Tuple[int, int], int] = {}
        next_pt_id = 1

        if head_boxes_norm:
            for (x1, y1, x2, y2) in head_boxes_norm:
                proj = project_uv_depth((x1 + x2) * 0.5, (y1 + y2) * 0.5)
                if proj is None:
                    continue
                pe, pn, pz = proj
                pts_out.append((next_pt_id, "head", pe, pn, max(1.4, min(2.4, pz)), 0.0, 0.0))
                next_pt_id += 1
                cxy = (int(math.floor(pe / cs)), int(math.floor(pn / cs)))
                yolo_head_cells[cxy] = yolo_head_cells.get(cxy, 0) + 1
                local_ground.add(cxy)

        if yolo_objects:
            for obj in yolo_objects:
                lbl = str(obj.get("label") or obj.get("cls") or "").lower()
                bbox = obj.get("bbox_norm")
                if not bbox or len(bbox) < 4:
                    continue
                x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
                proj = project_uv_depth((x1 + x2) * 0.5, y1 * 0.35 + y2 * 0.65)
                if proj is None:
                    continue
                pe, pn, pz = proj
                tid = int(obj.get("id") or (5000 + next_pt_id))
                if lbl in ("person", "head"):
                    pts_out.append((tid, "head", pe, pn, 1.65, 0.0, 0.0))
                    cxy = (int(math.floor(pe / cs)), int(math.floor(pn / cs)))
                    yolo_head_cells[cxy] = yolo_head_cells.get(cxy, 0) + 1
                    local_ground.add(cxy)
                elif lbl in ("car", "van", "truck", "bus"):
                    pts_out.append((10000 + tid, lbl, pe, pn, 1.5, 0.0, 0.0))
                    local_ground.add((int(math.floor(pe / cs)), int(math.floor(pn / cs))))
                next_pt_id += 1

        # Auch SegFormer-Auto-Cluster uebernehmen, falls YOLO bei Nacht ein Auto uebersieht
        for (ix, iy), coords in seg_car_pts.items():
            if len(coords) >= 3:
                ae = sum(c[0] for c in coords) / len(coords)
                an = sum(c[1] for c in coords) / len(coords)
                # Nicht doppelt hinzufuegen wenn YOLO-Auto schon < 3m daneben liegt
                if not any(c_nm in ("car", "van", "truck", "bus") and math.hypot(pe - ae, pn - an) < 3.5 for _, c_nm, pe, pn, _, _, _ in pts_out):
                    pts_out.append((20000 + next_pt_id, "car", ae, an, 1.5, 0.0, 0.0))
                    next_pt_id += 1

        # Crowd-Dichtezellen (Fusion aus SegFormer-Personen-Pixeln + echten Head-YOLO-Detektionen!)
        area_m2 = cs * cs
        cell_densities: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        all_crowd_keys = set(person_cell_hits.keys()) | set(yolo_head_cells.keys())
        for key in all_crowd_keys:
            seg_hits = person_cell_hits.get(key, 0)
            head_cnt = yolo_head_cells.get(key, 0)
            # SegFormer-Dichte-Schaetzung: bei 72x42 Strahlen entsprechen ~4+ Treffer pro 4m2-Zelle einer dichten Menge
            seg_dens = min(4.8, seg_hits * 0.42) if seg_hits >= 2 else (0.45 if seg_hits == 1 else 0.0)
            yolo_dens = head_cnt / area_m2
            dens = round(max(seg_dens, yolo_dens), 2)
            if dens >= 0.25:
                cell_densities[key] = (dens, 0.0, 0.0)
                # Falls SegFormer eine dichte Menge erkennt, aber Head-YOLO im Dunkeln nichts sah -> Repraesentations-Punkt
                if head_cnt == 0 and seg_hits >= 3 and len(pts_out) < 120:
                    ce = (key[0] + 0.5) * cs
                    cn = (key[1] + 0.5) * cs
                    pts_out.append((30000 + next_pt_id, "head", ce, cn, 1.65, 0.0, 0.0))
                    next_pt_id += 1

        # 4) In gemeinsame 3D-Karte schreiben (entweder sauber neu fuer Foto-Test oder inkrementell im Live-Flug)
        with self._lock:
            self.demo_sim_enabled = False
            self._source_label = source_label
            if not merge:
                self._struct_voxels.clear()
                self._ground_voxels.clear()
                self._cells.clear()
                self._points.clear()
                self._static_zones.clear()

            # Strukturen mit mind. 2 Strahlen-Treffern (Rauschfilter!) uebernehmen
            for key, srec in local_structs.items():
                if srec["hits"] < 2 and key not in self._struct_voxels:
                    continue
                # Wenn eine Zelle stark von Menschen belegt ist, kein Gebaeude darueber legen
                if key in cell_densities and cell_densities[key][0] >= 1.2:
                    continue
                prev = self._struct_voxels.get(key)
                if prev is None:
                    self._struct_voxels[key] = dict(srec)
                else:
                    prev["hits"] += srec["hits"]
                    prev["h"] = round(0.7 * prev["h"] + 0.3 * srec["h"], 2)
                    if srec["kind"] == "building":
                        prev["kind"] = "building"

            self._ground_voxels.update(local_ground)
            self._rebuild_static_blocks_locked()

        self.ingest_camera_observation(cam_id, cell_densities, points=pts_out, now=t)
        return {
            "ok": True,
            "source": source_label,
            "struct_voxels": len(self._static_blocks),
            "ground_cells": len(self._ground_voxels),
            "crowd_cells": len(cell_densities),
            "points": len(pts_out),
            "z_floor_calib_m": round(z_floor, 2),
        }

    def set_terrain(
        self,
        ground: "set[Tuple[int, int]]",
        structs: Dict[Tuple[int, int], Dict[str, Any]],
        camera_enu: Tuple[float, float, float],
        yaw_deg: float,
        pitch_deg: float,
        fov_h_deg: float,
        source_label: str,
        terrain_rev: int,
    ) -> None:
        """Übernimmt die akkumulierte Geländekarte einer festen Kamera (siehe `terrain_mapper.py`)."""
        with self._lock:
            if getattr(self, "_terrain_rev", -1) == terrain_rev and self._source_label == source_label:
                return
            source_changed = (self._source_label != source_label)
            self._terrain_rev = terrain_rev
            self._source_label = source_label
            self._last_camera_en = (float(camera_enu[0]), float(camera_enu[1]))
            if source_changed:
                self._ai_refined_blocks = None
                self._ai_meta = None
            self._struct_voxels = {k: dict(v) for k, v in structs.items()}
            self._ground_voxels = set(ground)
            self._rebuild_static_blocks_locked()
        self.hub.upsert_camera(
            CameraConfig(
                cam_id="drone_1",
                name="Kamera (fest)",
                kind="fixed_4k",
                pose_enu_m=(float(camera_enu[0]), float(camera_enu[1]), float(camera_enu[2])),
                yaw_deg=float(yaw_deg) % 360.0,
                pitch_deg=float(pitch_deg),
                fov_h_deg=float(fov_h_deg),
                aspect_wh=16.0 / 9.0,
                max_range_m=110.0,
                enabled=True,
            ),
            start_rtsp=False,
        )

    def load_default_christmas_market_static(self) -> None:
        """Nur noch explizit fuer optionalen Demo-Modus (Standard ist ECHTE Kamera-Wahrnehmung!)."""
        blocks = [
            ["bld_n1", "building", -16.0, 28.0, 0.0, 18.0, 8.0, 14.0, 0.0],
            ["bld_n2", "building", 10.0, 28.0, 0.0, 20.0, 8.0, 15.0, 0.0],
            ["bld_w1", "building", -30.0, 4.0, 0.0, 8.0, 28.0, 13.0, 0.0],
            ["bld_e1", "building", 30.0, 4.0, 0.0, 8.0, 26.0, 13.0, 0.0],
            ["st_w1", "stall", -10.0, 10.0, 0.0, 4.2, 3.2, 2.9, 0.0],
            ["st_w2", "stall", -10.0, 4.0, 0.0, 4.2, 3.2, 2.9, 0.0],
            ["st_w3", "stall", -10.0, -2.0, 0.0, 4.2, 3.2, 2.9, 0.0],
            ["st_w4", "stall", -10.0, -8.0, 0.0, 4.2, 3.2, 2.9, 0.0],
            ["st_e1", "stall", 9.0, 10.0, 0.0, 4.2, 3.2, 2.9, 0.0],
            ["st_e2", "stall", 9.0, 4.0, 0.0, 4.2, 3.2, 2.9, 0.0],
            ["st_e3", "stall", 9.0, -2.0, 0.0, 4.2, 3.2, 2.9, 0.0],
            ["st_e4", "stall", 9.0, -8.0, 0.0, 4.2, 3.2, 2.9, 0.0],
            ["tree_1", "tree", 0.0, 15.0, 0.0, 4.5, 4.5, 11.0, 0.0],
            ["bol_1", "barrier", -4.5, -16.0, 0.0, 1.0, 1.0, 1.2, 0.0],
            ["bol_2", "barrier", -1.5, -16.0, 0.0, 1.0, 1.0, 1.2, 0.0],
            ["bol_3", "barrier", 1.5, -16.0, 0.0, 1.0, 1.0, 1.2, 0.0],
            ["bol_4", "barrier", 4.5, -16.0, 0.0, 1.0, 1.0, 1.2, 0.0],
        ]
        zones = [
            ["engpass_mitte", "bottleneck", [[-7.0, -9.0], [6.0, -9.0], [6.0, 11.0], [-7.0, 11.0]]],
            ["notausgang_ost", "exit", [[13.0, -4.0], [21.0, -4.0], [21.0, 6.0], [13.0, 6.0]]],
            ["rettungsgasse", "corridor", [[-2.0, -22.0], [2.0, -22.0], [2.0, 22.0], [-2.0, 22.0]]],
            ["zufahrt_sued", "restricted", [[-8.0, -24.0], [8.0, -24.0], [8.0, -15.5], [-8.0, -15.5]]],
        ]
        with self._lock:
            self._static_blocks = blocks
            self._static_zones = zones
            self._source_label = "demo_market"
            self._static_rev += 1

    def import_lidar_points_xyz(self, points_xyz: List[Tuple[float, float, float]], voxel_m: float = 2.0) -> Dict[str, Any]:
        bins: Dict[Tuple[int, int], float] = {}
        for e, n, z in points_xyz:
            if z < 0.6:
                continue
            ix = int(math.floor(e / voxel_m))
            iy = int(math.floor(n / voxel_m))
            if z > bins.get((ix, iy), 0.0):
                bins[(ix, iy)] = float(z)
        new_blocks: List[List[Any]] = []
        for idx, ((ix, iy), h_max) in enumerate(sorted(bins.items())):
            ce = round((ix + 0.5) * voxel_m, 2)
            cn = round((iy + 0.5) * voxel_m, 2)
            kind = "building" if h_max >= 5.0 else ("stall" if h_max >= 2.2 else "barrier")
            new_blocks.append([f"ldr_{idx:03d}", kind, ce, cn, 0.0, voxel_m, voxel_m, round(h_max, 2), 0.0])
        with self._lock:
            self._static_blocks = new_blocks
            self._static_rev += 1
        return {"ok": True, "static_rev": self._static_rev, "voxel_blocks": len(new_blocks)}

    def _cell_coords(self, e_m: float, n_m: float) -> Tuple[int, int]:
        return int(math.floor(e_m / self.cell_size_m)), int(math.floor(n_m / self.cell_size_m))

    def _zone_weight_for(self, e_m: float, n_m: float) -> float:
        w = 1.0
        for _zid, zkind, poly in self._static_zones:
            pts = [(float(p[0]), float(p[1])) for p in poly]
            if point_in_poly_2d(e_m, n_m, pts):
                if zkind == "exit":
                    w = max(w, 1.8)
                elif zkind == "bottleneck":
                    w = max(w, 1.5)
                elif zkind == "restricted":
                    w = max(w, 2.0)
                elif zkind == "corridor":
                    w = max(w, 1.4)
        return w

    def ingest_camera_observation(
        self,
        cam_id: str,
        cell_densities: Dict[Tuple[int, int], Tuple[float, float, float]],
        points: Optional[List[Tuple[int, str, float, float, float, float, float]]] = None,
        now: Optional[float] = None,
    ) -> None:
        t = now if now is not None else time.time()
        cam = self.hub.get_camera(cam_id)
        with self._lock:
            for (ix, iy), (dens, vx, vy) in cell_densities.items():
                ce = (ix + 0.5) * self.cell_size_m
                cn = (iy + 0.5) * self.cell_size_m
                q = cam.observation_quality(ce, cn) if cam is not None else 0.7
                q = max(0.25, q)
                rec = self._cells.get((ix, iy))
                if rec is None:
                    rec = {"cams": {}, "history": [], "zone_weight": self._zone_weight_for(ce, cn)}
                    self._cells[(ix, iy)] = rec
                rec["cams"][cam_id] = {"d": float(dens), "vx": float(vx), "vy": float(vy), "q": float(q), "ts": t}
                fused_d, _, _, _, _ = self._fuse_cell_locked(rec, t)
                hist = rec["history"]
                hist.append((t, fused_d))
                if len(hist) > 40:
                    cutoff = t - 60.0
                    rec["history"] = [(ht, hd) for ht, hd in hist if ht >= cutoff][-30:]

            if points:
                for tid, cls_name, e, n, z, vx, vy in points:
                    code = CLS_CODES.get(cls_name, 1)
                    self._points[int(tid)] = [
                        int(tid), code, round(float(e), 2), round(float(n), 2),
                        round(float(z), 2), round(float(vx), 2), round(float(vy), 2), t,
                    ]

    def _fuse_cell_locked(self, rec: Dict[str, Any], now: float) -> Tuple[float, float, float, float, float]:
        cams = rec.get("cams", {})
        if not cams:
            return 0.0, 0.0, 0.0, 0.0, 999.0
        w_sum = d_sum = vx_sum = vy_sum = best_ts = max_q = 0.0
        for obs in cams.values():
            age = max(0.0, now - obs["ts"])
            if age > 120.0:
                continue
            decay = math.exp(-age / self.decay_tau_s)
            w = max(0.01, obs["q"] * decay)
            w_sum += w
            d_sum += w * obs["d"]
            vx_sum += w * obs["vx"]
            vy_sum += w * obs["vy"]
            if obs["ts"] > best_ts:
                best_ts = obs["ts"]
            if obs["q"] * decay > max_q:
                max_q = obs["q"] * decay
        if w_sum <= 1e-6 or best_ts <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 999.0
        age_s = max(0.0, now - best_ts)
        active_cams = sum(1 for o in cams.values() if (now - o["ts"]) <= 15.0)
        conf = min(0.99, max_q * (1.0 + 0.12 * max(0, active_cams - 1)))
        return round(d_sum / w_sum, 2), round(vx_sum / w_sum, 2), round(vy_sum / w_sum, 2), round(conf, 2), round(age_s, 1)

    def _compute_trend_locked(self, rec: Dict[str, Any], cur_dens: float, now: float) -> float:
        hist = rec.get("history", [])
        if len(hist) < 2:
            return 0.0
        ref_t, ref_d = hist[0]
        return round(((cur_dens - ref_d) / max(1.0, now - ref_t)) * 60.0, 2)

    def sync_from_live_stack(
        self,
        situation_snap: Optional[Dict[str, Any]] = None,
        live_pc: Optional[Dict[str, Any]] = None,
        drone_enu: Optional[Tuple[float, float, float]] = None,
        drone_yaw: float = 0.0,
        drone_pitch: float = -45.0,
        fov_h_deg: float = 78.8,
        depth_map: Optional[np.ndarray] = None,
        aerial_map: Optional[np.ndarray] = None,
        aerial_list: Optional[List[str]] = None,
        yolo_objects: Optional[List[Dict[str, Any]]] = None,
        source_label: str = "live_drone_perception",
    ) -> None:
        """
        Synchronisiert Live-Drohne/Kamera in die gemeinsame 3D-Karte:
        Wenn `depth_map` + `aerial_map` vorliegen, werden echte 3D-Gebaeude, Baeume, Strassen
        und Crowd-Zellen direkt aus dem Kamerabild rekonstruiert!
        """
        now = time.time()
        pos = drone_enu if drone_enu is not None else (0.0, 0.0, 12.0)
        same_source = (self._source_label == source_label)
        if depth_map is not None and aerial_map is not None and aerial_list:
            self.reconstruct_from_frame(
                cam_id="drone_1",
                depth_map=depth_map,
                aerial_map=aerial_map,
                aerial_list=aerial_list,
                camera_enu=(float(pos[0]), float(pos[1]), max(2.0, float(pos[2]))),
                yaw_deg=float(drone_yaw),
                pitch_deg=float(drone_pitch) if float(drone_pitch) <= -1.0 else -20.0,
                fov_h_deg=float(fov_h_deg),
                yolo_objects=yolo_objects,
                merge=same_source,
                source_label=source_label,
                now=now,
            )
        elif any(abs(v) > 0.05 for v in pos):
            self.hub.update_drone_sensor(pos, drone_yaw, drone_pitch, enabled=True)

        pts_in: List[Tuple[int, str, float, float, float, float, float]] = []
        cell_counts: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        if live_pc:
            for p in live_pc.get("person_points", []) or []:
                enu = p.get("enu_m") or [0, 0, 0]
                vel = p.get("velocity_enu_ms") or p.get("vel_mps") or [0, 0]
                e = float(enu[0] if len(enu) > 0 and enu[0] is not None else 0.0)
                n = float(enu[1] if len(enu) > 1 and enu[1] is not None else 0.0)
                z = float(enu[2] if len(enu) > 2 and enu[2] is not None else 1.65)
                vx = float(vel[0] if len(vel) > 0 and vel[0] is not None else 0.0)
                vy = float(vel[1] if len(vel) > 1 and vel[1] is not None else 0.0)
                pid = int(p.get("pt_id") or p.get("id") or 0)
                pts_in.append((pid, "head", e, n, z, vx, vy))
                cxy = self._cell_coords(e, n)
                cell_counts.setdefault(cxy, []).append((vx, vy))
                with self._lock:
                    self._ground_voxels.add(cxy)

        if situation_snap:
            for tr in situation_snap.get("tracks", []) or []:
                enu = tr.get("enu_m")
                if not enu or len(enu) < 2 or enu[0] is None or enu[1] is None:
                    continue
                e, n = float(enu[0]), float(enu[1])
                spd = float(tr.get("speed_mps") or 0.0)
                hdg = math.radians(float(tr.get("heading_deg") or 0.0))
                cls_nm = str(tr.get("cls") or "car")
                if cls_nm == "person_group":
                    continue
                pts_in.append((10000 + int(tr.get("id") or 0), cls_nm, e, n, 1.4, spd * math.sin(hdg), spd * math.cos(hdg)))

        if cell_counts or pts_in:
            area = self.cell_size_m * self.cell_size_m
            cdens = {
                k: (len(vs) / area, sum(v[0] for v in vs) / len(vs), sum(v[1] for v in vs) / len(vs))
                for k, vs in cell_counts.items()
            }
            self.ingest_camera_observation("drone_1", cdens, points=pts_in, now=now)

    def step_demo_market(self, now: Optional[float] = None) -> None:
        if not self.demo_sim_enabled:
            return
        if not self.hub.list_cameras():
            self.hub.load_default_christmas_market_cameras()
        if not self._static_blocks:
            self.load_default_christmas_market_static()
        t = now if now is not None else time.time()
        tau = t - self._demo_phase_t0
        wave = 0.5 + 0.5 * math.sin(tau * 0.28)
        east_cells: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        west_cells: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        demo_pts: List[Tuple[int, str, float, float, float, float, float]] = []
        hotspots = [(0.0, 2.0, 2.4 + 2.4 * wave, 6.0, 0.2, 0.45), (16.0, 1.0, 1.8 + 1.8 * (1.0 - wave), 4.5, 0.5, -0.15)]
        pid = 1
        for ix in range(-10, 11):
            for iy in range(-9, 10):
                ce, cn = (ix + 0.5) * self.cell_size_m, (iy + 0.5) * self.cell_size_m
                if (-12.5 <= ce <= -7.5 or 6.5 <= ce <= 11.5) and (-10.0 <= cn <= 12.0):
                    continue
                d_val = vx_v = vy_v = 0.0
                for hx, hy, peak, rad, hvx, hvy in hotspots:
                    r2 = (ce - hx) ** 2 + (cn - hy) ** 2
                    if r2 < (rad * 1.9) ** 2:
                        c = peak * math.exp(-r2 / (2.0 * (rad * 0.65) ** 2))
                        d_val += c; vx_v += hvx * c; vy_v += hvy * c
                if d_val < 0.35:
                    continue
                vx_v /= max(0.5, d_val); vy_v /= max(0.5, d_val)
                east_cells[(ix, iy)] = (round(d_val * 1.02, 2), vx_v, vy_v)
                west_cells[(ix, iy)] = (round(d_val * 0.98, 2), vx_v, vy_v)
                if d_val >= 1.5 and pid <= 45 and ((ix + iy) % 2 == 0):
                    demo_pts.append((pid, "head", ce, cn, 1.68, vx_v, vy_v))
                    pid += 1
        self.ingest_camera_observation("cam_east", east_cells, points=demo_pts, now=t)
        self.ingest_camera_observation("cam_west", west_cells, now=t)

    def step_ptz(self, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        t = now if now is not None else time.time()
        return self.ptz.step(self.get_cells_for_scheduler(now=t), now=t)

    def get_cells_for_scheduler(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        t = now if now is not None else time.time()
        out: List[Dict[str, Any]] = []
        with self._lock:
            for (ix, iy), rec in self._cells.items():
                dens, vx, vy, conf, age_s = self._fuse_cell_locked(rec, t)
                if age_s > 90.0 or dens < 0.2:
                    continue
                out.append({
                    "id": f"c_{ix}_{iy}", "ix": ix, "iy": iy,
                    "e_m": (ix + 0.5) * self.cell_size_m, "n_m": (iy + 0.5) * self.cell_size_m,
                    "density_pm2": dens, "trend": self._compute_trend_locked(rec, dens, t),
                    "vx": vx, "vy": vy, "confidence": conf, "age_s": age_s,
                    "zone_weight": rec.get("zone_weight", 1.0),
                })
        return out

    def export_lite_json(self, client_static_rev: Optional[int] = None, now: Optional[float] = None) -> Dict[str, Any]:
        t = now if now is not None else time.time()
        cells_packed: List[List[Any]] = []
        pts_packed: List[List[Any]] = []
        max_dens = 0.0
        stale_cells = 0
        # Im Foto-Modus Punkte nicht nach 12s ablaufen lassen!
        is_photo_mode = self._source_label.startswith("photo:")
        pt_ttl = 3600.0 if is_photo_mode else 15.0

        with self._lock:
            for (ix, iy), rec in list(self._cells.items()):
                dens, vx, vy, conf, age_s = self._fuse_cell_locked(rec, t)
                if (not is_photo_mode and age_s > 90.0) or dens < 0.15:
                    continue
                trend = self._compute_trend_locked(rec, dens, t)
                cells_packed.append([ix, iy, dens, trend, vx, vy, conf, 0.0 if is_photo_mode else age_s])
                if dens > max_dens:
                    max_dens = dens
                if (not is_photo_mode) and age_s > 12.0:
                    stale_cells += 1

            for tid, arr in list(self._points.items()):
                if (t - arr[7]) <= pt_ttl:
                    pts_packed.append(arr[:7])
                else:
                    self._points.pop(tid, None)

            include_static = (client_static_rev is None) or (int(client_static_rev) != self._static_rev)
            static_payload = (
                {
                    "rev": self._static_rev,
                    "b": self._static_blocks,
                    "g": [[ix, iy] for ix, iy in sorted(self._ground_voxels)][:2000],
                    "z": self._static_zones,
                }
                if include_static
                else None
            )

            payload: Dict[str, Any] = {
                "v": "augustus_map3d_lite_v1",
                "t": utc_iso(t),
                "src": self._source_label,
                "rev": self._static_rev,
                "cs": self.cell_size_m,
                "home": [self.home_lat, self.home_lon],
                "demo": self.demo_sim_enabled,
                "geo_mode": "ai" if self._ai_refined_blocks is not None else ("oriented" if self.oriented_mode else "voxel"),
                "ai_recon": self._ai_meta,
                "D": {
                    "c": cells_packed,
                    "p": pts_packed,
                    "k": self.hub.export_compact_list(),
                },
                "ptz": self.ptz.get_status(),
                "stats": {
                    "blocks": len(self._static_blocks),
                    "ground": len(self._ground_voxels),
                    "cells": len(cells_packed),
                    "points": len(pts_packed),
                    "cameras": len(self.hub.list_cameras()),
                    "max_density_pm2": round(max_dens, 2),
                    "stale_cells": stale_cells,
                },
            }
            if static_payload is not None:
                payload["S"] = static_payload
            return payload

    def load_lite_json(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(data, dict) or data.get("v") != "augustus_map3d_lite_v1":
            return {"ok": False, "error": "Ungueltiges Schema (erwartet augustus_map3d_lite_v1)"}
        now = time.time()
        with self._lock:
            if "cs" in data:
                self.cell_size_m = max(0.5, float(data["cs"]))
            if isinstance(data.get("S"), dict):
                self._static_blocks = list(data["S"].get("b", []))
                self._ground_voxels = {(int(g[0]), int(g[1])) for g in data["S"].get("g", []) if len(g) >= 2}
                self._static_zones = list(data["S"].get("z", []))
                self._static_rev += 1
            dyn = data.get("D") or {}
            self._cells.clear()
            for row in dyn.get("c", []):
                if len(row) < 8:
                    continue
                ix, iy, dens, _trend, vx, vy, conf, age_s = row[:8]
                ce, cn = (int(ix) + 0.5) * self.cell_size_m, (int(iy) + 0.5) * self.cell_size_m
                self._cells[(int(ix), int(iy))] = {
                    "cams": {"loaded": {"d": float(dens), "vx": float(vx), "vy": float(vy), "q": float(conf), "ts": now - float(age_s)}},
                    "history": [(now, float(dens))],
                    "zone_weight": self._zone_weight_for(ce, cn),
                }
            self._points.clear()
            for p in dyn.get("p", []):
                if len(p) >= 7:
                    self._points[int(p[0])] = [int(p[0]), int(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6]), now]
            self.demo_sim_enabled = False
            self._source_label = str(data.get("src") or "photo:loaded_json")
        return {"ok": True, "static_rev": self._static_rev, "cells": len(self._cells), "points": len(self._points)}

    def save_to_file(self, path: Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(self.export_lite_json(client_static_rev=None), separators=(",", ":"), ensure_ascii=False)
        path.write_text(raw, encoding="utf-8")
        return len(raw.encode("utf-8"))
