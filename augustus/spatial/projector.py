"""
Schicht 3 — Metrische 3D-Projektion & gemeinsame 3D-Karte (`augustus/spatial/projector.py`)
===========================================================================================
Überträgt Wahrnehmungs-Ergebnisse (`PerceptionFrame`) in eine gemeinsame metrische 3D-Karte:
  1. Eicht relative Tiefe (Depth Anything V2) mit Laser-Entfernungsmessungen (`LaserDepthCalibrator`).
  2. Projiziert Kopfpunkte & Personen in anonyme 3D-ENU-Positionen (stabiler Bildraum-Tracker).
  3. Aktualisiert die ultraleichte gemeinsame 3D-JSON-Karte (`UnifiedMap3D`, inkl. RANSAC-Fassaden).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from augustus.contracts import PerceptionFrame, Person3D, SpatialFrame
from augustus.sensors.laser_calib import LaserDepthCalibrator
from camera_model import CameraModel
from unified_map_3d import UnifiedMap3D


class SpatialProjector:
    """Schicht-3-Kern: Laser-Eichung + metrische 3D-Punktwolke + `UnifiedMap3D`."""

    def __init__(
        self,
        unified_map: Optional[UnifiedMap3D] = None,
        cell_size_m: float = 2.0,
    ) -> None:
        self.map3d = unified_map if unified_map is not None else UnifiedMap3D(cell_size_m=cell_size_m)
        self.laser_calibrator = LaserDepthCalibrator()
        self._next_id = 1
        self._tracks: Dict[int, Dict[str, float]] = {}

    def _project_point_enu(
        self,
        u_norm: float,
        v_norm: float,
        cam: CameraModel,
        pose_enu: Tuple[float, float, float],
        metric_depth: Optional[np.ndarray],
        target_z_m: float = 1.60,
    ) -> Optional[Tuple[float, float]]:
        u_px = float(np.clip(u_norm, 0.0, 1.0)) * cam.width_px
        v_px = float(np.clip(v_norm, 0.0, 1.0)) * cam.height_px

        # 1) Bevorzugt: laser-geeichte Tiefenkarte (wenn vorhanden)
        if metric_depth is not None and metric_depth.size > 0:
            dh, dw = metric_depth.shape[:2]
            gx = int(np.clip(round(u_norm * (dw - 1)), 0, dw - 1))
            gy = int(np.clip(round(v_norm * (dh - 1)), 0, dh - 1))
            d_m = float(metric_depth[gy, gx])
            if 1.5 <= d_m <= 120.0 and math.isfinite(d_m):
                r_ray, f_ray, _u_ray = cam.ray_components(np.array([u_px]), np.array([v_px]))
                e_rel, n_rel = cam._to_enu(r_ray * d_m, f_ray * d_m)
                return round(pose_enu[0] + float(e_rel[0]), 2), round(pose_enu[1] + float(n_rel[0]), 2)

        # 2) Fallback: exakte Strahl×Bodenebene-Projektion über Kamerapose
        g = cam.point_to_ground(u_px, v_px, target_z_m=target_z_m, max_range_m=120.0)
        if g is None:
            return None
        return round(pose_enu[0] + g[0], 2), round(pose_enu[1] + g[1], 2)

    def project(self, pframe: PerceptionFrame) -> SpatialFrame:
        pose = pframe.pose
        cam = CameraModel(
            width_px=max(16, pframe.frame_w),
            height_px=max(16, pframe.frame_h),
            height_m=max(1.5, float(pose.enu_m[2])),
            pitch_deg=float(pose.pitch_deg),
            fov_h_deg=float(pose.fov_h_deg),
            yaw_deg=float(pose.yaw_deg),
        )

        # 1) Laser-Eichung der Tiefenkarte
        metric_depth, calib = self.laser_calibrator.calibrate(pframe.depth_map_rel, pframe.laser_points)

        # 2) Kopfpunkte + VisDrone-Personen sammeln (NMS im Bildraum gegen Doppelzählung)
        obs_uv: List[Tuple[float, float, float]] = []
        for hp in pframe.head_points:
            obs_uv.append((hp.u_norm, hp.v_norm, hp.conf))
        vehicles: List[Dict[str, Any]] = []
        for d in pframe.detections:
            lbl = str(d.get("label") or "").lower()
            bn = d.get("bbox_norm")
            if not bn or len(bn) < 4:
                continue
            cx = 0.5 * (float(bn[0]) + float(bn[2]))
            cy = float(bn[1]) + 0.18 * (float(bn[3]) - float(bn[1]))
            if lbl in ("person", "head"):
                if all(math.hypot(cx - ou, cy - ov) >= 0.012 for ou, ov, _ in obs_uv):
                    obs_uv.append((cx, cy, float(d.get("conf", 0.3))))
            elif lbl in ("car", "van", "truck", "bus", "motorcycle"):
                pos_v = self._project_point_enu(cx, float(bn[3]), cam, pose.enu_m, metric_depth, target_z_m=0.5)
                if pos_v is not None:
                    vehicles.append({"cls": lbl, "enu_m": [pos_v[0], pos_v[1]], "conf": round(float(d.get("conf", 0.5)), 2)})

        # 3) Bildraum-Tracking (stabile IDs ohne ENU-Teleport!) + ENU-Projektion
        now_m = pframe.ts_mono
        matched_tids = set()
        persons_out: List[Person3D] = []

        for u_n, v_n, _conf in obs_uv[:600]:
            pos = self._project_point_enu(u_n, v_n, cam, pose.enu_m, metric_depth, target_z_m=1.60)
            if pos is None:
                continue
            e_m, n_m = pos

            best_tid = None
            best_d = 0.032  # ~3.2% Bildbreite Gate
            for tid, tr in self._tracks.items():
                if tid in matched_tids:
                    continue
                d_uv = math.hypot(u_n - tr["u"], v_n - tr["v"])
                if d_uv < best_d:
                    best_d = d_uv
                    best_tid = tid

            if best_tid is not None:
                tr = self._tracks[best_tid]
                dt = max(0.05, now_m - tr["ts"])
                vx = float(np.clip((e_m - tr["e"]) / dt, -5.0, 5.0))
                vy = float(np.clip((n_m - tr["n"]) / dt, -5.0, 5.0))
                tr["u"] = 0.6 * tr["u"] + 0.4 * u_n
                tr["v"] = 0.6 * tr["v"] + 0.4 * v_n
                tr["e"] = 0.55 * tr["e"] + 0.45 * e_m
                tr["n"] = 0.55 * tr["n"] + 0.45 * n_m
                tr["vx"] = 0.6 * tr["vx"] + 0.4 * vx
                tr["vy"] = 0.6 * tr["vy"] + 0.4 * vy
                tr["hits"] += 1
                tr["ts"] = now_m
                matched_tids.add(best_tid)
                tid_use = best_tid
            else:
                tid_use = self._next_id
                self._next_id += 1
                self._tracks[tid_use] = {
                    "u": u_n,
                    "v": v_n,
                    "e": e_m,
                    "n": n_m,
                    "vx": 0.0,
                    "vy": 0.0,
                    "hits": 1,
                    "ts": now_m,
                }
                matched_tids.add(tid_use)

        # Coasting / Cleanup abgelaufener Tracks
        expired = [tid for tid, tr in self._tracks.items() if (now_m - tr["ts"]) > 2.5]
        for tid in expired:
            del self._tracks[tid]

        cell_counts: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        pts_for_map: List[Tuple[int, str, float, float, float, float, float]] = []
        cs = self.map3d.cell_size_m

        for tid, tr in self._tracks.items():
            missed_s = max(0.0, now_m - tr["ts"])
            state = "tracked" if tid in matched_tids else "coasting"
            p3 = Person3D(
                track_id=tid,
                e_m=tr["e"],
                n_m=tr["n"],
                z_m=1.65,
                vx_ms=tr["vx"],
                vy_ms=tr["vy"],
                u_norm=tr["u"],
                v_norm=tr["v"],
                hits=int(tr["hits"]),
                state=state,
                missed_s=round(missed_s, 2),
            )
            persons_out.append(p3)
            cxy = (int(math.floor(p3.e_m / cs)), int(math.floor(p3.n_m / cs)))
            cell_counts.setdefault(cxy, []).append((p3.vx_ms, p3.vy_ms))
            pts_for_map.append((tid, "head", p3.e_m, p3.n_m, p3.z_m, p3.vx_ms, p3.vy_ms))

        # 4) In gemeinsame 3D-Karte einspeisen
        area_m2 = cs * cs
        cdens = {
            k: (len(vs) / area_m2, sum(v[0] for v in vs) / len(vs), sum(v[1] for v in vs) / len(vs))
            for k, vs in cell_counts.items()
        }
        if cdens or pts_for_map:
            self.map3d.ingest_camera_observation(pframe.cam_id, cdens, points=pts_for_map, now=pframe.ts_wall)

        return SpatialFrame(
            cam_id=pframe.cam_id,
            ts_wall=pframe.ts_wall,
            persons=persons_out,
            vehicles=vehicles,
            depth_scale=calib.scale,
            depth_shift_m=calib.shift_m,
            depth_calib_source=calib.source,
            laser_points_used=calib.points_used,
            map3d_rev=self.map3d._static_rev,
        )
