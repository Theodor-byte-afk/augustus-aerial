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
from live_pointcloud import _optimal_assign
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
        g = cam.point_to_ground(u_px, v_px, float(target_z_m), 120.0)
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

        # 2) Kopfpunkte + VisDrone-Personen sauber fusionieren (1 Person = genau 1 Punkt per Bildraum-NMS!)
        raw_uv: List[Tuple[float, float, float]] = []
        vehicles: List[Dict[str, Any]] = []
        for d in pframe.detections:
            lbl = str(d.get("label") or "").lower()
            bn = d.get("bbox_norm")
            if not bn or len(bn) < 4:
                continue
            cx = 0.5 * (float(bn[0]) + float(bn[2]))
            cy = float(bn[1]) + 0.14 * (float(bn[3]) - float(bn[1]))
            if lbl in ("person", "head"):
                raw_uv.append((cx, cy, float(d.get("conf", 0.35)) + 0.05))
            elif lbl in ("car", "van", "truck", "bus", "motorcycle"):
                pos_v = self._project_point_enu(cx, float(bn[3]), cam, pose.enu_m, metric_depth, target_z_m=0.5)
                if pos_v is not None:
                    vehicles.append({"cls": lbl, "enu_m": [pos_v[0], pos_v[1]], "conf": round(float(d.get("conf", 0.5)), 2)})
        for hp in pframe.head_points:
            raw_uv.append((hp.u_norm, hp.v_norm, float(hp.conf)))

        # Konfidenz-sortiertes Bildraum-NMS (verhindert Doppelpunkte auf Kopf + Torso derselben Person!)
        raw_uv.sort(key=lambda x: -x[2])
        obs_uv: List[Tuple[float, float, float, float, float]] = []
        for u_n, v_n, conf in raw_uv:
            if len(obs_uv) >= 500:
                break
            if any(math.hypot(u_n - ou, v_n - ov) < 0.012 for ou, ov, _, _, _ in obs_uv):
                continue
            pos = self._project_point_enu(u_n, v_n, cam, pose.enu_m, metric_depth, target_z_m=1.60)
            if pos is None:
                continue
            obs_uv.append((u_n, v_n, conf, pos[0], pos[1]))

        # 3) Optimale Hungarian-Zuordnung im Bildraum mit Geschwindigkeits-Prädiktion (0 ID-Swaps, 0 Teleport!)
        now_m = pframe.ts_mono
        tids = list(self._tracks.keys())
        matched_tids = set()
        matched_obs = set()

        if tids and obs_uv:
            BIG = 1e6
            cost = np.full((len(tids), len(obs_uv)), BIG, dtype=np.float64)
            for ri, tid in enumerate(tids):
                tr = self._tracks[tid]
                dt_p = max(0.02, min(0.6, now_m - tr["ts"]))
                pu = tr["u"] + tr["vu"] * dt_p
                pv = tr["v"] + tr["vv"] * dt_p
                gate = 0.042 if tr["hits"] >= 3 else 0.032
                if tr.get("coasting", False):
                    gate *= 1.35
                bonus = 0.08 if tr["hits"] >= 3 else 0.0
                for ci, (ou, ov, _oc, _oe, _on) in enumerate(obs_uv):
                    d_uv = math.hypot(ou - pu, ov - pv)
                    if d_uv <= gate:
                        cost[ri, ci] = max(0.0, d_uv / gate - bonus)

            for ri, ci in _optimal_assign(cost, max_cost=1.0):
                tid = tids[ri]
                ou, ov, _oc, oe, on = obs_uv[ci]
                tr = self._tracks[tid]
                dt = max(0.05, min(1.0, now_m - tr["ts"]))
                new_vu = float(np.clip((ou - tr["u"]) / dt, -0.35, 0.35))
                new_vv = float(np.clip((ov - tr["v"]) / dt, -0.35, 0.35))
                new_vx = float(np.clip((oe - tr["e"]) / dt, -4.5, 4.5))
                new_vy = float(np.clip((on - tr["n"]) / dt, -4.5, 4.5))

                # Glatte EMA direkt auf der Person (minimales Zittern, schnelles Mitgehen)
                tr["u"] = 0.55 * tr["u"] + 0.45 * ou
                tr["v"] = 0.55 * tr["v"] + 0.45 * ov
                tr["vu"] = 0.65 * tr["vu"] + 0.35 * new_vu
                tr["vv"] = 0.65 * tr["vv"] + 0.35 * new_vv
                tr["e"] = 0.55 * tr["e"] + 0.45 * oe
                tr["n"] = 0.55 * tr["n"] + 0.45 * on
                tr["vx"] = 0.65 * tr["vx"] + 0.35 * new_vx
                tr["vy"] = 0.65 * tr["vy"] + 0.35 * new_vy
                tr["hits"] += 1
                tr["ts"] = now_m
                tr["coasting"] = False
                matched_tids.add(tid)
                matched_obs.add(ci)

        # Unmatched Tracks: sanftes Bildraum-Coasting (behält ID über kurze Verdeckung stabil!)
        expired = []
        for tid, tr in self._tracks.items():
            if tid in matched_tids:
                continue
            missed_s = now_m - tr["ts"]
            limit_s = 2.2 if tr["hits"] >= 3 else 0.7
            if missed_s > limit_s:
                expired.append(tid)
                continue
            dt_c = max(0.02, min(0.25, now_m - tr.get("last_coast_ts", tr["ts"])))
            tr["u"] = float(np.clip(tr["u"] + tr["vu"] * dt_c, 0.0, 1.0))
            tr["v"] = float(np.clip(tr["v"] + tr["vv"] * dt_c, 0.0, 1.0))
            tr["vu"] *= 0.72
            tr["vv"] *= 0.72
            tr["vx"] *= 0.80
            tr["vy"] *= 0.80
            tr["coasting"] = True
            tr["last_coast_ts"] = now_m
        for tid in expired:
            del self._tracks[tid]

        # Neue Tracks nur anlegen, wenn kein aktiver/coastender Track direkt daneben liegt (Duplicate Guard!)
        for ci, (ou, ov, _oc, oe, on) in enumerate(obs_uv):
            if ci in matched_obs:
                continue
            if any(math.hypot(ou - tr["u"], ov - tr["v"]) < 0.011 for tr in self._tracks.values()):
                continue
            tid_new = self._next_id
            self._next_id += 1
            self._tracks[tid_new] = {
                "u": ou,
                "v": ov,
                "vu": 0.0,
                "vv": 0.0,
                "e": oe,
                "n": on,
                "vx": 0.0,
                "vy": 0.0,
                "hits": 1,
                "ts": now_m,
                "coasting": False,
                "last_coast_ts": now_m,
            }

        persons_out: List[Person3D] = []
        cell_counts: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        pts_for_map: List[Tuple[int, str, float, float, float, float, float]] = []
        cs = self.map3d.cell_size_m

        for tid, tr in self._tracks.items():
            missed_s = max(0.0, now_m - tr["ts"])
            state = "tracked" if not tr.get("coasting", False) else "coasting"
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
