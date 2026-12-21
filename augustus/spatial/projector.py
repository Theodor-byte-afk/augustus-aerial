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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except Exception:
    _scipy_lsa = None

from augustus.contracts import PerceptionFrame, Person3D, SpatialFrame
from augustus.sensors.laser_calib import LaserDepthCalibrator
from camera_model import CameraModel
from live_pointcloud import _optimal_assign
from unified_map_3d import UnifiedMap3D


def _fast_optimal_assign(cost: np.ndarray, max_cost: float = 1.0) -> List[Tuple[int, int]]:
    """C-beschleunigte optimale Zuordnung (scipy linear_sum_assignment), Fallback auf Python-Hungarian."""
    if cost.size == 0:
        return []
    if _scipy_lsa is not None:
        rows, cols = _scipy_lsa(cost)
        return [(int(r), int(c)) for r, c in zip(rows, cols) if float(cost[r, c]) <= max_cost]
    return _optimal_assign(cost, max_cost=max_cost)


class _SpatialGrid2D:
    """O(1)-Nachbarschaftsprüfung im normierten Bildraum [0..1]² statt O(N²)-Schleife."""

    def __init__(self, radius: float) -> None:
        self.r = max(1e-5, float(radius))
        self.r2 = self.r * self.r
        self.inv_r = 1.0 / self.r
        self._cells: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}

    def has_near(self, u: float, v: float) -> bool:
        cx = int(math.floor(u * self.inv_r))
        cy = int(math.floor(v * self.inv_r))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                pts = self._cells.get((cx + dx, cy + dy))
                if pts:
                    for pu, pv in pts:
                        du = u - pu
                        dv = v - pv
                        if du * du + dv * dv < self.r2:
                            return True
        return False

    def add(self, u: float, v: float) -> None:
        cx = int(math.floor(u * self.inv_r))
        cy = int(math.floor(v * self.inv_r))
        self._cells.setdefault((cx, cy), []).append((u, v))


class SpatialProjector:
    """Schicht-3-Kern: Laser-Eichung + metrische 3D-Punktwolke + `UnifiedMap3D`."""

    def __init__(
        self,
        unified_map: Optional[UnifiedMap3D] = None,
        cell_size_m: float = 2.0,
        enable_video_3d_recon: bool = True,
        scene_recon_interval_s: float = 5.0,
    ) -> None:
        self.map3d = unified_map if unified_map is not None else UnifiedMap3D(cell_size_m=cell_size_m)
        self.laser_calibrator = LaserDepthCalibrator()
        self.enable_video_3d_recon = bool(enable_video_3d_recon)
        self._scene_recon_interval_s = max(1.0, float(scene_recon_interval_s))
        self._last_scene_recon_mono: float = -1e9
        self._scene_recon_done: bool = False
        self._next_id = 1
        self._tracks: Dict[int, Dict[str, float]] = {}
        self._track_skeletons: Dict[int, Dict[str, Any]] = {}  # Nur intern im RAM (nie im Datenvertrag!)
        self._next_veh_id = 1
        self._veh_tracks: Dict[int, Dict[str, Any]] = {}

    def reset_scene_reconstruction(self) -> None:
        """Setzt den Zeitstempel der Live-Video-3D-Rekonstruktion zurück (z. B. nach Kamera-/Videowechsel)."""
        self._last_scene_recon_mono = -1e9
        self._scene_recon_done = False

    def get_track_skeleton(self, track_id: int) -> Optional[Dict[str, Any]]:
        """Liefert die internen Skelett-Keypoints eines Tracks ausschließlich für den lokalen Overlay-Renderer."""
        rec = self._track_skeletons.get(int(track_id))
        return dict(rec) if rec is not None else None

    @staticmethod
    def _extract_skeleton_head_uv(sk: Dict[str, Any]) -> Tuple[float, float]:
        """Kopf-Anker eines Skeletts aus Nase/Augen/Ohren (kpts 0..4), Fallback oberes 14%-Box-Segment."""
        kpts = sk.get("kpts_norm") or []
        head_pts = [(float(kpts[i][0]), float(kpts[i][1])) for i in range(min(5, len(kpts))) if len(kpts[i]) >= 3 and float(kpts[i][2]) >= 0.25]
        if head_pts:
            return sum(p[0] for p in head_pts) / len(head_pts), sum(p[1] for p in head_pts) / len(head_pts)
        b = sk.get("bbox_norm") or [0.5, 0.5, 0.5, 0.5]
        return 0.5 * (float(b[0]) + float(b[2])), float(b[1]) + 0.14 * (float(b[3]) - float(b[1]))

    def _attach_skeletons_to_tracks(
        self,
        skeletons: List[Dict[str, Any]],
        now_m: float,
        cam: CameraModel,
        pose_enu: Tuple[float, float, float],
        metric_depth: Optional[np.ndarray],
        laser_plane: Optional[Tuple[np.ndarray, float]],
    ) -> None:
        """
        Reichert bestehende Tracks optional mit 17-Keypoint-Skeletten an (1:1 Hungarian, gleiche Track-ID #k).
          - Punkt ohne Skelett bleibt unverändert erhalten (has_skeleton=False).
          - Skelett ohne Punkt erzeugt nur bei hoher Konfidenz (>=0.55) einen neuen Track.
          - Liegende Person (posture=='lying') wird mit z=0.30m statt 1.60m auf den Boden projiziert.
          - Keypoints verfallen automatisch nach 2.0 s ohne Skelett-Match.
        """
        # 1) Veraltete / abgelaufene Skelett-Einträge bereinigen (2.0 s Timeout oder Track gelöscht)
        for tid in list(self._track_skeletons.keys()):
            if tid not in self._tracks or (now_m - float(self._track_skeletons[tid]["ts"])) > 2.0:
                self._track_skeletons.pop(tid, None)

        if not skeletons:
            return

        tids = list(self._tracks.keys())
        matched_tids = set()
        matched_skels = set()

        if tids:
            BIG = 1e6
            cost = np.full((len(tids), len(skeletons)), BIG, dtype=np.float64)
            for si, sk in enumerate(skeletons):
                su, sv = self._extract_skeleton_head_uv(sk)
                b = sk.get("bbox_norm") or [0.0, 0.0, 0.0, 0.0]
                bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                for ri, tid in enumerate(tids):
                    tr = self._tracks[tid]
                    tu, tv = float(tr["u"]), float(tr["v"])
                    d_head = math.hypot(tu - su, tv - sv)
                    in_box = (bx1 <= tu <= bx2) and (by1 <= tv <= by2)
                    if in_box or d_head <= 0.045:
                        # Bevorzugt nahen Kopf-Anker, erlaubt aber auch Treffer innerhalb der Skelett-Box
                        cost[ri, si] = min(0.99, d_head / 0.08 + (0.0 if in_box else 0.15))

            for ri, si in _fast_optimal_assign(cost, max_cost=1.0):
                tid = tids[ri]
                sk = skeletons[si]
                matched_tids.add(tid)
                matched_skels.add(si)
                new_kpts = sk.get("kpts_norm") or []
                old_rec = self._track_skeletons.get(tid)
                if old_rec is not None and len(old_rec.get("kpts_norm", [])) == len(new_kpts) == 17:
                    # Direkte EMA-Glättung (0.20 alt + 0.80 neu -> kein Nachziehen bei laufenden Personen!)
                    old_k = old_rec["kpts_norm"]
                    sm_kpts = []
                    for k in range(17):
                        if float(new_kpts[k][2]) >= 0.20 and float(old_k[k][2]) >= 0.20:
                            sm_kpts.append([
                                round(0.20 * float(old_k[k][0]) + 0.80 * float(new_kpts[k][0]), 4),
                                round(0.20 * float(old_k[k][1]) + 0.80 * float(new_kpts[k][1]), 4),
                                round(float(new_kpts[k][2]), 2),
                            ])
                        else:
                            sm_kpts.append([round(float(new_kpts[k][0]), 4), round(float(new_kpts[k][1]), 4), round(float(new_kpts[k][2]), 2)])
                else:
                    sm_kpts = [[round(float(kp[0]), 4), round(float(kp[1]), 4), round(float(kp[2]), 2)] for kp in new_kpts]

                posture = str(sk.get("posture") or "normal")
                su_h, sv_h = self._extract_skeleton_head_uv({"kpts_norm": sm_kpts, "bbox_norm": sk.get("bbox_norm")})
                self._track_skeletons[tid] = {
                    "kpts_norm": sm_kpts,
                    "anchor_uv": (su_h, sv_h),
                    "posture": posture,
                    "conf": float(sk.get("conf", 0.5)),
                    "ts": now_m,
                }
                # Liegende Person -> exakte Bodenprojektion auf z = 0.30 m statt 1.60 m!
                if posture == "lying":
                    tr = self._tracks[tid]
                    b = sk.get("bbox_norm") or [tr["u"], tr["v"], tr["u"], tr["v"]]
                    cx_l = 0.5 * (float(b[0]) + float(b[2]))
                    cy_l = 0.5 * (float(b[1]) + float(b[3]))
                    pos_l = self._project_point_enu(cx_l, cy_l, cam, pose_enu, metric_depth, target_z_m=0.30, laser_plane=laser_plane)
                    if pos_l is not None:
                        tr["e"], tr["n"] = pos_l[0], pos_l[1]

        # 2) Unmatched Skelette: neuer Track NUR bei hoher Konfidenz (>=0.55) und keinem bestehenden Track im Gate!
        for si, sk in enumerate(skeletons):
            if si in matched_skels:
                continue
            conf_sk = float(sk.get("conf", 0.0))
            if conf_sk < 0.55:
                continue
            su, sv = self._extract_skeleton_head_uv(sk)
            if any(math.hypot(su - float(tr["u"]), sv - float(tr["v"])) <= 0.045 for tr in self._tracks.values()):
                continue
            posture = str(sk.get("posture") or "normal")
            z_proj = 0.30 if posture == "lying" else 1.60
            pos_s = self._project_point_enu(su, sv, cam, pose_enu, metric_depth, target_z_m=z_proj, laser_plane=laser_plane)
            if pos_s is None:
                continue
            tid_new = self._next_id
            self._next_id += 1
            self._tracks[tid_new] = {
                "u": su,
                "v": sv,
                "vu": 0.0,
                "vv": 0.0,
                "e": pos_s[0],
                "n": pos_s[1],
                "vx": 0.0,
                "vy": 0.0,
                "hits": 2,  # Hochkonfidentes Skelett im Vordergrund direkt bestätigen
                "ts": now_m,
                "coasting": False,
                "last_coast_ts": now_m,
            }
            new_kpts = sk.get("kpts_norm") or []
            self._track_skeletons[tid_new] = {
                "kpts_norm": [[round(float(kp[0]), 4), round(float(kp[1]), 4), round(float(kp[2]), 2)] for kp in new_kpts],
                "posture": posture,
                "conf": conf_sk,
                "ts": now_m,
            }

    @staticmethod
    def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ix1 = max(a[0], b[0])
        iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2])
        iy2 = min(a[3], b[3])
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
        ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / max(1e-6, aa + ba - inter)

    def _update_vehicle_tracks(
        self,
        raw_vehs: List[Dict[str, Any]],
        now_m: float,
        person_uvs: Optional[List[Tuple[float, float]]] = None,
    ) -> List[Dict[str, Any]]:
        """Stabiler Objekt-Tracker für Fahrzeuge (Schwelle >=0.50, Größen-/Menschen-Guard, Geschwindigkeit, Coasting)."""
        # 1) Plausibilitätsprüfung + Pro-Frame IoU-NMS
        raw_vehs.sort(key=lambda x: -float(x["conf"]))
        obs_vehs: List[Dict[str, Any]] = []
        p_uvs = person_uvs or []
        for v in raw_vehs:
            if float(v["conf"]) < 0.50:
                continue
            b = v["bbox"]
            bw = max(0.0, b[2] - b[0])
            bh = max(0.0, b[3] - b[1])
            area = bw * bh
            # Unrealistisch winzige (<0.2%) oder riesige (>35%) Boxen verwerfen
            if area < 0.002 or area > 0.35:
                continue
            # Menschen-in-Box-Guard: >= 4 Personenköpfe in einer Box -> Menschengruppe, KEIN Lkw/Auto!
            if p_uvs:
                inside = sum(1 for pu, pv in p_uvs if b[0] <= pu <= b[2] and b[1] <= pv <= b[3])
                if inside >= 4:
                    continue
            if any(self._box_iou(b, o["bbox"]) >= 0.32 for o in obs_vehs):
                continue
            obs_vehs.append(v)

        vids = list(self._veh_tracks.keys())
        matched_v = set()
        matched_o = set()

        if vids and obs_vehs:
            BIG = 1e6
            cost = np.full((len(vids), len(obs_vehs)), BIG, dtype=np.float64)
            for ri, vid in enumerate(vids):
                tr = self._veh_tracks[vid]
                tb = tr["bbox"]
                tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
                for ci, ov in enumerate(obs_vehs):
                    ob = ov["bbox"]
                    iou = self._box_iou(tb, ob)
                    ocx, ocy = 0.5 * (ob[0] + ob[2]), 0.5 * (ob[1] + ob[3])
                    cdist = math.hypot(ocx - tcx, ocy - tcy)
                    if iou >= 0.12 or cdist <= 0.11:
                        cost[ri, ci] = max(0.0, (1.0 - iou) * 0.65 + (cdist / 0.11) * 0.35)

            for ri, ci in _fast_optimal_assign(cost, max_cost=1.0):
                vid = vids[ri]
                ov = obs_vehs[ci]
                tr = self._veh_tracks[vid]
                dt = max(0.05, min(1.5, now_m - tr["ts"]))
                old_e, old_n = tr["enu"]
                tb = tr["bbox"]
                ob = ov["bbox"]
                new_e = 0.58 * old_e + 0.42 * ov["enu"][0]
                new_n = 0.58 * old_n + 0.42 * ov["enu"][1]
                inst_spd = math.hypot(new_e - old_e, new_n - old_n) / dt
                tr["speed_ms"] = 0.70 * float(tr.get("speed_ms", 0.0)) + 0.30 * min(18.0, inst_spd)
                tr["bbox"] = (
                    0.58 * tb[0] + 0.42 * ob[0],
                    0.58 * tb[1] + 0.42 * ob[1],
                    0.58 * tb[2] + 0.42 * ob[2],
                    0.58 * tb[3] + 0.42 * ob[3],
                )
                tr["enu"] = (new_e, new_n)
                tr["conf"] = max(float(ov["conf"]), 0.7 * float(tr["conf"]) + 0.3 * float(ov["conf"]))
                tr["votes"][ov["cls"]] = tr["votes"].get(ov["cls"], 0) + (2 if ov["conf"] >= 0.60 else 1)
                tr["cls"] = max(tr["votes"].items(), key=lambda kv: kv[1])[0]
                tr["hits"] += 1
                tr["ts"] = now_m
                tr["coasting"] = False
                matched_v.add(vid)
                matched_o.add(ci)

        # Coasting für kurzzeitig verdeckte Fahrzeuge (kein Flackern!)
        expired_v = []
        for vid, tr in self._veh_tracks.items():
            if vid in matched_v:
                continue
            missed_s = now_m - tr["ts"]
            limit_s = 2.6 if tr["hits"] >= 2 else 0.9
            if missed_s > limit_s:
                expired_v.append(vid)
            else:
                tr["coasting"] = True
                tr["speed_ms"] = float(tr.get("speed_ms", 0.0)) * 0.85
        for vid in expired_v:
            del self._veh_tracks[vid]

        # Neue Fahrzeug-Tracks anlegen
        for ci, ov in enumerate(obs_vehs):
            if ci in matched_o:
                continue
            vid_new = self._next_veh_id
            self._next_veh_id += 1
            self._veh_tracks[vid_new] = {
                "bbox": ov["bbox"],
                "enu": ov["enu"],
                "cls": ov["cls"],
                "votes": {ov["cls"]: 1},
                "conf": float(ov["conf"]),
                "speed_ms": 0.0,
                "hits": 1,
                "ts": now_m,
                "coasting": False,
            }

        out: List[Dict[str, Any]] = []
        for vid, tr in self._veh_tracks.items():
            spd = round(float(tr.get("speed_ms", 0.0)), 2)
            is_mov = spd >= 0.45
            # Geister-Fahrzeug-Guard: stehende Boxen am Buden-/Zaunrand erst ab conf >= 0.62 und >= 2 Hits!
            if not is_mov and (float(tr["conf"]) < 0.62 or int(tr["hits"]) < 2):
                continue
            if is_mov and tr["hits"] < 2 and tr["conf"] < 0.55:
                continue
            out.append({
                "track_id": f"V{vid}",
                "cls": tr["cls"],
                "enu_m": [round(tr["enu"][0], 2), round(tr["enu"][1], 2)],
                "bbox_norm": [round(x, 4) for x in tr["bbox"]],
                "conf": round(float(tr["conf"]), 2),
                "speed_ms": spd,
                "is_moving": is_mov,
                "hits": int(tr["hits"]),
                "state": "coasting" if tr["coasting"] else "tracked",
            })
        return out

    @staticmethod
    def _ray_enu_unit(u_norm: float, v_norm: float, cam: CameraModel) -> np.ndarray:
        """Normierter 3D-Kamerastrahl (E, N, U) via Satz des Pythagoras (||r|| = 1)."""
        u_px = float(np.clip(u_norm, 0.0, 1.0)) * cam.width_px
        v_px = float(np.clip(v_norm, 0.0, 1.0)) * cam.height_px
        r_ray, f_ray, u_ray = cam.ray_components(np.array([u_px]), np.array([v_px]))
        e_d, n_d = cam._to_enu(r_ray, f_ray)
        vec = np.array([float(e_d[0]), float(n_d[0]), float(u_ray[0])], dtype=np.float64)
        nrm = float(np.linalg.norm(vec))
        return vec / nrm if nrm > 1e-9 else np.array([0.0, 1.0, -0.5], dtype=np.float64)

    @classmethod
    def _fit_laser_ground_plane(
        cls,
        cam: CameraModel,
        laser_points: List[Any],
    ) -> Optional[Tuple[np.ndarray, float, int]]:
        """
        Rechnet aus >= 3 echten Abstandslaser-Messpunkten `(u, v, distance_m)` die 3D-Bodenebene
        `n · P = D` (im Kamera-ENU-System, ohne Vorwissen über Kamerahöhe oder Platzgefälle!).
        Liefert `(unit_normal, D, points_used)` oder `None`.
        """
        pts: List[np.ndarray] = []
        for lp in laser_points or []:
            if float(getattr(lp, "quality", 1.0)) < 0.2:
                continue
            d_m = float(getattr(lp, "distance_m", 0.0))
            if not (1.0 <= d_m <= 200.0):
                continue
            ray = cls._ray_enu_unit(float(lp.u_norm), float(lp.v_norm), cam)
            pts.append(ray * d_m)

        if len(pts) < 3:
            return None

        P = np.vstack(pts)  # (N, 3)
        centroid = P.mean(axis=0)
        centered = P - centroid
        # Prüfe ob die 3+ Punkte ein echtes 2D-Dreieck aufspannen (nicht kollinear)
        _u, svals, vh = np.linalg.svd(centered, full_matrices=False)
        if len(svals) >= 2 and svals[1] > 0.35:
            normal = vh[-1].astype(np.float64)
            nrm = float(np.linalg.norm(normal))
            if nrm > 1e-9:
                normal = normal / nrm
                if normal[2] < 0.0:
                    normal = -normal
                # Plausibilitätsprüfung: Bodenebene darf max. ~30° geneigt sein (nz >= 0.85)
                if normal[2] >= 0.85:
                    plane_d = float(np.dot(normal, centroid))
                    if -80.0 <= plane_d <= -1.2:  # Kamera liegt 1.2m..80m über der Bodenebene
                        return normal, plane_d, len(pts)

        # Robuster Fallback bei kollinearen Boden-Laserpunkten: horizontale Ebene über Median-Z (Pythagoras)
        z_med = float(np.median(P[:, 2]))
        if -80.0 <= z_med <= -1.2:
            return np.array([0.0, 0.0, 1.0], dtype=np.float64), z_med, len(pts)
        return None

    def _project_point_enu(
        self,
        u_norm: float,
        v_norm: float,
        cam: CameraModel,
        pose_enu: Tuple[float, float, float],
        metric_depth: Optional[np.ndarray],
        target_z_m: float = 1.60,
        laser_plane: Optional[Tuple[np.ndarray, float]] = None,
    ) -> Optional[Tuple[float, float]]:
        u_px = float(np.clip(u_norm, 0.0, 1.0)) * cam.width_px
        v_px = float(np.clip(v_norm, 0.0, 1.0)) * cam.height_px

        # 1) Bevorzugt: echte 3-Punkt-Laser-Bodenebene (n·P = D + z_obj) -> ~0.30m Genauigkeit ohne Tiefen-Rauschen!
        if laser_plane is not None:
            normal, plane_d = laser_plane
            ray = self._ray_enu_unit(u_norm, v_norm, cam)
            denom = float(np.dot(normal, ray))
            if denom < -1e-4:
                t_m = (plane_d + float(target_z_m)) / denom
                if 1.5 <= t_m <= 120.0 and math.isfinite(t_m):
                    p_rel = ray * t_m
                    return round(pose_enu[0] + float(p_rel[0]), 2), round(pose_enu[1] + float(p_rel[1]), 2)

        # 2) Zweite Wahl: laser-geeichte Tiefenkarte (wenn vorhanden)
        if metric_depth is not None and metric_depth.size > 0:
            dh, dw = metric_depth.shape[:2]
            gx = int(np.clip(round(u_norm * (dw - 1)), 0, dw - 1))
            gy = int(np.clip(round(v_norm * (dh - 1)), 0, dh - 1))
            d_m = float(metric_depth[gy, gx])
            if 1.5 <= d_m <= 120.0 and math.isfinite(d_m):
                r_ray, f_ray, _u_ray = cam.ray_components(np.array([u_px]), np.array([v_px]))
                e_rel, n_rel = cam._to_enu(r_ray * d_m, f_ray * d_m)
                return round(pose_enu[0] + float(e_rel[0]), 2), round(pose_enu[1] + float(n_rel[0]), 2)

        # 3) Fallback: exakte Strahl×Bodenebene-Projektion über Kamerapose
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

        # 1) Laser-Eichung: 3-Punkt-Bodenebene (für ~0.30m Personen/Autos) + Tiefenkarte (für 3D-Umgebung)
        metric_depth, calib = self.laser_calibrator.calibrate(pframe.depth_map_rel, pframe.laser_points)
        lp_fit = self._fit_laser_ground_plane(cam, pframe.laser_points)
        laser_plane = (lp_fit[0], lp_fit[1]) if lp_fit is not None else None
        laser_plane_pts = lp_fit[2] if lp_fit is not None else 0

        # 2) Kopfpunkte + VisDrone-Personen sauber fusionieren (1 Person = genau 1 Punkt per Bildraum-NMS!)
        raw_uv: List[Tuple[float, float, float]] = []
        raw_vehs: List[Dict[str, Any]] = []
        for d in pframe.detections:
            lbl = str(d.get("label") or "").lower()
            bn = d.get("bbox_norm")
            if not bn or len(bn) < 4:
                continue
            x1, y1, x2, y2 = float(bn[0]), float(bn[1]), float(bn[2]), float(bn[3])
            cx = 0.5 * (x1 + x2)
            cy = y1 + 0.14 * (y2 - y1)
            if lbl in ("person", "head"):
                raw_uv.append((cx, cy, float(d.get("conf", 0.35)) + 0.05))
            elif lbl in ("car", "van", "truck", "bus", "motorcycle", "bicycle"):
                pos_v = self._project_point_enu(cx, y2, cam, pose.enu_m, metric_depth, target_z_m=0.5, laser_plane=laser_plane)
                if pos_v is None:
                    pos_v = (0.0, 15.0)
                raw_vehs.append({
                    "cls": lbl,
                    "bbox": (x1, y1, x2, y2),
                    "enu": pos_v,
                    "conf": float(d.get("conf", 0.25)),
                })
        person_uvs = [(u, v) for u, v, _ in raw_uv]
        vehicles = self._update_vehicle_tracks(raw_vehs, pframe.ts_mono, person_uvs=person_uvs)
        for hp in pframe.head_points:
            raw_uv.append((hp.u_norm, hp.v_norm, float(hp.conf)))

        # Konfidenz-sortiertes Bildraum-NMS via O(1)-Spatial-Grid (verhindert Doppelpunkte auf Kopf + Torso!)
        raw_uv.sort(key=lambda x: -x[2])
        obs_uv: List[Tuple[float, float, float, float, float]] = []
        nms_grid = _SpatialGrid2D(radius=0.012)
        for u_n, v_n, conf in raw_uv:
            if len(obs_uv) >= 500:
                break
            if nms_grid.has_near(u_n, v_n):
                continue
            pos = self._project_point_enu(u_n, v_n, cam, pose.enu_m, metric_depth, target_z_m=1.60, laser_plane=laser_plane)
            if pos is None:
                continue
            nms_grid.add(u_n, v_n)
            obs_uv.append((u_n, v_n, conf, pos[0], pos[1]))

        # 3) Vektorisierte optimale Hungarian-Zuordnung (NumPy + scipy linear_sum_assignment: < 3 ms bei 400 IDs!)
        now_m = pframe.ts_mono
        tids = list(self._tracks.keys())
        matched_tids = set()
        matched_obs = set()

        if tids and obs_uv:
            BIG = 1e6
            n_t = len(tids)
            pred_u = np.empty(n_t, dtype=np.float64)
            pred_v = np.empty(n_t, dtype=np.float64)
            gates = np.empty(n_t, dtype=np.float64)
            bonuses = np.empty(n_t, dtype=np.float64)
            for ri, tid in enumerate(tids):
                tr = self._tracks[tid]
                dt_p = max(0.02, min(0.6, now_m - tr["ts"]))
                pred_u[ri] = tr["u"] + tr["vu"] * dt_p
                pred_v[ri] = tr["v"] + tr["vv"] * dt_p
                g = 0.042 if tr["hits"] >= 3 else 0.032
                if tr.get("coasting", False):
                    g *= 1.35
                gates[ri] = g
                bonuses[ri] = 0.08 if tr["hits"] >= 3 else 0.0

            obs_u = np.fromiter((o[0] for o in obs_uv), dtype=np.float64, count=len(obs_uv))
            obs_v = np.fromiter((o[1] for o in obs_uv), dtype=np.float64, count=len(obs_uv))
            dist = np.hypot(obs_u[None, :] - pred_u[:, None], obs_v[None, :] - pred_v[:, None])
            valid = dist <= gates[:, None]
            cost = np.where(valid, np.maximum(0.0, dist / gates[:, None] - bonuses[:, None]), BIG)

            for ri, ci in _fast_optimal_assign(cost, max_cost=1.0):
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

        # Neue Tracks nur anlegen, wenn kein aktiver/coastender Track direkt daneben liegt (O(1) Duplicate Guard!)
        dup_grid = _SpatialGrid2D(radius=0.011)
        for tr in self._tracks.values():
            dup_grid.add(tr["u"], tr["v"])
        for ci, (ou, ov, _oc, oe, on) in enumerate(obs_uv):
            if ci in matched_obs:
                continue
            if dup_grid.has_near(ou, ov):
                continue
            dup_grid.add(ou, ov)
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

        # 3b) Optionale 1:1 Skelett-Anreicherung auf bestehende Tracks (gleiche Track-ID #k, Keypoints nur im RAM!)
        skels_in = (pframe.pose_result or {}).get("skeletons") or []
        self._attach_skeletons_to_tracks(skels_in, now_m, cam, pose.enu_m, metric_depth, laser_plane)

        persons_out: List[Person3D] = []
        cell_counts: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        pts_for_map: List[Tuple[int, str, float, float, float, float, float]] = []
        cs = self.map3d.cell_size_m

        for tid, tr in self._tracks.items():
            missed_s = max(0.0, now_m - tr["ts"])
            state = "tracked" if not tr.get("coasting", False) else "coasting"
            sk_rec = self._track_skeletons.get(tid)
            has_sk = sk_rec is not None
            posture_str = str(sk_rec["posture"]) if has_sk else "unknown"
            z_out = 0.30 if posture_str == "lying" else 1.65
            p3 = Person3D(
                track_id=tid,
                e_m=tr["e"],
                n_m=tr["n"],
                z_m=z_out,
                vx_ms=tr["vx"],
                vy_ms=tr["vy"],
                u_norm=tr["u"],
                v_norm=tr["v"],
                hits=int(tr["hits"]),
                state=state,
                missed_s=round(missed_s, 2),
                posture=posture_str,
                has_skeleton=has_sk,
            )
            persons_out.append(p3)
            cxy = (int(math.floor(p3.e_m / cs)), int(math.floor(p3.n_m / cs)))
            cell_counts.setdefault(cxy, []).append((p3.vx_ms, p3.vy_ms))
            pts_for_map.append((tid, "head", p3.e_m, p3.n_m, p3.z_m, p3.vx_ms, p3.vy_ms))

        # 4) Automatische 3D-Umgebungsrekonstruktion live aus Video (Depth Anything V2 + Laser-Eichung + Panoptic)
        if (
            self.enable_video_3d_recon
            and metric_depth is not None
            and pframe.aerial_map is not None
            and pframe.aerial_list
            and not getattr(self.map3d, "_ai_reconstructed_blocks", None)
            and (not self._scene_recon_done or (now_m - self._last_scene_recon_mono) >= self._scene_recon_interval_s)
        ):
            try:
                aspect_wh = float(max(1, pframe.frame_w)) / float(max(1, pframe.frame_h))
                self.map3d.reconstruct_from_frame(
                    cam_id=pframe.cam_id,
                    depth_map=metric_depth,
                    aerial_map=pframe.aerial_map,
                    aerial_list=pframe.aerial_list,
                    camera_enu=pose.enu_m,
                    yaw_deg=pose.yaw_deg,
                    pitch_deg=pose.pitch_deg,
                    fov_h_deg=pose.fov_h_deg,
                    aspect_wh=aspect_wh,
                    merge=self._scene_recon_done,
                    source_label=f"video_3d:{calib.source}",
                    now=pframe.ts_wall,
                )
                self._scene_recon_done = True
                self._last_scene_recon_mono = now_m
            except Exception:
                pass

        # 5) Live-Personen & Dichte in gemeinsame 3D-Karte einspeisen
        area_m2 = cs * cs
        cdens = {
            k: (len(vs) / area_m2, sum(v[0] for v in vs) / len(vs), sum(v[1] for v in vs) / len(vs))
            for k, vs in cell_counts.items()
        }
        if cdens or pts_for_map:
            self.map3d.ingest_camera_observation(pframe.cam_id, cdens, points=pts_for_map, now=pframe.ts_wall)

        calib_src = calib.source
        pts_used = calib.points_used
        if laser_plane is not None:
            calib_src = "laser"
            pts_used = max(pts_used, laser_plane_pts)
        elif calib_src == "default" and pose.kind in ("fixed_calibrated", "ptz_calibrated", "blender_sim_gps_lrf"):
            calib_src = "ground_plane"

        return SpatialFrame(
            cam_id=pframe.cam_id,
            ts_wall=pframe.ts_wall,
            persons=persons_out,
            vehicles=vehicles,
            depth_scale=calib.scale,
            depth_shift_m=calib.shift_m,
            depth_calib_source=calib_src,
            laser_points_used=pts_used,
            map3d_rev=self.map3d._static_rev,
        )
