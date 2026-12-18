"""
Augustus Aerial — Kamera-Selbstkalibrierung aus Menschenköpfen (`camera_autocalib.py`)
=====================================================================================
Problem: Bei Video-/Foto-/Mast-Kameras ohne Telemetrie war die Kamerapose fest verdrahtet
(22 m Höhe, -35° Nick). Dadurch landeten alle Köpfe an falschen Bodenpositionen und die
3D-Karte war geometrisch komplett falsch.

Lösung (rein 2D-RGB, wie bei der Mavic Pro, KEIN LiDAR): Jeder erkannte Kopf hat in Pixeln
eine Breite `w` und eine Bildzeile `v`. Für eine nickende Kamera (Pitch φ, Höhe h) und einen
Kopf der Breite `w_m` in `z_h` Höhe gilt exakt:

    v - v_h = w_px * (h - z_h) / (w_m * cos φ)             (v_h = Horizontzeile)
    tan φ   = (v_c - v_h) / f_px                            (v_c = Bildmitte, f_px = Brennweite)

=> Lineare Regression `v = v_h + a * w_px` über hunderte Köpfe liefert Horizont `v_h` (-> Nick φ)
   und Steigung `a` (-> Kamerahöhe h). Robust per iterativem Trimmen (RANSAC-artig).
"""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

HEAD_WIDTH_M = 0.19      # mittlere Kopfbox-Breite (inkl. Haare/Mütze) in Metern
HEAD_CENTER_Z_M = 1.58   # Kopfmitte über Boden


class CameraAutoCalibrator:
    """Schätzt Kamera-Nick und -Höhe fortlaufend aus Kopfgrößen (zeitlich geglättet)."""

    def __init__(self, fov_h_deg: float = 72.0, alpha: float = 0.22) -> None:
        self.fov_h_deg = float(fov_h_deg)
        self.alpha = float(alpha)
        self._lock = threading.RLock()
        self._pitch_deg: Optional[float] = None
        self._height_m: Optional[float] = None
        self._depth_scale: float = 1.0
        self.last: Dict[str, Any] = {
            "ok": False,
            "n_heads": 0,
            "n_inliers": 0,
            "r2": 0.0,
            "pitch_deg": -25.0,
            "height_m": 14.0,
            "horizon_v_norm": None,
            "fov_h_deg": self.fov_h_deg,
            "quality": 0.0,
        }

    def reset(self) -> None:
        with self._lock:
            self._pitch_deg = None
            self._height_m = None
            self.last = {**self.last, "ok": False, "n_heads": 0, "n_inliers": 0, "quality": 0.0}

    def pose(self) -> Tuple[float, float]:
        """(pitch_deg < 0, height_m) – bester bekannter Wert (Default für Erst-Frames)."""
        with self._lock:
            p = self._pitch_deg if self._pitch_deg is not None else -25.0
            h = self._height_m if self._height_m is not None else 14.0
            return float(p), float(h)

    @staticmethod
    def _robust_line(w: np.ndarray, v: np.ndarray) -> Optional[Tuple[float, float, np.ndarray, float]]:
        """
        Robuste Regression der Kopfbreite auf die Bildzeile: w = c + k*v  (v exakt, w verrauscht -> kein
        Regressions-Dilutions-Bias!). Rückgabe (v_h, a, inlier_mask, r2) mit v_h = -c/k und a = 1/k,
        sodass weiterhin v = v_h + a*w gilt.
        """
        n = len(w)
        if n < 12:
            return None
        mask = np.ones(n, dtype=bool)
        c = k = 0.0
        for _ in range(8):
            if int(mask.sum()) < 10:
                return None
            A = np.stack([np.ones(int(mask.sum())), v[mask]], axis=1)
            sol, *_ = np.linalg.lstsq(A, w[mask], rcond=None)
            c, k = float(sol[0]), float(sol[1])
            res = w - (c + k * v)
            sig = 1.4826 * float(np.median(np.abs(res[mask] - np.median(res[mask])))) + 1e-6
            new_mask = np.abs(res) <= max(1.6, 2.0 * sig)
            if int(new_mask.sum()) < 10:
                return None
            if np.array_equal(new_mask, mask):
                break
            mask = new_mask
        if k <= 1e-5:
            return None
        v_in, w_in = v[mask], w[mask]
        ss_tot = float(np.sum((w_in - np.mean(w_in)) ** 2)) + 1e-9
        ss_res = float(np.sum((w_in - (c + k * v_in)) ** 2))
        r2 = max(0.0, 1.0 - ss_res / ss_tot)
        return -c / k, 1.0 / k, mask, r2

    def update_from_depth(
        self,
        depth_map: np.ndarray,
        aerial_map: Optional[np.ndarray],
        aerial_list: Optional[Sequence[str]],
        head_sizes: Optional[Sequence[Tuple[float, float, float, float, float]]],
        img_w: int,
        img_h: int,
        v_min: float = 0.45,
        iters: int = 450,
    ) -> Dict[str, Any]:
        """
        Primärverfahren (rein 2D-RGB, KEIN LiDAR): RANSAC-Bodenebene aus der METRISCHEN Tiefenkarte
        (Depth Anything V2 Metric Outdoor). In Kamerakoordinaten gilt für den Boden bei Nick φ und Höhe h:

            cos φ * y + sin φ * z = h        (y = nach unten, z = Tiefe entlang der Sichtachse)

        => lineares Modell A*y + B*z = 1  mit  φ = atan2(B, A),  h = 1/hypot(A, B).
        Die absolute Skala wird zusätzlich über die Pixelbreite erkannter Köpfe (Ø 0.19 m) geprüft:
        `depth_scale = median(f_px * 0.19 / (w_px * Z))` – korrigiert eine zu kleine/große Tiefenschätzung.
        """
        if depth_map is None or depth_map.size == 0:
            return dict(self.last)
        gw, gh = 96, 54
        d = cv2.resize(depth_map.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        s_grid = None
        names = list(aerial_list or [])
        if aerial_map is not None and names:
            s_grid = cv2.resize(aerial_map.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST)

        aspect = float(img_w) / max(1.0, float(img_h))
        fx_n = 0.5 / math.tan(math.radians(self.fov_h_deg / 2.0))
        fy_n = fx_n * aspect
        _uu, vv = np.meshgrid((np.arange(gw) + 0.5) / gw, (np.arange(gh) + 0.5) / gh)
        y_cam = ((vv - 0.5) / fy_n) * d

        sel = (vv >= v_min) & (d > 1.5) & (d < 70.0)
        if s_grid is not None:
            # Zuerst echte Boden-/Personen-Pixel bevorzugen (NIEMALS building_wall/tree als Boden fitten!)
            ground_mask = np.zeros_like(sel)
            for gk in ("road_paved", "open_field", "dirt_track", "person"):
                if gk in names:
                    ground_mask |= (s_grid == names.index(gk))
            if int((sel & ground_mask).sum()) >= 80:
                sel &= ground_mask
            else:
                for ex in ("building_wall", "tree_single", "vegetation", "fence_wall", "car", "van", "truck", "power_pole", "pylon", "bicycle_motorcycle"):
                    if ex in names:
                        sel &= ~(s_grid == names.index(ex))
        Y, Z = y_cam[sel], d[sel]
        n = int(len(Y))
        if n < 60:
            with self._lock:
                self.last = {**self.last, "ok": False, "method": "depth_plane", "quality": 0.0}
                return dict(self.last)

        rng = np.random.default_rng(7)
        best_cnt, best_inl = 0, None
        for _ in range(int(iters)):
            i, j = rng.integers(0, n, 2)
            det = Y[i] * Z[j] - Y[j] * Z[i]
            if abs(det) < 1e-3:
                continue
            A = (Z[j] - Z[i]) / det
            B = (Y[i] - Y[j]) / det
            phi = math.degrees(math.atan2(B, A))
            if not (8.0 <= phi <= 80.0):
                continue
            nrm = math.hypot(A, B)
            if nrm < 1e-6 or not (4.0 <= 1.0 / nrm <= 120.0):
                continue
            res = np.abs(A * Y + B * Z - 1.0) / nrm
            inl = res < (0.06 * Z + 0.35)
            cnt = int(inl.sum())
            if cnt > best_cnt:
                best_cnt, best_inl = cnt, inl
        if best_inl is None or best_cnt < 40:
            with self._lock:
                self.last = {**self.last, "ok": False, "method": "depth_plane", "n_inliers": best_cnt, "quality": 0.0}
                return dict(self.last)

        sol, *_ = np.linalg.lstsq(np.stack([Y[best_inl], Z[best_inl]], axis=1), np.ones(best_cnt), rcond=None)
        A, B = float(sol[0]), float(sol[1])
        phi_deg = math.degrees(math.atan2(B, A))
        h_cam = 1.0 / max(1e-6, math.hypot(A, B))

        # Absolute Skalenprüfung über Kopfgrößen (Pixelbreite * Tiefe ~ konstant für Ø 0.19 m Köpfe)
        depth_scale = 1.0
        n_scale = 0
        head_corr = 0.0
        if head_sizes:
            f_px = (img_w * 0.5) / math.tan(math.radians(self.fov_h_deg / 2.0))
            ratios = []
            widths: List[float] = []
            inv_z: List[float] = []
            for (cx, cy, bw, bh, sc) in head_sizes:
                if sc < 0.30 or bw < 6.0:
                    continue
                gx_i = int(np.clip(round(cx / img_w * (gw - 1)), 0, gw - 1))
                gy_i = int(np.clip(round(cy / img_h * (gh - 1)), 0, gh - 1))
                z_h = float(d[gy_i, gx_i])
                if 2.0 <= z_h <= 60.0:
                    ratios.append((f_px * HEAD_WIDTH_M) / (bw * z_h))
                    widths.append(float(bw))
                    inv_z.append(1.0 / z_h)
            n_scale = len(ratios)
            # Kopfbreiten-Skala NUR verwenden, wenn die Kopfgrößen wirklich dem Pinhole-Modell folgen
            # (Breite ~ 1/Tiefe, Korrelation r >= 0.45) – sonst sind die Boxen unzuverlässig und die
            # metrische Tiefenkarte bleibt unverändert (Skala 1.0).
            head_corr = 0.0
            if n_scale >= 20:
                head_corr = float(np.corrcoef(np.array(widths), np.array(inv_z))[0, 1])
                if not math.isfinite(head_corr):
                    head_corr = 0.0
                if head_corr >= 0.45:
                    depth_scale = float(np.clip(np.median(ratios), 0.6, 1.8))
            n_scale = n_scale if head_corr >= 0.45 else 0

        # Höhe skaliert linear mit der Tiefenskala (Winkel bleiben unverändert)
        h_scaled = h_cam * depth_scale
        quality = float(min(1.0, best_cnt / 400.0) * min(1.0, 0.7 + n_scale / 100.0))
        with self._lock:
            pitch = -float(phi_deg)
            if self._pitch_deg is None or (quality >= 0.45 and abs(pitch - self._pitch_deg) > 18.0):
                self._pitch_deg, self._height_m, self._depth_scale = pitch, float(h_scaled), float(depth_scale)
            else:
                k = self.alpha * max(0.25, quality)
                self._pitch_deg = (1.0 - k) * self._pitch_deg + k * pitch
                self._height_m = (1.0 - k) * float(self._height_m) + k * float(h_scaled)
                self._depth_scale = (1.0 - k) * float(self._depth_scale) + k * float(depth_scale)
            self.last = {
                "ok": True,
                "method": "depth_plane+heads",
                "n_heads": n_scale,
                "n_inliers": best_cnt,
                "n_candidates": n,
                "r2": 0.0,
                "pitch_deg": round(float(self._pitch_deg), 1),
                "height_m": round(float(self._height_m), 1),
                "raw_pitch_deg": round(pitch, 1),
                "raw_height_m": round(float(h_scaled), 1),
                "depth_scale": round(float(self._depth_scale), 3),
                "fov_h_deg": self.fov_h_deg,
                "quality": round(quality, 2),
            }
            return dict(self.last)

    def depth_scale(self) -> float:
        with self._lock:
            return float(getattr(self, "_depth_scale", 1.0) or 1.0)

    def update(
        self,
        head_sizes: Sequence[Tuple[float, float, float, float, float]],
        img_w: int,
        img_h: int,
        min_conf: float = 0.30,
    ) -> Dict[str, Any]:
        """`head_sizes`: Liste (cx, cy, bw_px, bh_px, conf) im Bildkoordinatensystem (Pixel)."""
        pts = [(cy, bw) for (cx, cy, bw, bh, sc) in head_sizes if sc >= min_conf and 4.0 <= bw <= 0.22 * img_w]
        n = len(pts)
        if n < 18:
            with self._lock:
                self.last = {**self.last, "ok": False, "n_heads": n, "quality": 0.0}
                return dict(self.last)

        v = np.array([p[0] for p in pts], dtype=np.float64)
        w = np.array([p[1] for p in pts], dtype=np.float64)
        # Nur sinnvoll, wenn die Kopfgrößen ausreichend variieren (Tiefenstaffelung vorhanden)
        if float(np.percentile(w, 90) - np.percentile(w, 10)) < 2.5:
            with self._lock:
                self.last = {**self.last, "ok": False, "n_heads": n, "quality": 0.0}
                return dict(self.last)

        fit = self._robust_line(w, v)
        if fit is None:
            with self._lock:
                self.last = {**self.last, "ok": False, "n_heads": n, "quality": 0.0}
                return dict(self.last)
        v_h, a, mask, r2 = fit

        f_px = (img_w * 0.5) / math.tan(math.radians(self.fov_h_deg / 2.0))
        c_y = img_h * 0.5
        # Horizont über der Bildmitte -> Kamera blickt nach unten
        tan_phi = (c_y - v_h) / f_px
        phi_deg = math.degrees(math.atan(tan_phi))  # > 0 = Blick nach unten
        if not (0.5 <= phi_deg <= 75.0) or a <= 0.0:
            with self._lock:
                self.last = {**self.last, "ok": False, "n_heads": n, "n_inliers": int(mask.sum()), "r2": round(r2, 3), "quality": 0.0}
                return dict(self.last)

        cos_phi = math.cos(math.radians(phi_deg))
        h_cam = HEAD_CENTER_Z_M + (a * HEAD_WIDTH_M * cos_phi)
        if not (2.5 <= h_cam <= 120.0):
            with self._lock:
                self.last = {**self.last, "ok": False, "n_heads": n, "n_inliers": int(mask.sum()), "r2": round(r2, 3), "quality": 0.0}
                return dict(self.last)

        quality = float(min(1.0, (int(mask.sum()) / 60.0)) * min(1.0, r2 / 0.6))
        with self._lock:
            pitch = -float(phi_deg)
            if self._pitch_deg is None or quality >= 0.5 and abs(pitch - self._pitch_deg) > 25.0:
                self._pitch_deg, self._height_m = pitch, float(h_cam)
            else:
                k = self.alpha * max(0.25, quality)
                self._pitch_deg = (1.0 - k) * self._pitch_deg + k * pitch
                self._height_m = (1.0 - k) * float(self._height_m) + k * float(h_cam)
            self.last = {
                "ok": True,
                "n_heads": n,
                "n_inliers": int(mask.sum()),
                "r2": round(r2, 3),
                "pitch_deg": round(float(self._pitch_deg), 1),
                "height_m": round(float(self._height_m), 1),
                "raw_pitch_deg": round(pitch, 1),
                "raw_height_m": round(float(h_cam), 1),
                "horizon_v_norm": round(float(v_h) / float(img_h), 3),
                "fov_h_deg": self.fov_h_deg,
                "quality": round(quality, 2),
            }
            return dict(self.last)
