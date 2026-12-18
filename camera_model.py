"""
Augustus Aerial — Geometrisches Kameramodell für statische/Mast-/Video-Kameras (`camera_model.py`)
===============================================================================================
Reine Pinhole-Geometrie (kein neuronales Netz): Kamera auf Höhe `height_m` über der Bodenebene,
nach unten geneigt um `pitch_deg` (< 0 = Blick nach unten), Gierwinkel `yaw_deg` (0 = Nord).

Lokales Weltsystem: E = Ost, N = Nord, Kamera steht bei (0, 0). Der Boden liegt bei z = 0.

Warum nicht die monokulare Tiefenkarte? Sie ist nur relativ/verrauscht. Für eine feste Kamera mit
bekannter Höhe & Neigung ist der Schnitt Sehstrahl × Bodenebene exakt und über Frames hinweg stabil
— genau das braucht eine realistische Karte (Positionen springen nicht, IDs bleiben stabil).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Plausibilitätsgrenzen für Selbstkalibrierung (Mast/Dach/Drohne) – außerhalb wird verworfen
MIN_HEIGHT_M = 2.0
MAX_HEIGHT_M = 150.0


@dataclass(frozen=True)
class CameraModel:
    height_m: float
    pitch_deg: float          # < 0 = nach unten
    fov_h_deg: float
    width_px: int
    height_px: int
    yaw_deg: float = 0.0

    @property
    def f_px(self) -> float:
        return (self.width_px * 0.5) / math.tan(math.radians(self.fov_h_deg * 0.5))

    @property
    def _phi(self) -> float:
        """Neigung nach unten in rad (positiv)."""
        return math.radians(-float(self.pitch_deg))

    @property
    def horizon_v_px(self) -> float:
        """Bildzeile des Horizonts (Fluchtlinie der Bodenebene)."""
        return self.height_px * 0.5 - self.f_px * math.tan(self._phi)

    # -- Strahlen ------------------------------------------------------------------------------------
    def ray_components(self, u_px: np.ndarray, v_px: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(right, fwd, up) je Einheits-z_c; vektorisiert."""
        f = self.f_px
        x_c = (np.asarray(u_px, dtype=np.float64) - self.width_px * 0.5) / f
        y_c = (np.asarray(v_px, dtype=np.float64) - self.height_px * 0.5) / f
        cp, sp = math.cos(self._phi), math.sin(self._phi)
        fwd = cp - y_c * sp
        up = -sp - y_c * cp
        return x_c, fwd, up

    def _to_enu(self, right: np.ndarray, fwd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        psi = math.radians(self.yaw_deg)
        s, c = math.sin(psi), math.cos(psi)
        return right * c + fwd * s, fwd * c - right * s

    def pixel_to_ground(
        self, u_px: np.ndarray, v_px: np.ndarray, z_m: float = 0.0, max_range_m: float = 400.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Schnitt Sehstrahl × Ebene z = z_m. Rückgabe (E, N, valid) – valid=False über dem Horizont."""
        right, fwd, up = self.ray_components(u_px, v_px)
        dz = float(z_m) - float(self.height_m)  # < 0 wenn Kamera über der Ebene
        valid = up < -1e-4
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(valid, dz / up, 0.0)
        r = t * right
        f = t * fwd
        valid &= (t > 0.0) & (np.hypot(r, f) <= max_range_m)
        e, n = self._to_enu(r, f)
        return e, n, valid

    def point_to_ground(self, u_px: float, v_px: float, z_m: float = 0.0, max_range_m: float = 400.0) -> Optional[Tuple[float, float]]:
        e, n, ok = self.pixel_to_ground(np.array([u_px]), np.array([v_px]), z_m, max_range_m)
        if not bool(ok[0]):
            return None
        return float(e[0]), float(n[0])

    def structure_height(self, u_px: np.ndarray, v_top_px: np.ndarray, ground_range_m: np.ndarray) -> np.ndarray:
        """
        Höhe eines senkrechten Objekts, dessen Fußpunkt bei horizontaler Entfernung `ground_range_m` liegt und
        dessen Oberkante in Bildzeile `v_top_px` erscheint (Billboard-Annahme: Oberkante in gleicher Entfernung).
        """
        right, fwd, up = self.ray_components(u_px, v_top_px)
        horiz = np.hypot(right, fwd)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(horiz > 1e-6, ground_range_m / horiz, 0.0)
        return self.height_m + t * up

    def ground_to_pixel(self, e: float, n: float, z_m: float = 0.0) -> Optional[Tuple[float, float]]:
        psi = math.radians(self.yaw_deg)
        s, c = math.sin(psi), math.cos(psi)
        right = e * c - n * s
        fwd = e * s + n * c
        up = float(z_m) - float(self.height_m)
        cp, sp = math.cos(self._phi), math.sin(self._phi)
        z_c = fwd * cp - up * sp
        y_c = -fwd * sp - up * cp
        if z_c <= 0.3:
            return None
        f = self.f_px
        return self.width_px * 0.5 + f * right / z_c, self.height_px * 0.5 + f * y_c / z_c

    def px_per_meter_at_row(self, v_px: float) -> float:
        """Ungefähre Bildgröße von 1 m (senkrecht) an dieser Bildzeile – steuert Zuordnungs-Gates."""
        dv = float(v_px) - self.horizon_v_px
        if dv <= 1.0:
            return 1.0
        return max(1.0, dv / max(1.0, self.height_m))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "height_m": round(self.height_m, 2),
            "pitch_deg": round(self.pitch_deg, 2),
            "fov_h_deg": round(self.fov_h_deg, 2),
            "horizon_v_norm": round(self.horizon_v_px / max(1, self.height_px), 3),
        }


def load_pose_config(path: Path, video_name: Optional[str]) -> Optional[Dict[str, float]]:
    """Liest `camera_pose.json` → Pose für dieses Video (oder `default`). None wenn nichts hinterlegt."""
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    cand = None
    if video_name and isinstance(data.get("videos"), dict):
        cand = data["videos"].get(video_name)
    if cand is None:
        cand = data.get("default")
    if not isinstance(cand, dict):
        return None
    try:
        h = float(cand["height_m"])
        p = float(cand["pitch_deg"])
        f = float(cand.get("fov_h_deg", 72.0))
    except Exception:
        return None
    if not (MIN_HEIGHT_M <= h <= MAX_HEIGHT_M and -89.0 <= p <= 5.0 and 20.0 <= f <= 140.0):
        return None
    return {"height_m": h, "pitch_deg": p, "fov_h_deg": f}
