"""
Schicht 1/3 — Laserpunkt-Eichung für das Tiefenmodell (`augustus/sensors/laser_calib.py`)
==========================================================================================
Eicht eine relative oder unkalibrierte Tiefenkarte (Depth Anything V2) anhand eines oder
mehrerer Laser-Entfernungsmesspunkte `(u_norm, v_norm, distance_m)` auf echte Meter:
  - 1 Laserpunkt: robuster Median-Skalierungsfaktor `s = dist_laser / depth_rel(u, v)`
    (zeitlich per EMA geglättet gegen Rauschen).
  - >= 2 Laserpunkte mit Tiefen-Spreizung: robuste lineare Eichung `d_metric = scale * d_rel + shift`
    (Theil-Sen-Median-Steigung, ausreißerfest gegen einzelne Reflexionen).
  - 0 Laserpunkte: transparenter Fallback (`source="default"`, `scale=1.0`, `shift=0.0`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from augustus.contracts import LaserPoint


@dataclass(frozen=True)
class LaserCalibrationResult:
    scale: float = 1.0
    shift_m: float = 0.0
    source: str = "default"  # laser | default
    points_used: int = 0
    rmse_m: Optional[float] = None


class LaserDepthCalibrator:
    """Eicht Tiefenkarten per Laser-Entfernungsmesser auf metrische Distanzen."""

    def __init__(
        self,
        ema_alpha: float = 0.25,
        min_scale: float = 0.25,
        max_scale: float = 4.5,
        patch_radius_px: int = 3,
    ) -> None:
        self.ema_alpha = float(max(0.05, min(1.0, ema_alpha)))
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.patch_radius_px = max(1, int(patch_radius_px))
        self._scale_ema: Optional[float] = None
        self._shift_ema: float = 0.0

    def reset(self) -> None:
        self._scale_ema = None
        self._shift_ema = 0.0

    def _sample_depth_patch(self, depth_map: np.ndarray, u_norm: float, v_norm: float) -> Optional[float]:
        h, w = depth_map.shape[:2]
        if h < 2 or w < 2:
            return None
        px = int(np.clip(round(float(u_norm) * (w - 1)), 0, w - 1))
        py = int(np.clip(round(float(v_norm) * (h - 1)), 0, h - 1))
        r = min(self.patch_radius_px, max(0, min(h, w) // 16))
        patch = depth_map[max(0, py - r) : min(h, py + r + 1), max(0, px - r) : min(w, px + r + 1)]
        vals = patch[np.isfinite(patch) & (patch > 0.2)]
        if vals.size == 0:
            return None
        return float(np.median(vals))

    def calibrate(
        self,
        depth_map: Optional[np.ndarray],
        laser_points: List[LaserPoint],
    ) -> Tuple[Optional[np.ndarray], LaserCalibrationResult]:
        """
        Berechnet Skalierung + optionalen Offset aus gültigen Laser-Messpunkten und liefert
        `(metric_depth_map, LaserCalibrationResult)` zurück.
        """
        if depth_map is None or depth_map.size == 0:
            return depth_map, LaserCalibrationResult(scale=1.0, shift_m=0.0, source="default", points_used=0)

        pairs: List[Tuple[float, float]] = []
        for lp in laser_points or []:
            if lp.quality < 0.2 or not (0.5 <= lp.distance_m <= 250.0):
                continue
            d_rel = self._sample_depth_patch(depth_map, lp.u_norm, lp.v_norm)
            if d_rel is not None and d_rel > 0.2:
                pairs.append((d_rel, float(lp.distance_m)))

        if not pairs:
            if self._scale_ema is not None:
                scaled = np.clip(depth_map.astype(np.float32) * self._scale_ema + self._shift_ema, 0.3, 250.0)
                return scaled, LaserCalibrationResult(
                    scale=round(self._scale_ema, 4),
                    shift_m=round(self._shift_ema, 3),
                    source="laser",
                    points_used=0,
                )
            return depth_map, LaserCalibrationResult(scale=1.0, shift_m=0.0, source="default", points_used=0)

        xs = np.array([p[0] for p in pairs], dtype=np.float64)
        ys = np.array([p[1] for p in pairs], dtype=np.float64)

        if len(pairs) >= 2 and float(xs.max() - xs.min()) >= 0.4:
            # Robuste Theil-Sen-Steigung (Median aller Paar-Steigungen) gegen Ausreißer
            slopes: List[float] = []
            for i in range(len(pairs)):
                for j in range(i + 1, len(pairs)):
                    dx = xs[j] - xs[i]
                    if abs(dx) >= 0.25:
                        slopes.append(float((ys[j] - ys[i]) / dx))
            if slopes:
                raw_scale = float(np.median(slopes))
                raw_scale = float(np.clip(raw_scale, self.min_scale, max(self.max_scale, 15.0)))
                raw_shift = float(np.clip(np.median(ys - raw_scale * xs), -60.0, 60.0))
            else:
                raw_scale = float(np.clip(np.median(ys / xs), self.min_scale, self.max_scale))
                raw_shift = 0.0
        else:
            raw_scale = float(np.clip(np.median(ys / xs), self.min_scale, self.max_scale))
            raw_shift = 0.0

        if self._scale_ema is None:
            self._scale_ema = raw_scale
            self._shift_ema = raw_shift
        else:
            a = self.ema_alpha
            self._scale_ema = (1.0 - a) * self._scale_ema + a * raw_scale
            self._shift_ema = (1.0 - a) * self._shift_ema + a * raw_shift

        preds = self._scale_ema * xs + self._shift_ema
        rmse = float(math.sqrt(float(np.mean((preds - ys) ** 2))))
        metric_map = np.clip(depth_map.astype(np.float32) * self._scale_ema + self._shift_ema, 0.3, 250.0)
        return metric_map, LaserCalibrationResult(
            scale=round(self._scale_ema, 4),
            shift_m=round(self._shift_ema, 3),
            source="laser",
            points_used=len(pairs),
            rmse_m=round(rmse, 3),
        )
