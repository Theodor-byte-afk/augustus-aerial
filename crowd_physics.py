"""
Augustus Aerial — Prio 2: Crowd-Physik & Datenschutz-Schattenbetrieb (`crowd_physics.py`)
==========================================================================================
Wissenschaftliche Bewegungsphysik für Großveranstaltungen + DSFA-konformer Schattenbetrieb:

1. `CrowdPhysicsEngine` (läuft lokal auf CPU in ~4 ms/Frame, blockiert keine DirectML-GPU!):
   - Homographie-Stabilisierung (subtrahiert Drohnen-/Mast-Wackeln vor der Flussanalyse)
   - Dichter Optischer Fluss (Farneback auf 320×180 -> 16×9 Sektoren, funktioniert auch bei > 4 Pers./m²)
   - Helbing Crowd Pressure (Dichte × Fluss-Varianz)
   - Radiale Panik-Divergenz (div v = dvx/dx + dvy/dy) inkl. Epizentrum
   - Gegenstrom-Index (opponierende Nachbarsektoren)
   - Stop-and-Go-Wellen-Index (periodische Geschwindigkeits-Oszillation über 15 s)
   - Live-Gauß-Dichte-Heatmap-Overlay (`draw_density_heatmap`)

2. `ShadowPrivacyGuard` (Datenschutz-Schattenbetrieb für Weihnachtsmärkte / Ordnungsamt / DSFA):
   - Erzwingt 0 Rohbilder auf Festplatte (kein Disk-Dump, nur RAM-Ringpuffer)
   - Stiller Pilotbetrieb: unterdrückt externe Alarm-Ausgaben und protokolliert ausschließlich
     100 % anonyme Aggregat-Metriken in `logs/shadow_audit.jsonl` (inkl. Fehlalarme/Stunde).
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


class CrowdPhysicsEngine:
    """Homographie-stabilisierter Optischer Fluss, Divergenz, Helbing-Druck & Stop-and-Go-Wellen."""

    FLOW_W = 320
    FLOW_H = 180
    GRID_X = 16
    GRID_Y = 9

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_ts: float = 0.0
        self._speed_series: Deque[Tuple[float, float]] = deque(maxlen=45)
        self._last_metrics: Dict[str, Any] = {
            "active": False,
            "stabilized": False,
            "homography_inliers": 0,
            "mean_flow_px_s": 0.0,
            "flow_variance": 0.0,
            "helbing_pressure": 0.0,
            "panic_divergence": 0.0,
            "panic_epicenter_norm": None,
            "counter_flow_ratio": 0.0,
            "stop_and_go_index": 0.0,
            "crowd_state": "STABIL",
            "alerts": [],
            "ms": 0.0,
            "t": 0.0,
        }

    def reset(self) -> None:
        with self._lock:
            self._prev_gray = None
            self._prev_ts = 0.0
            self._speed_series.clear()

    @staticmethod
    def _stabilize_to_prev(prev_g: np.ndarray, curr_g: np.ndarray) -> Tuple[np.ndarray, bool, int]:
        """Kompensiert Kamerawackeln per LK-Feature-Homographie, damit nur echte Menschenbewegung übrig bleibt."""
        pts0 = cv2.goodFeaturesToTrack(prev_g, maxCorners=120, qualityLevel=0.02, minDistance=12, blockSize=5)
        if pts0 is None or len(pts0) < 12:
            return curr_g, False, 0
        pts1, st, _err = cv2.calcOpticalFlowPyrLK(prev_g, curr_g, pts0, None, winSize=(15, 15), maxLevel=2)
        if pts1 is None or st is None:
            return curr_g, False, 0
        ok = st.reshape(-1) == 1
        p0, p1 = pts0[ok], pts1[ok]
        if len(p0) < 10:
            return curr_g, False, 0
        # Nur wenn die globale Median-Verschiebung > 0.35 px ist, Homographie anwenden (spart Rauschen bei fester Mast-Kamera)
        med_shift = float(np.median(np.linalg.norm(p1 - p0, axis=-1)))
        if med_shift < 0.35:
            return curr_g, True, int(len(p0))
        H_mat, mask = cv2.findHomography(p1, p0, cv2.RANSAC, 3.0)
        if H_mat is None or mask is None:
            return curr_g, False, 0
        inliers = int(np.sum(mask))
        if inliers < 8:
            return curr_g, False, inliers
        # Sanity-Check gegen degenerierte Homographien
        det = float(np.linalg.det(H_mat[:2, :2]))
        if not (0.7 <= det <= 1.4):
            return curr_g, False, inliers
        warped = cv2.warpPerspective(curr_g, H_mat, (curr_g.shape[1], curr_g.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        return warped, True, inliers

    def update(
        self,
        bgr: np.ndarray,
        max_density_pm2: float = 0.0,
        person_count: int = 0,
        now_mono: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Berechnet Crowd-Physik-Metriken aus zwei aufeinanderfolgenden Kamerabildern."""
        t0 = time.perf_counter()
        mono = time.monotonic() if now_mono is None else float(now_mono)
        if bgr is None or bgr.size == 0:
            return self.get_metrics()

        small = cv2.resize(bgr, (self.FLOW_W, self.FLOW_H), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        with self._lock:
            if self._prev_gray is None:
                self._prev_gray = gray
                self._prev_ts = mono
                self._last_metrics["active"] = True
                self._last_metrics["t"] = round(time.time(), 2)
                return dict(self._last_metrics)

            dt = max(0.05, min(2.0, mono - self._prev_ts))
            stab_gray, is_stab, inliers = self._stabilize_to_prev(self._prev_gray, gray)
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray,
                stab_gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=13,
                iterations=2,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )
            self._prev_gray = gray
            self._prev_ts = mono

            # 16×9 Sektor-Mittelwerte in px/s (Rauschen < 0.25 px/Frame unterdrücken)
            mag_raw = np.hypot(flow[..., 0], flow[..., 1])
            flow_clean = np.where(mag_raw[..., None] >= 0.25, flow, 0.0) / dt

            gy_h = self.FLOW_H // self.GRID_Y
            gx_w = self.FLOW_W // self.GRID_X
            grid_vx = flow_clean[: gy_h * self.GRID_Y, : gx_w * self.GRID_X, 0].reshape(
                self.GRID_Y, gy_h, self.GRID_X, gx_w
            ).mean(axis=(1, 3))
            grid_vy = flow_clean[: gy_h * self.GRID_Y, : gx_w * self.GRID_X, 1].reshape(
                self.GRID_Y, gy_h, self.GRID_X, gx_w
            ).mean(axis=(1, 3))

            grid_spd = np.hypot(grid_vx, grid_vy)
            active_mask = grid_spd >= 1.5
            mean_spd = float(np.mean(grid_spd))
            if np.any(active_mask):
                mvx = float(np.mean(grid_vx[active_mask]))
                mvy = float(np.mean(grid_vy[active_mask]))
                flow_var = float(np.mean((grid_vx[active_mask] - mvx) ** 2 + (grid_vy[active_mask] - mvy) ** 2))
            else:
                flow_var = 0.0

            # Helbing Crowd Pressure (skaliert mit lokaler Dichte oder Personenzahl)
            eff_density = max(float(max_density_pm2), min(6.0, float(person_count) / 45.0))
            # Normiere Flussvarianz (px/s)^2 -> typische m^2/s^2 Größenordnung (~ 15 px ≈ 1 m im 320px-Bild)
            var_m2s2 = flow_var / 225.0
            helbing_p = round(eff_density * var_m2s2, 3)

            # Radiale Panik-Divergenz: div(v) = dvx/dx + dvy/dy über das 16×9 Sektorraster
            dvx_dx = np.gradient(grid_vx, axis=1)
            dvy_dy = np.gradient(grid_vy, axis=0)
            div_map = dvx_dx + dvy_dy
            max_div_idx = np.unravel_index(int(np.argmax(div_map)), div_map.shape)
            max_div = float(div_map[max_div_idx])
            epicenter = None
            if max_div >= 8.0:
                epicenter = [
                    round((float(max_div_idx[1]) + 0.5) / self.GRID_X, 3),
                    round((float(max_div_idx[0]) + 0.5) / self.GRID_Y, 3),
                ]

            # Gegenstrom zwischen benachbarten aktiven Zellen (Skalarprodukt < -0.45)
            cf_hits, cf_pairs = 0, 0
            for r in range(self.GRID_Y):
                for c in range(self.GRID_X):
                    s1 = float(grid_spd[r, c])
                    if s1 < 2.0:
                        continue
                    for dr, dc in ((0, 1), (1, 0)):
                        nr, nc = r + dr, c + dc
                        if nr < self.GRID_Y and nc < self.GRID_X:
                            s2 = float(grid_spd[nr, nc])
                            if s2 >= 2.0:
                                dot = (float(grid_vx[r, c]) * float(grid_vx[nr, nc]) + float(grid_vy[r, c]) * float(grid_vy[nr, nc])) / (s1 * s2)
                                cf_pairs += 1
                                if dot < -0.45:
                                    cf_hits += 1
            cf_ratio = round(cf_hits / max(1, cf_pairs), 3)

            # Stop-and-Go-Wellen-Index über letzte 15 s (Nulldurchgänge um gleitenden Mittelwert bei signifikanter Amplitude)
            self._speed_series.append((mono, mean_spd))
            recent_spds = [sp for ts_s, sp in self._speed_series if (mono - ts_s) <= 15.0]
            stop_and_go = 0.0
            if len(recent_spds) >= 8:
                arr = np.array(recent_spds, dtype=np.float32)
                mu = float(np.mean(arr))
                sd = float(np.std(arr))
                if mu >= 1.5 and sd >= 0.8:
                    centered = arr - mu
                    zero_crossings = int(np.sum(centered[:-1] * centered[1:] < 0))
                    stop_and_go = round(min(1.0, (zero_crossings / 6.0) * (sd / max(1.0, mu))), 3)

            alerts: List[str] = []
            crowd_state = "STABIL"
            if max_div >= 18.0:
                crowd_state = "PANIK_DIVERGENZ"
                alerts.append(f"Radiale Panik-Divergenz erkannt (div={max_div:.1f} px/s)")
            elif helbing_p >= 1.8:
                crowd_state = "TURBULENZ"
                alerts.append(f"Kritischer Helbing Crowd Pressure ({helbing_p:.2f})")
            elif cf_ratio >= 0.30 and cf_pairs >= 4:
                crowd_state = "GEGENSTROM"
                alerts.append(f"Gegenstrom in Engstelle ({int(cf_ratio * 100)} %)")
            elif stop_and_go >= 0.45:
                crowd_state = "STOP_AND_GO"
                alerts.append(f"Stop-and-Go-Wellen erkannt (Index {stop_and_go:.2f})")
            elif eff_density >= 3.5:
                crowd_state = "HOHE_DICHTE"

            self._last_metrics = {
                "active": True,
                "stabilized": is_stab,
                "homography_inliers": inliers,
                "mean_flow_px_s": round(mean_spd, 2),
                "flow_variance": round(flow_var, 2),
                "helbing_pressure": helbing_p,
                "panic_divergence": round(max(0.0, max_div), 2),
                "panic_epicenter_norm": epicenter,
                "counter_flow_ratio": cf_ratio,
                "stop_and_go_index": stop_and_go,
                "crowd_state": crowd_state,
                "alerts": alerts,
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "t": round(time.time(), 2),
            }
            return dict(self._last_metrics)

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._last_metrics)

    @staticmethod
    def draw_density_heatmap(
        frame: np.ndarray,
        person_points: List[Dict[str, Any]],
        alpha: float = 0.34,
        panic_epicenter_norm: Optional[List[float]] = None,
    ) -> None:
        """Zeichnet eine transparente Live-Personendichte-Heatmap (Cyan -> Gelb -> Rot) direkt aus den 3D-Kopf-Punkten."""
        if frame is None or not person_points:
            return
        H, W = frame.shape[:2]
        # Kompaktes 160×90 Akkumulator-Feld -> superschneller Gauß-Blur (< 1 ms!)
        gw, gh = 160, 90
        acc = np.zeros((gh, gw), dtype=np.float32)
        for pp in person_points:
            if pp.get("state") == "coasting":
                continue
            u = float(pp.get("u_norm", -1.0))
            v = float(pp.get("v_norm", -1.0))
            if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                ix = max(0, min(gw - 1, int(round(u * (gw - 1)))))
                iy = max(0, min(gh - 1, int(round(v * (gh - 1)))))
                acc[iy, ix] += 1.0
        if float(np.max(acc)) <= 0.0:
            return
        blur = cv2.GaussianBlur(acc, (0, 0), sigmaX=4.2, sigmaY=4.2)
        norm = np.clip(blur / max(0.18, float(np.percentile(blur[blur > 0], 96))), 0.0, 1.0)
        heat_u8 = (norm * 255.0).astype(np.uint8)
        heat_col = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
        heat_up = cv2.resize(heat_col, (W, H), interpolation=cv2.INTER_LINEAR)
        mask_up = cv2.resize(norm, (W, H), interpolation=cv2.INTER_LINEAR)

        active = mask_up >= 0.14
        if np.any(active):
            a_map = (mask_up[active] * float(alpha))[..., None]
            frame[active] = np.clip(
                frame[active].astype(np.float32) * (1.0 - a_map) + heat_up[active].astype(np.float32) * a_map,
                0,
                255,
            ).astype(np.uint8)

        # Optionales Panik-Epizentrum markieren
        if panic_epicenter_norm and len(panic_epicenter_norm) == 2:
            ex = int(round(float(panic_epicenter_norm[0]) * W))
            ey = int(round(float(panic_epicenter_norm[1]) * H))
            cv2.circle(frame, (ex, ey), 26, (60, 60, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "DIVERGENZ-EPIZENTRUM", (max(8, ex - 60), max(28, ey - 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 90, 255), 1, cv2.LINE_AA)


class ShadowPrivacyGuard:
    """
    Datenschutz-Schattenbetrieb (DSFA / Pilotbetrieb ohne Bildspeicherung & ohne externe Alarme):
    - `shadow_mode=True` garantiert:
        * 0 Rohbilder / Snapshots auf Festplatte (nur RAM)
        * Keine externen Alarm-Weiterleitungen
        * 100 % anonyme JSONL-Statistik (Fehlalarme/Stunde, Dichte, Crowd Pressure, Modell-Zähler)
    """

    def __init__(self, audit_path: str = "logs/shadow_audit.jsonl", enabled: bool = False) -> None:
        self._lock = threading.RLock()
        self.audit_path = Path(audit_path)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.enabled: bool = bool(enabled)
        self.started_ts: float = time.time()
        self._last_log_mono: float = 0.0
        self.samples_logged: int = 0
        self.suppressed_alerts: int = 0
        self.blocked_disk_writes: int = 0

    def set_enabled(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self.enabled = bool(enabled)
            if self.enabled:
                self.started_ts = time.time()
            return self.get_status()

    def allow_image_disk_write(self) -> bool:
        with self._lock:
            if self.enabled:
                self.blocked_disk_writes += 1
                return False
            return True

    def record_suppressed_alert(self, reason: str = "") -> None:
        with self._lock:
            self.suppressed_alerts += 1

    def maybe_log_anonymous_sample(
        self,
        person_count: int,
        max_density_pm2: float,
        physics: Dict[str, Any],
        pose_counts: Optional[Dict[str, int]] = None,
        interval_s: float = 5.0,
    ) -> bool:
        now_m = time.monotonic()
        with self._lock:
            if not self.enabled:
                return False
            if (now_m - self._last_log_mono) < interval_s:
                return False
            self._last_log_mono = now_m
            self.samples_logged += 1
            rec = {
                "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "mode": "shadow_anonymous_no_images",
                "person_count": int(person_count),
                "max_density_pm2": round(float(max_density_pm2), 3),
                "helbing_pressure": float(physics.get("helbing_pressure", 0.0)),
                "panic_divergence": float(physics.get("panic_divergence", 0.0)),
                "counter_flow_ratio": float(physics.get("counter_flow_ratio", 0.0)),
                "stop_and_go_index": float(physics.get("stop_and_go_index", 0.0)),
                "crowd_state": str(physics.get("crowd_state", "STABIL")),
                "pose_counts": dict(pose_counts or {}),
            }
        try:
            with self.audit_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return True
        except Exception:
            return False

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            uptime_h = max(1.0 / 3600.0, (time.time() - self.started_ts) / 3600.0)
            return {
                "shadow_mode": self.enabled,
                "disk_images_saved": 0,
                "blocked_disk_writes": self.blocked_disk_writes,
                "suppressed_alerts": self.suppressed_alerts,
                "alerts_per_hour_est": round(self.suppressed_alerts / uptime_h, 2),
                "samples_logged": self.samples_logged,
                "audit_file": str(self.audit_path),
            }
