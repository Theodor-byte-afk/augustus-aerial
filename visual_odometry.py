#!/usr/bin/env python3
"""
Leichtgewichtige CPU Visual Odometry & Drift-Erkennung (`visual_odometry.py`).

100 % Sim-to-Real-Parität & optimiert für günstige Hardware (4–6 ms auf CPU):
- Trackt 70 Shi-Tomasi-Features per Lucas-Kanade Optical Flow (`320×180` Graustufen).
- Kompensiert bekannte Kompass-Yaw-Drehungen (damit reines Drehen nicht als Seitwärts-Drift zählt!).
- Skaliert den verbleibenden Translations-Fluss mit echter Höhe (`downward_ultrasonic_m` / `rel_alt_m` /
  `front_dist_m`) und Mavic-FOV (`78.8°`) in metrische Körper- & ENU-Geschwindigkeit (`m/s`).
- Erkennt:
  1. Echte Eigenbewegung vs. Stillstand (`vo_moving`, `vo_speed_mps`).
  2. Wind-/ATTI-Drift ohne GPS (`drift_alert`).
  3. Liefert ENU-Deltas (`de_m`, `dn_m`) für GPS-freie Sub-Drohnen & Häuserschluchten in `WorldModel3D`!
"""

import math
import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np


class VisualOdometry:
    """Ultra-schnelle monokulare Optical-Flow Visual Odometry (~5 ms CPU) mit Yaw-Kompensation."""

    PROC_W = 320
    PROC_H = 180
    FOV_H_DEG = 78.8

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._prev_ts: float = 0.0
        self._prev_hdg: Optional[float] = None
        self._prev_gimbal: Optional[float] = None

        self._vo_e: float = 0.0
        self._vo_n: float = 0.0
        self._ema_vx: float = 0.0
        self._ema_vy: float = 0.0
        # FIX-7: geglättete Gierrate, um echte Drehungen von Kompass-Rauschen zu trennen
        self._yaw_rate_f: float = 0.0
        self._rotating: bool = False

        self._last_state: Dict[str, Any] = {
            "ready": False,
            "vo_speed_mps": 0.0,
            "vo_vx_mps": 0.0,
            "vo_vy_mps": 0.0,
            "vo_moving": False,
            "drift_alert": False,
            "vo_tracks": 0,
            "vo_confidence": 0.0,
            "vo_enu_m": [0.0, 0.0],
            "vo_latency_ms": 0.0,
        }

    def reset(self) -> None:
        with self.lock:
            self._prev_gray = None
            self._prev_pts = None
            self._prev_ts = 0.0
            self._prev_hdg = None
            self._prev_gimbal = None
            self._vo_e = 0.0
            self._vo_n = 0.0
            self._ema_vx = 0.0
            self._ema_vy = 0.0
            self._yaw_rate_f = 0.0
            self._rotating = False

    def update(self, bgr_frame: np.ndarray, telemetry: Dict[str, Any]) -> Dict[str, Any]:
        """Berechnet optischen Fluss, kompensiert Yaw/Gimbal und liefert metrische VO-Telemetrie + ENU-Delta."""
        t0 = time.monotonic()
        if bgr_frame is None or bgr_frame.size == 0:
            return self.get_status()

        small = cv2.resize(bgr_frame, (self.PROC_W, self.PROC_H), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        now = time.monotonic()

        hdg_deg = float(telemetry.get("heading_deg") or 0.0)
        gimbal_deg = float(telemetry.get("gimbal_pitch_deg") or -10.0)
        alt_m = float(telemetry.get("rel_alt_m") or 0.0)
        ultra_m = telemetry.get("downward_ultrasonic_m")
        front_m = telemetry.get("front_dist_m")
        armed = bool(telemetry.get("armed", False))
        is_moving_cmd = bool(telemetry.get("is_moving", False))

        # Effektive Szenen-Skala (Meter bis zur beobachteten Fläche)
        if gimbal_deg <= -45.0:
            scene_scale_m = float(ultra_m) if (ultra_m is not None and float(ultra_m) > 0.3) else max(1.5, alt_m)
        else:
            scene_scale_m = float(front_m) if (front_m is not None and 1.2 <= float(front_m) <= 40.0) else max(2.5, alt_m * 1.4)
        scene_scale_m = max(1.2, min(45.0, scene_scale_m))

        fx_px = (self.PROC_W * 0.5) / math.tan(math.radians(self.FOV_H_DEG * 0.5))
        fy_px = fx_px

        de_m, dn_m = 0.0, 0.0
        n_tracks = 0
        conf = 0.0
        vx_fwd = 0.0
        vy_right = 0.0

        with self.lock:
            dt = now - self._prev_ts if self._prev_ts > 0 else 0.0
            if self._prev_gray is not None and 0.02 <= dt <= 0.6:
                if self._prev_pts is None or len(self._prev_pts) < 25:
                    self._prev_pts = cv2.goodFeaturesToTrack(
                        self._prev_gray,
                        maxCorners=70,
                        qualityLevel=0.02,
                        minDistance=12,
                        blockSize=5,
                    )

                if self._prev_pts is not None and len(self._prev_pts) >= 8:
                    nxt_pts, st, _ = cv2.calcOpticalFlowPyrLK(
                        self._prev_gray,
                        gray,
                        self._prev_pts,
                        None,
                        winSize=(15, 15),
                        maxLevel=2,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03),
                    )
                    if nxt_pts is not None and st is not None:
                        good_mask = st.reshape(-1) == 1
                        p0 = self._prev_pts.reshape(-1, 2)[good_mask]
                        p1 = nxt_pts.reshape(-1, 2)[good_mask]
                        n_tracks = len(p1)
                        if n_tracks >= 8:
                            flow = p1 - p0  # Pixel-Verschiebung der Szene im Bild
                            dx_med = float(np.median(flow[:, 0]))
                            dy_med = float(np.median(flow[:, 1]))

                            # Kompensiere bekannte Yaw- & Gimbal-Drehung der Drohne!
                            d_yaw_deg = 0.0
                            if self._prev_hdg is not None:
                                d_yaw_deg = ((hdg_deg - self._prev_hdg + 540.0) % 360.0) - 180.0
                            d_pitch_deg = 0.0
                            if self._prev_gimbal is not None:
                                d_pitch_deg = gimbal_deg - self._prev_gimbal

                            # FIX-7: Kompass-Rauschen (Sim ±1°/Messung, echt ähnlich) erzeugte bei 320 px Breite
                            # ~3.4 px Scheinfluss = ~2 m/s Phantomgeschwindigkeit im Schwebeflug.
                            # -> Gierrate glätten; ohne echte Drehung kleine Heading-Sprünge als Rauschen verwerfen,
                            #    bei echter Drehung keine Translation integrieren (Rotation dominiert den Fluss).
                            rate_raw = d_yaw_deg / max(dt, 1e-3)
                            self._yaw_rate_f = 0.6 * self._yaw_rate_f + 0.4 * rate_raw
                            self._rotating = abs(self._yaw_rate_f) > 6.0
                            if not self._rotating and abs(d_yaw_deg) < 3.0:
                                d_yaw_deg = 0.0

                            # Rechtsdrehung (+Yaw) lässt Szene nach LINKS (-dx) wandern
                            rot_dx_px = -math.radians(d_yaw_deg) * fx_px
                            rot_dy_px = math.radians(d_pitch_deg) * fy_px
                            tx_px = dx_med - rot_dx_px
                            ty_px = dy_med - rot_dy_px

                            # Pixel-Jitter-Deadband (< 0.45 px -> Stillstand)
                            if abs(tx_px) < 0.45:
                                tx_px = 0.0
                            if abs(ty_px) < 0.45:
                                ty_px = 0.0

                            # Bildfluss -> metrische Körperbewegung (Szene wandert links => Drohne bewegt sich rechts!)
                            vy_raw = -(tx_px / fx_px) * scene_scale_m / dt
                            # Bei geneigtem Gimbal bewegt Vorwärtsflug den Boden nach UNTEN (+ty)
                            sin_g = max(0.25, abs(math.sin(math.radians(min(-15.0, gimbal_deg)))))
                            vx_raw = (ty_px / fy_px) * (scene_scale_m / sin_g) / dt

                            # Ausreißer klemmen (realistische Drohnengeschwindigkeit <= 12 m/s)
                            vx_raw = max(-12.0, min(12.0, vx_raw))
                            vy_raw = max(-12.0, min(12.0, vy_raw))

                            # Konsistenz-Konfidenz aus Inlier-Streuung
                            mad = float(np.median(np.hypot(flow[:, 0] - dx_med, flow[:, 1] - dy_med)))
                            conf = round(max(0.0, min(1.0, (n_tracks / 35.0) * max(0.1, 1.0 - mad / 8.0))), 2)
                            if self._rotating:
                                # FIX-7: Während Drehungen ist die Seitwärts-Schätzung unzuverlässig -> nicht integrieren
                                vy_raw = 0.0
                                vx_raw = vx_raw * 0.5
                                conf = round(conf * 0.3, 2)

                            # Sanfte EMA-Glättung
                            self._ema_vx = 0.65 * self._ema_vx + 0.35 * vx_raw
                            self._ema_vy = 0.65 * self._ema_vy + 0.35 * vy_raw
                            vx_fwd = round(self._ema_vx, 2)
                            vy_right = round(self._ema_vy, 2)

                            # Welt-ENU-Delta für GPS-loses Dead-Reckoning
                            psi = math.radians(hdg_deg)
                            sin_p, cos_p = math.sin(psi), math.cos(psi)
                            de_m = (vx_fwd * sin_p + vy_right * cos_p) * dt
                            dn_m = (vx_fwd * cos_p - vy_right * sin_p) * dt
                            self._vo_e += de_m
                            self._vo_n += dn_m

                            # Features weiterverfolgen (bei zu wenigen beim nächsten Frame neu detektieren)
                            self._prev_pts = p1.reshape(-1, 1, 2) if n_tracks >= 28 else None
                        else:
                            self._prev_pts = None
                    else:
                        self._prev_pts = None

            self._prev_gray = gray
            self._prev_ts = now
            self._prev_hdg = hdg_deg
            self._prev_gimbal = gimbal_deg

            speed = round(math.hypot(vx_fwd, vy_right), 2)
            if speed < 0.18:
                speed = 0.0
                vx_fwd = 0.0
                vy_right = 0.0
            vo_moving = speed >= 0.28 and conf >= 0.35
            drift_alert = armed and (not is_moving_cmd) and speed >= 0.75 and conf >= 0.50

            self._last_state = {
                "ready": True,
                "vo_speed_mps": speed,
                "vo_vx_mps": vx_fwd,
                "vo_vy_mps": vy_right,
                "vo_moving": vo_moving,
                "drift_alert": drift_alert,
                "vo_tracks": n_tracks,
                "vo_confidence": conf,
                "vo_rotating": self._rotating,
                "vo_enu_m": [round(self._vo_e, 2), round(self._vo_n, 2)],
                "de_m": round(de_m, 3),
                "dn_m": round(dn_m, 3),
                "updated_mono": now,
                "vo_latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
            return dict(self._last_state)

    def get_status(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self._last_state)
