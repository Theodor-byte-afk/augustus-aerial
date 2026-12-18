#!/usr/bin/env python3
"""
Phase 2.4 – Kompetenz-Monitor (`competence_monitor.py`):
Läuft mit 2 Hz, bewertet GPS-Qualität, VO-Tracking, Tiefenkalibrierung, Wind/Drift und Akku-Trend
zu einem Gesamtwert `0..1` und verschärft bei Bedarf automatisch die Grenzen im SafetyGate (niemals lockern!).
"""

import threading
import time
from typing import Any, Dict, List, Optional


class CompetenceMonitor:
    """2-Hz-Selbstbewertung der Sensor- & Flugkompetenz (darf SafetyGate nur verschärfen!)."""

    def __init__(
        self,
        state: Any,
        drone: Any,
        depth_estimator: Any = None,
        interval_s: float = 0.5,
    ) -> None:
        self.state = state
        self.drone = drone
        self.depth_estimator = depth_estimator
        self.interval_s = max(0.2, float(interval_s))
        self._thread: Optional[threading.Thread] = None
        self._depth_stale_streak: int = 0  # WN4-Hysterese gegen 2-Hz-Flattern von brake_scale!
        self._last_report: Dict[str, Any] = {
            "overall": 1.0,
            "gps": 1.0,
            "vo": 1.0,
            "depth": 1.0,
            "wind": 0.0,
            "battery": 1.0,
            "speed_scale": 1.0,
            "brake_scale": 1.0,
            "reasons": [],
            "summary_line": "Kompetenz 1.00 (alle Sensoren optimal)",
        }

    def evaluate_once(self) -> Dict[str, Any]:
        t = self.drone.get_status()
        vo = self.state.vo.get_status() if hasattr(self.state, "vo") and self.state.vo is not None else {}
        reasons: List[str] = []

        # 1) GPS-Qualität (Satelliten & HDOP aus GPS_RAW_INT)
        sats = int(t.get("gps_satellites") or 0)
        hdop = float(t.get("gps_hdop") or 99.9)
        if t.get("airsim_connected"):
            gps_score = 0.78 if t.get("sim_realism") else 0.98
        elif sats >= 9 and hdop <= 1.8:
            gps_score = 1.0
        elif sats >= 6 and hdop <= 3.0:
            gps_score = 0.65
            reasons.append(f"GPS mäßig ({sats} Sats, HDOP {hdop})")
        else:
            gps_score = 0.35
            reasons.append(f"GPS schwach ({sats} Sats, HDOP {hdop})")

        # 2) VO-Tracking (Feature-Anzahl, Konfidenz & Aktualität -> erkennt hängenden Vision-Thread, WN4!)
        vo_tracks = int(vo.get("vo_tracks") or 0)
        vo_conf = float(vo.get("vo_confidence") or 0.0)
        vo_age_s = (time.monotonic() - float(vo.get("updated_mono", time.monotonic()))) if vo.get("updated_mono") else 0.0
        if not vo.get("ready"):
            vo_score = 0.85
        elif vo_age_s > 2.5:
            vo_score = 0.20
            reasons.append(f"VO veraltet ({vo_age_s:.1f}s)")
        elif vo_tracks >= 25 and vo_conf >= 0.55:
            vo_score = 1.0
        elif vo_tracks >= 12:
            vo_score = 0.60
            reasons.append(f"VO schwach ({vo_tracks} Features)")
        else:
            vo_score = 0.25
            reasons.append(f"VO verloren ({vo_tracks} Features)")

        # 3) Tiefenkalibrierung mit Hysterese (WN4: erst nach 3× veraltet in Folge -> kein 2-Hz-Flattern!)
        front_fresh = t.get("front_dist_m") is not None
        if front_fresh:
            self._depth_stale_streak = 0
            depth_score = 1.0
        else:
            self._depth_stale_streak += 1
            if self._depth_stale_streak >= 3:
                depth_score = 0.45
                reasons.append("Tiefe veraltet/fehlt")
            else:
                depth_score = 0.85

        # 4) Wind & Drift (0 = ruhig, 1 = starker Wind/Drift)
        wind_mps = float(t.get("wind_mps") or 0.0)
        drift = bool(vo.get("drift_alert", False))
        wind_severity = min(1.0, (wind_mps / 10.0) + (0.45 if drift else 0.0))
        if wind_severity > 0.55:
            reasons.append(f"Wind/Drift hoch ({wind_mps:.1f} m/s)")

        # 5) Akku-Bewertung
        bat = float(t.get("battery_pct") if t.get("battery_pct") is not None else 100.0)
        if bat >= 45.0:
            bat_score = 1.0
        elif bat >= 30.0:
            bat_score = 0.60
            reasons.append(f"Akku niedrig ({bat:.0f}%)")
        else:
            bat_score = 0.25
            reasons.append(f"Akku kritisch ({bat:.0f}%)")

        overall = round(
            max(0.15, min(1.0, 0.28 * gps_score + 0.22 * vo_score + 0.20 * depth_score + 0.15 * (1.0 - wind_severity) + 0.15 * bat_score)),
            2,
        )

        # SafetyGate NUR verschärfen, niemals lockern!
        speed_scale = 1.0
        brake_scale = 1.0
        if gps_score < 0.5:
            speed_scale = min(speed_scale, 0.5)
        if vo_score < 0.4:
            speed_scale = min(speed_scale, 0.6)
        if depth_score < 0.6:
            brake_scale = max(brake_scale, 1.5)
        if wind_severity > 0.7:
            speed_scale = min(speed_scale, 0.5)
            brake_scale = max(brake_scale, 1.35)

        if hasattr(self.drone, "safety") and hasattr(self.drone.safety, "apply_competence"):
            self.drone.safety.apply_competence(speed_scale=speed_scale, brake_scale=brake_scale)

        summary = (
            f"Kompetenz {overall:.2f} ({', '.join(reasons[:2])})"
            if reasons
            else f"Kompetenz {overall:.2f} (alle Sensoren optimal)"
        )
        rep = {
            "overall": overall,
            "gps": round(gps_score, 2),
            "vo": round(vo_score, 2),
            "depth": round(depth_score, 2),
            "wind": round(wind_severity, 2),
            "battery": round(bat_score, 2),
            "speed_scale": round(speed_scale, 2),
            "brake_scale": round(brake_scale, 2),
            "reasons": reasons,
            "summary_line": summary,
        }
        self._last_report = rep
        with self.state.lock:
            self.state.competence = dict(rep)
        return rep

    def get_status(self) -> Dict[str, Any]:
        return dict(self._last_report)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self.state.running:
            try:
                self.evaluate_once()
            except Exception:
                pass
            time.sleep(self.interval_s)
