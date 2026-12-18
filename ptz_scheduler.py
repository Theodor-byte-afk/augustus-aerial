"""
Augustus Aerial — Prio 1: Aktiver Deterministischer PTZ-Kamera-Scheduler
========================================================================
Steuert 4K-PTZ-Kameras zweistufig ohne LLM-Latenz (Konzept 7.2):

  Prioritaet(Zelle) = Risiko(Dichte, Trend, Zone) * Unsicherheit(1 - Konfidenz) * Alterungsfaktor(age_s / max_revisit_s)

Features:
- Berechnet exakte Pan/Tilt/Zoom-Befehle aus 3D-Kamerapose & Ziel-Zelle (e, n, 1.5 m Kopfhoehe)
- Verweilzeit-Hysterese (dwell_s) verhindert hektisches Hin- und Herschwenken
- Manueller Leitstellen-Override (Klick auf Zelle in der 3D-Karte -> PTZ schwenkt sofort hin!)
- Sauberes Audit-Log aller PTZ-Schwenks + optionaler ONVIF-Hook
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from camera_hub import CameraConfig, MultiCameraHub
from situation_map import utc_iso


def compute_pan_tilt_zoom(
    cam: CameraConfig,
    target_e: float,
    target_n: float,
    target_z: float = 1.5,
    desired_ground_width_m: float = 14.0,
) -> Tuple[float, float, float]:
    """Berechnet exakte (yaw_deg, pitch_deg, zoom_x) von der 3D-Kamerapose zum Zielpunkt."""
    ce, cn, cz = cam.pose_enu_m
    de = float(target_e) - ce
    dn = float(target_n) - cn
    dz = float(target_z) - cz  # negativ bei Blick nach unten
    horiz = max(0.5, math.hypot(de, dn))
    slant = math.hypot(horiz, dz)

    yaw_deg = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
    pitch_deg = max(-85.0, min(-8.0, math.degrees(math.atan2(dz, horiz))))

    # Gewuenschter HFOV fuer desired_ground_width_m am Zielpunkt (z.B. 14 m fuer klare Pose/Koepfe)
    needed_hfov = math.degrees(2.0 * math.atan2(desired_ground_width_m / 2.0, max(3.0, slant)))
    base_hfov = float(cam.zoom_table.get("1.0", cam.fov_h_deg))
    zoom_x = max(cam.min_zoom_x, min(cam.max_zoom_x, base_hfov / max(4.0, needed_hfov)))
    return round(yaw_deg, 1), round(pitch_deg, 1), round(zoom_x, 2)


class ActivePTZScheduler:
    """Deterministischer System-1-Scheduler fuer aktive PTZ-Kameras auf der gemeinsamen 3D-Karte."""

    def __init__(
        self,
        camera_hub: MultiCameraHub,
        ptz_cam_id: str = "cam_ptz1",
        max_revisit_s: float = 15.0,
        dwell_s: float = 4.0,
        auto_enabled: bool = True,
    ) -> None:
        self.hub = camera_hub
        self.ptz_cam_id = ptz_cam_id
        self.max_revisit_s = max(3.0, float(max_revisit_s))
        self.dwell_s = max(1.0, float(dwell_s))
        self.auto_enabled = bool(auto_enabled)

        self._lock = threading.Lock()
        self._last_switch_ts: float = 0.0
        self._manual_hold_until: float = 0.0
        self._current_task: Optional[Dict[str, Any]] = None
        self._history: List[Dict[str, Any]] = []

    def manual_goto(
        self,
        target_e: float,
        target_n: float,
        zoom_x: Optional[float] = None,
        hold_s: float = 12.0,
        reason: str = "Leitstellen-Klick (3D-Karte)",
    ) -> Dict[str, Any]:
        """Schwenkt die PTZ-Kamera sofort manuell auf einen gewuenschten 3D-Punkt."""
        cam = self.hub.get_camera(self.ptz_cam_id)
        if cam is None:
            return {"ok": False, "error": f"PTZ-Kamera '{self.ptz_cam_id}' nicht gefunden"}

        yaw, pitch, auto_zoom = compute_pan_tilt_zoom(cam, target_e, target_n, desired_ground_width_m=12.0)
        use_zoom = float(zoom_x) if zoom_x is not None else auto_zoom
        updated = self.hub.set_ptz_pose(
            self.ptz_cam_id, yaw, pitch, use_zoom, target_enu=(float(target_e), float(target_n))
        )
        now = time.time()
        task = {
            "t": utc_iso(now),
            "mode": "manual",
            "cam_id": self.ptz_cam_id,
            "target_enu": [round(float(target_e), 2), round(float(target_n), 2)],
            "yaw_deg": yaw,
            "pitch_deg": pitch,
            "zoom_x": use_zoom,
            "priority": 10.0,
            "reason": reason,
        }
        with self._lock:
            self._current_task = task
            self._last_switch_ts = now
            self._manual_hold_until = now + max(2.0, float(hold_s))
            self._history.append(task)
            self._history = self._history[-30:]
        return {"ok": True, "task": task, "camera": updated}

    def score_candidates(self, cells: List[Dict[str, Any]], now: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Bewertet alle Zellen deterministisch:
          priority = risk * uncertainty * age_factor
        """
        cam = self.hub.get_camera(self.ptz_cam_id)
        if cam is None:
            return []
        ce, cn, _ = cam.pose_enu_m
        scored: List[Dict[str, Any]] = []
        for c in cells:
            e_m = float(c.get("e_m", 0.0))
            n_m = float(c.get("n_m", 0.0))
            if math.hypot(e_m - ce, n_m - cn) > cam.max_range_m:
                continue

            dens = float(c.get("density_pm2", 0.0))
            trend = max(0.0, float(c.get("trend", 0.0)))
            zone_w = float(c.get("zone_weight", 1.0))
            conf = max(0.05, min(1.0, float(c.get("confidence", 0.5))))
            age_s = max(0.0, float(c.get("age_s", 0.0)))

            # Risiko aus Dichte + Trend + Zonen-Kritikalitaet (Notausgang / Engstelle)
            risk = (0.35 + dens * 0.45 + trend * 0.8) * zone_w
            # Unsicherheit: 1 - Konfidenz (Mindestboden 0.2 damit hohe Risiken immer geprueft werden)
            uncertainty = max(0.20, 1.1 - conf)
            # Alterungsfaktor: waechst mit Alter relativ zu max_revisit_s
            age_factor = 0.6 + min(3.5, age_s / self.max_revisit_s)
            priority = round(risk * uncertainty * age_factor, 3)

            reason = (
                f"Dichte {dens:.1f}/m²"
                + (f", Trend +{trend:.1f}" if trend > 0.1 else "")
                + f", Alter {age_s:.0f}s, Konf {conf:.2f}"
            )
            scored.append(
                {
                    "cell_id": c.get("id", ""),
                    "e_m": round(e_m, 2),
                    "n_m": round(n_m, 2),
                    "priority": priority,
                    "risk": round(risk, 2),
                    "uncertainty": round(uncertainty, 2),
                    "age_factor": round(age_factor, 2),
                    "density_pm2": round(dens, 2),
                    "age_s": round(age_s, 1),
                    "reason": reason,
                }
            )
        scored.sort(key=lambda x: x["priority"], reverse=True)
        return scored

    def step(self, cells: List[Dict[str, Any]], now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Waehlt zyklisch die hoechstpriorisierte Zelle und steuert die PTZ-Kamera (mit Dwell-Hysterese)."""
        t = now if now is not None else time.time()
        with self._lock:
            if not self.auto_enabled or t < self._manual_hold_until:
                return self._current_task
            if (t - self._last_switch_ts) < self.dwell_s:
                return self._current_task

        ranked = self.score_candidates(cells, now=t)
        if not ranked:
            return self._current_task

        best = ranked[0]
        cam = self.hub.get_camera(self.ptz_cam_id)
        if cam is None:
            return None

        # Bei hoher Dichte staerker reinzoomen (10 m Breite fuer Pose/Kopf-Detail), sonst 16 m Ueberblick
        ground_w = 10.0 if best["density_pm2"] >= 3.0 else 16.0
        yaw, pitch, zoom_x = compute_pan_tilt_zoom(
            cam, best["e_m"], best["n_m"], desired_ground_width_m=ground_w
        )
        self.hub.set_ptz_pose(
            self.ptz_cam_id, yaw, pitch, zoom_x, target_enu=(best["e_m"], best["n_m"])
        )
        task = {
            "t": utc_iso(t),
            "mode": "auto",
            "cam_id": self.ptz_cam_id,
            "cell_id": best["cell_id"],
            "target_enu": [best["e_m"], best["n_m"]],
            "yaw_deg": yaw,
            "pitch_deg": pitch,
            "zoom_x": zoom_x,
            "priority": best["priority"],
            "reason": best["reason"],
            "top_candidates": ranked[:4],
        }
        with self._lock:
            self._current_task = task
            self._last_switch_ts = t
            self._history.append(
                {k: v for k, v in task.items() if k != "top_candidates"}
            )
            self._history = self._history[-30:]
        return task

    def set_auto(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self.auto_enabled = bool(enabled)
            if self.auto_enabled:
                self._manual_hold_until = 0.0
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ptz_cam_id": self.ptz_cam_id,
                "auto_enabled": self.auto_enabled,
                "max_revisit_s": self.max_revisit_s,
                "dwell_s": self.dwell_s,
                "manual_hold_remaining_s": round(max(0.0, self._manual_hold_until - time.time()), 1),
                "current_task": self._current_task,
                "recent_history": list(self._history[-8:]),
            }
