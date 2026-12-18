#!/usr/bin/env python3
"""
Phase 6.5 – Boden-Rover-Brücke (`ugv_bridge.py`) nach dem einheitlichen `Vehicle`-Protokoll:
- Erster Prototyp: vorhandener Hiwonder MasterPi (`pi_server.py` HTTP-API mit eigenem Watchdog).
- Später nahtlos austauschbar gegen ArduRover via MAVLink (identische Schnittstelle!).
- Nutzt AprilTag-Bezugsrahmen aus der Overwatch-Kamera (ersetzt ungenaues Rover-GPS!) +
  Radodometrie dazwischen, und meldet blockierte Zellen mit hoher Konfidenz zurück an `WorldModel3D`.
"""

import json
import math
import threading
import time
import urllib.request
from typing import Any, Dict, List, Literal, Optional, Set, Tuple


class UGVBridge:
    """Bodenfahrzeug-Adapter (MasterPi HTTP / Sim-Rover) für FleetManager."""

    def __init__(
        self,
        vehicle_id: str = "ugv1_masterpi",
        pi_base_url: Optional[str] = None,
        world_model: Any = None,
        apriltag_id: int = 0,
    ) -> None:
        self.id: str = vehicle_id
        self.kind: Literal["ugv"] = "ugv"
        self.pi_base_url = pi_base_url.rstrip("/") if pi_base_url else None
        self.world_model = world_model
        self.apriltag_id = int(apriltag_id)
        self.lock = threading.Lock()
        self.enu_m: List[float] = [0.0, 0.0, 0.0]
        self.heading_deg: float = 0.0
        self.battery_pct: float = 100.0
        self.competence: float = 0.90
        self.active_task: Optional[Dict[str, Any]] = None
        self.last_tag_ts: float = 0.0
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def capabilities(self) -> Set[str]:
        return {"carry", "ground_truth_traversal", "verify_traversal", "deliver"}

    def update_visual_pose_from_apriltag(self, enu_m: Tuple[float, float, float], yaw_deg: Optional[float] = None) -> None:
        """Phase 6.4: Überschreibt ungenaues Rover-GPS durch exakte relative ENU-Pose aus dem Overwatch-Bild!"""
        with self.lock:
            self.enu_m = [round(float(enu_m[0]), 2), round(float(enu_m[1]), 2), 0.0]
            if yaw_deg is not None:
                self.heading_deg = round(float(yaw_deg) % 360.0, 1)
            self.last_tag_ts = time.monotonic()

    def report_blocked_cell(self, east_m: float, north_m: float) -> None:
        """Rückkopplung: Rover korrigiert fälschlich als befahrbar geschätzte Zelle in der Overwatch-Karte!"""
        if self.world_model is None:
            return
        res = self.world_model.GRID_RES_M
        ck = (int(math.floor(east_m / res)), int(math.floor(north_m / res)))
        with self.world_model.lock:
            self.world_model._grid[ck] = {
                "label": "ugv_blocked_verified",
                "cls_p": {"fence_wall": 0.98},
                "z_m": 0.0,
                "max_obs_z": 1.2,
                "ugv_cost": 999.0,
                "log_odds": 5.0,
                "views": 0xFF,
                "last_seen_ts": time.monotonic(),
                "pose_sigma_m": 0.2,
                "hits": 25,
            }

    def status(self) -> Dict[str, Any]:
        with self.lock:
            tag_age = round(time.monotonic() - self.last_tag_ts, 1) if self.last_tag_ts > 0 else None
            return {
                "id": self.id,
                "kind": self.kind,
                "enu_m": list(self.enu_m),
                "heading_deg": self.heading_deg,
                "battery_pct": round(self.battery_pct, 1),
                "competence": self.competence,
                "active_task": dict(self.active_task) if self.active_task else None,
                "busy": self.active_task is not None,
                "apriltag_id": self.apriltag_id,
                "apriltag_age_s": tag_age,
                "connected": True,
            }

    def _send_pi_cmd(self, endpoint: str, payload: Dict[str, Any]) -> bool:
        if not self.pi_base_url:
            return True  # Sim-/Dry-Run-Modus
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.pi_base_url}{endpoint}",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0):
                return True
        except Exception:
            return False

    def execute(self, task: Dict[str, Any]) -> None:
        """Fährt kurze Wegpunkt-Segmente (2–3 m) aus dem lokalen 2D-A*-Planer ab."""
        self.stop()
        self._stop_ev.clear()
        with self.lock:
            self.active_task = dict(task)

        def _worker() -> None:
            try:
                wps = list(task.get("waypoints_enu") or [])
                if not wps and task.get("target_enu"):
                    wps = [task["target_enu"][:2]]
                for wp in wps:
                    if self._stop_ev.is_set():
                        break
                    with self.lock:
                        cur_e, cur_n = self.enu_m[0], self.enu_m[1]
                    de, dn = float(wp[0]) - cur_e, float(wp[1]) - cur_n
                    dist = math.hypot(de, dn)
                    if dist < 0.3:
                        continue
                    hdg = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
                    self._send_pi_cmd("/api/move", {"vx": 0.4, "yaw_deg": hdg, "duration_s": min(2.0, dist / 0.4)})
                    # Sim-Fortschritt (oder bei echtem MasterPi über AprilTag/Radodometrie aktualisiert)
                    if not self.pi_base_url:
                        time.sleep(min(0.4, dist * 0.05))
                        with self.lock:
                            self.enu_m = [round(float(wp[0]), 2), round(float(wp[1]), 2), 0.0]
                            self.heading_deg = round(hdg, 1)
                            self.battery_pct = max(10.0, self.battery_pct - dist * 0.02)
            finally:
                self._send_pi_cmd("/api/stop", {})
                with self.lock:
                    self.active_task = None

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        self._send_pi_cmd("/api/stop", {})
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        with self.lock:
            self.active_task = None
