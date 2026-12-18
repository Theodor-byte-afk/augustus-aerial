#!/usr/bin/env python3
"""
Phase 6 – Multi-Vehicle FleetManager mit 1-Hz-Auktion & AprilTag-Bezugsrahmen (`fleet_manager.py`):
- Einheitliches `Vehicle`-Protokoll für `uav_overwatch`, `uav_scout` und `ugv`.
- Hartes `FleetSafetyGate`: >= 5 m 3D-Mindestabstand zwischen Drohnen + Höhenstaffelung
  (`uav_overwatch >= 20 m`, `uav_scout <= 14 m`, `ugv == 0 m`).
- Deterministische Aufgabenerzeugung direkt aus `WorldModel3D` (Unsicherheit, Engstellen, LZs).
- 1-Hz Greedy-Auktion (`bid = priority * gain / (cost_A* + k_batt*batt + k_busy*queue)`):
  Das LLM setzt nur einmal pro Mission die Prioritäten (`set_task_priorities`), niemals Einzelaufgaben!
- `AprilTagLocator`: erkennt `tag36h11` (30×30 cm auf Rover-/Scout-Dach) ohne teures RTK-GPS!
"""

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Protocol, Set, Tuple

import cv2
import numpy as np

try:
    from pupil_apriltags import Detector as _PupilDetector
except Exception:
    _PupilDetector = None  # type: ignore


class Vehicle(Protocol):
    id: str
    kind: Literal["uav_overwatch", "uav_scout", "ugv"]

    def status(self) -> Dict[str, Any]: ...
    def capabilities(self) -> Set[str]: ...
    def execute(self, task: Dict[str, Any]) -> None: ...
    def stop(self) -> None: ...


@dataclass
class FleetTask:
    task_id: str
    task_type: str  # map_area | inspect_low | verify_traversal | inspect_lz | deliver
    required_cap: str
    target_enu: List[float]
    gain: float
    assigned_to: Optional[str] = None
    status: str = "open"  # open | running | done
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "required_cap": self.required_cap,
            "target_enu": list(self.target_enu),
            "gain": round(self.gain, 2),
            "assigned_to": self.assigned_to,
            "status": self.status,
            **self.extra,
        }


class FleetSafetyGate:
    """Übergeordnetes Flotten-Sicherheitsnetz: >= 5 m 3D-Abstand + Höhenstaffelung."""

    MIN_UAV_SEPARATION_M = 5.0
    OVERWATCH_MIN_ALT_M = 20.0
    SCOUT_MAX_ALT_M = 14.0

    def check_assignment(
        self, vehicle: Vehicle, target_enu: List[float], all_vehicles: List[Vehicle]
    ) -> Tuple[bool, str]:
        tz = float(target_enu[2]) if len(target_enu) > 2 else 0.0
        if vehicle.kind == "uav_overwatch" and tz < self.OVERWATCH_MIN_ALT_M:
            return False, f"FleetGate: Overwatch muss >= {self.OVERWATCH_MIN_ALT_M} m bleiben (angefragt {tz} m)."
        if vehicle.kind == "uav_scout" and tz > self.SCOUT_MAX_ALT_M:
            return False, f"FleetGate: Scout muss <= {self.SCOUT_MAX_ALT_M} m bleiben (angefragt {tz} m)."
        if vehicle.kind == "ugv" and abs(tz) > 0.5:
            return False, "FleetGate: UGV darf nur auf Bodenhöhe (z=0) fahren."

        if vehicle.kind in ("uav_overwatch", "uav_scout"):
            for other in all_vehicles:
                if other.id == vehicle.id or other.kind == "ugv":
                    continue
                os_enu = (other.status().get("enu_m") or [0.0, 0.0, 0.0])
                d3 = math.sqrt(
                    (float(target_enu[0]) - float(os_enu[0])) ** 2
                    + (float(target_enu[1]) - float(os_enu[1])) ** 2
                    + (tz - float(os_enu[2])) ** 2
                )
                if d3 < self.MIN_UAV_SEPARATION_M:
                    return False, f"FleetGate: Mindestabstand zu {other.id} unterschritten ({d3:.1f} m < {self.MIN_UAV_SEPARATION_M} m)."
        return True, "OK"


class AprilTagLocator:
    """
    Phase 6.4 – Gemeinsamer Bezugsrahmen ohne RTK-GPS:
    Erkennt `tag36h11` (30×30 cm) auf dem Rover-/Scout-Dach im Overwatch-Bild und projiziert die
    exakte Position über `WorldModel3D.project_pixel_to_enu` direkt in den Overwatch-ENU-Rahmen!
    """

    def __init__(self, tag_size_m: float = 0.30) -> None:
        self.tag_size_m = float(tag_size_m)
        self._pupil = _PupilDetector(families="tag36h11") if _PupilDetector is not None else None
        self._aruco_det = None
        if self._pupil is None and hasattr(cv2, "aruco"):
            try:
                dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
                params = cv2.aruco.DetectorParameters()
                self._aruco_det = cv2.aruco.ArucoDetector(dic, params)
            except Exception:
                self._aruco_det = None

    def detect_in_frame(
        self,
        bgr_frame: np.ndarray,
        depth_map_m: Optional[np.ndarray],
        world_model: Any,
        telem: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        if bgr_frame is None or (self._pupil is None and self._aruco_det is None):
            return []
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        found: List[Tuple[int, float, float]] = []

        if self._pupil is not None:
            for d in self._pupil.detect(gray):
                found.append((int(d.tag_id), float(d.center[0]) / w, float(d.center[1]) / h))
        elif self._aruco_det is not None:
            corners, ids, _ = self._aruco_det.detectMarkers(gray)
            if ids is not None:
                for c, tid in zip(corners, ids.reshape(-1)):
                    pts = c.reshape(-1, 2)
                    found.append((int(tid), float(pts[:, 0].mean()) / w, float(pts[:, 1].mean()) / h))

        out: List[Dict[str, Any]] = []
        alt_m = float(telem.get("rel_alt_m") or 0.0)
        hdg = float(telem.get("heading_deg") or 0.0)
        gimbal = float(telem.get("gimbal_pitch_deg") or -45.0)
        drone_enu = world_model.drone_enu
        for tid, un, vn in found:
            d_m = max(2.0, alt_m / max(0.25, abs(math.sin(math.radians(min(-15.0, gimbal))))))
            if depth_map_m is not None and depth_map_m.size > 0:
                dy = min(depth_map_m.shape[0] - 1, max(0, int(vn * depth_map_m.shape[0])))
                dx = min(depth_map_m.shape[1] - 1, max(0, int(un * depth_map_m.shape[1])))
                d_val = float(depth_map_m[dy, dx])
                if 1.0 <= d_val <= 60.0:
                    d_m = d_val
            e, n, u, _ = world_model.project_pixel_to_enu(un, vn, d_m, w / float(h), drone_enu, hdg, gimbal)
            out.append({"tag_id": tid, "enu_m": [e, n, u], "dist_m": round(d_m, 1)})
        return out


class DroneVehicleAdapter:
    """Dünner Vehicle-Adapter für RosettaDroneBridge / AirSimBridge."""

    def __init__(
        self,
        vehicle_id: str,
        kind: Literal["uav_overwatch", "uav_scout"],
        drone_bridge: Any,
        world_model: Any,
        skill_runner: Any = None,
    ) -> None:
        self.id = vehicle_id
        self.kind = kind
        self.drone = drone_bridge
        self.world = world_model
        self.skill_runner = skill_runner
        self._active_task: Optional[Dict[str, Any]] = None

    def capabilities(self) -> Set[str]:
        if self.kind == "uav_overwatch":
            return {"map_aerial", "map_area"}
        return {"look_under_canopy", "inspect_low", "inspect_lz"}

    def status(self) -> Dict[str, Any]:
        st = self.drone.get_status()
        with self.world.lock:
            enu = list(self.world.drone_enu)
        busy = bool(self.skill_runner is not None and self.skill_runner.is_running())
        return {
            "id": self.id,
            "kind": self.kind,
            "enu_m": enu,
            "heading_deg": float(st.get("heading_deg") or 0.0),
            "battery_pct": float(st.get("battery_pct") if st.get("battery_pct") is not None else 100.0),
            "competence": 0.9,
            "active_task": self._active_task if busy else None,
            "busy": busy,
            "connected": bool(st.get("connected")),
        }

    def execute(self, task: Dict[str, Any]) -> None:
        self._active_task = dict(task)
        if self.skill_runner is not None and task.get("task_type") == "map_area":
            self.skill_runner.start_skill("explore_unknown", {"target_area_m2": 800.0, "alt_m": 22.0, "max_waypoints": 2})

    def stop(self) -> None:
        self._active_task = None
        if self.skill_runner is not None:
            self.skill_runner.stop()
        self.drone.hover(from_watchdog=False)


class FleetManager:
    """Verwaltet Overwatch + Scout + UGV, generiert Aufgaben aus WorldModel3D und verteilt sie per 1-Hz-Auktion."""

    def __init__(self, world_model: Any) -> None:
        self.world = world_model
        self.fleet_gate = FleetSafetyGate()
        self.apriltag = AprilTagLocator()
        self.lock = threading.RLock()
        self.vehicles: Dict[str, Vehicle] = {}
        self.tasks: List[FleetTask] = []
        self.priorities: Dict[str, float] = {
            "map_area": 1.0,
            "inspect_low": 1.2,
            "inspect_lz": 1.1,
            "verify_traversal": 0.9,
            "deliver": 1.5,
        }
        self._task_seq: int = 0

    def register_vehicle(self, v: Vehicle) -> None:
        with self.lock:
            self.vehicles[v.id] = v

    def set_task_priorities(self, priorities: Dict[str, float]) -> Dict[str, Any]:
        """Einziger Steuerhebel des LLMs auf die Flotten-Auktion!"""
        with self.lock:
            for k, val in priorities.items():
                if k in self.priorities:
                    self.priorities[k] = max(0.1, min(5.0, float(val)))
            return {"ok": True, "priorities": dict(self.priorities)}

    def add_user_task(
        self, task_type: str, target_enu: List[float], gain: float = 10.0, extra: Optional[Dict[str, Any]] = None
    ) -> FleetTask:
        cap_map = {
            "map_area": "map_aerial",
            "inspect_low": "look_under_canopy",
            "inspect_lz": "inspect_lz",
            "verify_traversal": "verify_traversal",
            "deliver": "deliver",
        }
        with self.lock:
            self._task_seq += 1
            t = FleetTask(
                task_id=f"T{self._task_seq}",
                task_type=task_type,
                required_cap=cap_map.get(task_type, "deliver"),
                target_enu=list(target_enu),
                gain=float(gain),
                extra=dict(extra or {}),
            )
            self.tasks.append(t)
            return t

    def generate_tasks(self) -> List[FleetTask]:
        """Phase 6.2: Leitet offene Aufgaben automatisch aus WorldModel3D ab (0 € LLM-Kosten!)."""
        intel = self.world.get_world_intelligence()
        new_tasks: List[FleetTask] = []
        with self.lock:
            existing_types = {(t.task_type, round(t.target_enu[0] / 4.0), round(t.target_enu[1] / 4.0)) for t in self.tasks if t.status != "done"}

            # 1) Unkartierte Frontiers -> Overwatch (`map_area`) oder Scout (`inspect_low` bei Verdeckung)
            for fr in (intel.get("exploration_frontiers") or [])[:3]:
                ttype = "inspect_low" if fr.get("occluded_area") else "map_area"
                alt = 10.0 if ttype == "inspect_low" else 24.0
                te = [float(fr["enu_m"][0]), float(fr["enu_m"][1]), alt]
                key = (ttype, round(te[0] / 4.0), round(te[1] / 4.0))
                if key not in existing_types:
                    existing_types.add(key)
                    new_tasks.append(self.add_user_task(ttype, te, gain=float(fr.get("unknown_score", 6))))

            # 2) Sichere Landeplätze -> Scout-Verifikation (`inspect_lz`) & Rover-Befahrbarkeit (`verify_traversal`)
            for lz in (intel.get("landing_zones") or [])[:2]:
                te_sc = [float(lz["enu_m"][0]), float(lz["enu_m"][1]), 8.0]
                k_sc = ("inspect_lz", round(te_sc[0] / 4.0), round(te_sc[1] / 4.0))
                if k_sc not in existing_types:
                    existing_types.add(k_sc)
                    new_tasks.append(self.add_user_task("inspect_lz", te_sc, gain=7.0))

                te_ugv = [float(lz["enu_m"][0]), float(lz["enu_m"][1]), 0.0]
                k_ugv = ("verify_traversal", round(te_ugv[0] / 4.0), round(te_ugv[1] / 4.0))
                if k_ugv not in existing_types:
                    existing_types.add(k_ugv)
                    new_tasks.append(self.add_user_task("verify_traversal", te_ugv, gain=6.5))

        return new_tasks

    def allocate(self, execute_live: bool = False) -> List[Dict[str, Any]]:
        """
        Phase 6.3 – 1-Hz Greedy-Auktion:
        bid = (priority * gain) / (cost_A* + k_batt * battery_needed + k_busy * queue)
        Sicherheits-Guard: `execute_live=True` wird auf echter Drohne (nicht AirSim) strikt abgelehnt!
        """
        k_batt = 1.5
        k_busy = 5.0
        assignments: List[Dict[str, Any]] = []

        if execute_live:
            with self.lock:
                for v in self.vehicles.values():
                    if v.kind in ("uav_overwatch", "uav_scout") and hasattr(v, "drone"):
                        if not v.drone.get_status().get("airsim_connected"):
                            return []  # Sicherheit: Fleet execute_live nur im Simulator!

        with self.lock:
            all_v = list(self.vehicles.values())
            open_tasks = [t for t in self.tasks if t.status == "open"]
            if not all_v or not open_tasks:
                return []

            bids: List[Tuple[float, Vehicle, FleetTask, Dict[str, Any]]] = []
            for v in all_v:
                vst = v.status()
                if not vst.get("connected", True) or float(vst.get("battery_pct", 100.0)) < 28.0:
                    continue
                v_caps = v.capabilities()
                v_enu = vst.get("enu_m") or [0.0, 0.0, 0.0]
                queue_len = 1.0 if vst.get("busy") else 0.0

                for t in open_tasks:
                    if t.required_cap not in v_caps and t.task_type not in v_caps:
                        continue
                    ok_fg, _ = self.fleet_gate.check_assignment(v, t.target_enu, all_v)
                    if not ok_fg:
                        continue
                    atype = "ugv" if v.kind == "ugv" else ("uav_scout" if v.kind == "uav_scout" else "uav_overwatch")
                    route = self.world.plan_route(
                        agent_type=atype,
                        target_enu=(t.target_enu[0], t.target_enu[1]),
                        cruise_alt_m=t.target_enu[2] if len(t.target_enu) > 2 else 0.0,
                        start_enu=(v_enu[0], v_enu[1]),
                    )
                    cost_a = max(1.0, float(route.get("distance_m", math.hypot(t.target_enu[0] - v_enu[0], t.target_enu[1] - v_enu[1]))))
                    batt_needed = cost_a * (0.04 if v.kind == "ugv" else 0.25)
                    prio = float(self.priorities.get(t.task_type, 1.0))
                    bid_val = (prio * max(0.5, t.gain)) / (cost_a + k_batt * batt_needed + k_busy * queue_len)
                    bids.append((bid_val, v, t, route))

            bids.sort(key=lambda x: -x[0])
            used_v = set()
            used_t = set()
            for bid_val, v, t, route in bids:
                if v.id in used_v or t.task_id in used_t:
                    continue
                if v.status().get("busy"):
                    continue
                used_v.add(v.id)
                used_t.add(t.task_id)
                t.assigned_to = v.id
                t.status = "running" if execute_live else "assigned"
                payload = t.to_dict()
                payload["waypoints_enu"] = route.get("waypoints_enu", [])
                payload["bid"] = round(bid_val, 4)
                if execute_live:
                    v.execute(payload)
                assignments.append({"vehicle_id": v.id, "kind": v.kind, "task_id": t.task_id, "task_type": t.task_type, "bid": round(bid_val, 4), "waypoints": len(payload["waypoints_enu"])})
        return assignments

    def get_status(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "vehicles": [v.status() for v in self.vehicles.values()],
                "priorities": dict(self.priorities),
                "open_tasks": [t.to_dict() for t in self.tasks if t.status != "done"][:12],
            }
