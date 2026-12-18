"""
Dynamic Moving-Objects Simulation für Microsoft AirSim (AirSimNH)
=================================================================
Spawnt echte, bewegliche 3D-Verkehrsteilnehmer (SUV, Hatchback, Limousine,
LKW/Transporter und Radfahrer) über `simSpawnObject` und bewegt sie mit 20 Hz
entlang realistischer Straßenrouten und Kreuzungs-Abbiegekurven per `simSetObjectPose`.

100 % Sim-to-Real-Parität:
- Dieses Modul bewegt ausschließlich die 3D-Szene im Simulator.
- Die Drohnen-KI (VisionTracker, DepthEstimator, WorldModel3D) erhält KEINERLEI
  interne Positionen aus diesem Modul — alle bewegten Objekte werden rein visuell
  über den RGB-Videostream getrackt und als Live-JSON protokolliert.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("sim_dynamic_traffic")

try:
    import airsim
    HAS_AIRSIM = True
except Exception:
    airsim = None
    HAS_AIRSIM = False


@dataclass
class MovingActorSpec:
    name: str
    asset: str
    kind: str  # "car" | "truck" | "cyclist"
    waypoints: List[Tuple[float, float]]  # AirSim NED (x=North, y=East)
    speed_mps: float = 3.8
    z_ned: float = 0.20
    yaw_offset_deg: float = 0.0
    start_phase: float = 0.0  # 0.0..1.0 entlang des Rundkurses
    closed_loop: bool = True
    # Runtime-Zustand (nur für Simulator-Interna / GT-Eval)
    spawned_name: Optional[str] = None
    cur_x: float = 0.0
    cur_y: float = 0.0
    cur_yaw_deg: float = 0.0
    cur_speed_mps: float = 0.0
    _seg_lengths: List[float] = field(default_factory=list)
    _total_len: float = 0.0
    _dist: float = 0.0

    def init_route(self) -> None:
        pts = self.waypoints
        n = len(pts)
        self._seg_lengths = []
        total = 0.0
        count = n if self.closed_loop else max(0, n - 1)
        for i in range(count):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            d = math.hypot(x1 - x0, y1 - y0)
            self._seg_lengths.append(d)
            total += d
        self._total_len = max(0.1, total)
        self._dist = (self.start_phase % 1.0) * self._total_len
        self._sample_at_dist(self._dist, init=True)

    def _sample_at_dist(self, dist: float, init: bool = False) -> Tuple[float, float, float]:
        pts = self.waypoints
        n = len(pts)
        d = dist % self._total_len
        acc = 0.0
        for i, seg_len in enumerate(self._seg_lengths):
            if seg_len <= 1e-4:
                continue
            if acc + seg_len >= d or i == len(self._seg_lengths) - 1:
                t = max(0.0, min(1.0, (d - acc) / seg_len))
                x0, y0 = pts[i]
                x1, y1 = pts[(i + 1) % n]
                x = x0 + (x1 - x0) * t
                y = y0 + (y1 - y0) * t
                target_yaw = math.degrees(math.atan2(y1 - y0, x1 - x0))
                if init:
                    self.cur_yaw_deg = target_yaw
                else:
                    # Weiches Kurven-Einlenken (kürzester Winkel)
                    diff = ((target_yaw - self.cur_yaw_deg + 180.0) % 360.0) - 180.0
                    self.cur_yaw_deg = (self.cur_yaw_deg + diff * 0.22 + 180.0) % 360.0 - 180.0
                self.cur_x = x
                self.cur_y = y
                return x, y, self.cur_yaw_deg
            acc += seg_len
        return pts[0][0], pts[0][1], self.cur_yaw_deg

    def step(self, dt: float) -> Tuple[float, float, float]:
        self._dist = (self._dist + self.speed_mps * dt) % self._total_len
        self.cur_speed_mps = self.speed_mps
        return self._sample_at_dist(self._dist, init=False)


def build_airsimnh_intersection_scenario() -> List[MovingActorSpec]:
    """
    Exakte Straßen-Mittellinien von AirSimNH rund um die zentrale 4-Wege-Kreuzung (x=+0.5, y=-1.15):
    - Nord-Süd-Achse: Ostspur (Nord) y=+0.5, Westspur (Süd) y=-2.6
    - Ost-West-Achse: Südspur (Ost) x=-1.2, Nordspur (West) x=+2.2
    Alle Routen bleiben im 45m-Aktionsradius um die zentrale Kreuzung -> perfekt für Live-Tracking!
    """
    return [
        # 1) Schwarzer SUV: Nord-Süd-Pendelrunde direkt über die Hauptstraße
        MovingActorSpec(
            name="DynSUV_North",
            asset="009_SUV_ISM_NewMat",
            kind="car",
            waypoints=[
                (-18.0, 0.5),
                (38.0, 0.5),
                (42.0, -0.9),
                (38.0, -2.5),
                (-18.0, -2.5),
                (-22.0, -0.9),
            ],
            speed_mps=4.2,
            z_ned=0.20,
            yaw_offset_deg=0.0,
            start_phase=0.08,
        ),
        # 2) Dunkelgrüner Hatchback: Ost-West-Querstraße über die zentrale Kreuzung
        MovingActorSpec(
            name="DynHatch_Cross",
            asset="006_Hatchback_ISM_NewMat",
            kind="car",
            waypoints=[
                (-1.2, -32.0),
                (-1.2, 32.0),
                (0.5, 36.0),
                (2.2, 32.0),
                (2.2, -32.0),
                (0.5, -36.0),
            ],
            speed_mps=3.9,
            z_ned=0.20,
            yaw_offset_deg=0.0,
            start_phase=0.18,
        ),
        # 3) Silberblaue Limousine (Car_01, -90° Mesh-Offset): Biegt an der Kreuzung ab!
        MovingActorSpec(
            name="DynCar_Turn",
            asset="Car_01",
            kind="car",
            waypoints=[
                (32.0, -2.5),
                (4.0, -2.5),
                (2.2, -5.5),
                (2.2, -28.0),
                (0.5, -31.0),
                (-1.2, -28.0),
                (-1.2, -3.5),
                (1.5, 0.5),
                (32.0, 0.5),
                (35.0, -1.0),
            ],
            speed_mps=3.5,
            z_ned=0.20,
            yaw_offset_deg=-90.0,
            start_phase=0.42,
        ),
        # 4) Radfahrer am Straßenrand (YOLO trackt live person + bicycle_motorcycle!)
        MovingActorSpec(
            name="DynCyclist_1",
            asset="BicycleMan",
            kind="cyclist",
            waypoints=[
                (-10.0, -3.8),
                (34.0, -3.8),
                (36.0, -1.0),
                (34.0, 1.8),
                (-10.0, 1.8),
                (-12.0, -1.0),
            ],
            speed_mps=2.4,
            z_ned=0.20,
            yaw_offset_deg=0.0,
            start_phase=0.05,
        ),
        # 5) Transporter/LKW: Gegenläufer auf der Ost-West-Achse
        MovingActorSpec(
            name="DynTruck_Cross",
            asset="Ambulance_Truck_FixedTransforms",
            kind="truck",
            waypoints=[
                (2.2, 36.0),
                (2.2, -34.0),
                (0.5, -38.0),
                (-1.2, -34.0),
                (-1.2, 36.0),
                (0.5, 40.0),
            ],
            speed_mps=3.2,
            z_ned=0.20,
            yaw_offset_deg=0.0,
            start_phase=0.05,
        ),
    ]


class DynamicTrafficManager:
    """
    Steuert eine Live-Bewegungs-Simulation mit echten 3D-Fahrzeugen & Radfahrer in AirSimNH.
    Thread-sicher, eigener AirSim-Client, 20-Hz-Update-Schleife, sauberes Cleanup bei Stop.
    """

    def __init__(self, tick_hz: float = 20.0) -> None:
        self.tick_hz = max(5.0, min(30.0, float(tick_hz)))
        self._lock = threading.Lock()
        self._running = False
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._actors: List[MovingActorSpec] = []
        self._scenario_name: str = "intersection_live"
        self._started_ts: float = 0.0
        self._tick_count: int = 0
        self._last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def start(
        self,
        scenario: str = "intersection_live",
        position_overwatch: bool = False,
        airsim_bridge: Any = None,
    ) -> Dict[str, Any]:
        if not HAS_AIRSIM:
            return {"ok": False, "error": "AirSim-Paket nicht installiert."}

        with self._lock:
            if self._running:
                return {
                    "ok": True,
                    "already_running": True,
                    "scenario": self._scenario_name,
                    "actors": len(self._actors),
                    "message": f"Live-Verkehr '{self._scenario_name}' läuft bereits ({len(self._actors)} Objekte).",
                }
            self._scenario_name = str(scenario or "intersection_live")
            self._actors = build_airsimnh_intersection_scenario()
            for a in self._actors:
                a.init_route()
            self._stop_ev.clear()
            self._last_error = None
            self._tick_count = 0

        # Synchrones Initial-Spawnen auf eigenem Client, damit der Aufrufer sofort Rückmeldung bekommt
        try:
            init_client = airsim.MultirotorClient()
            init_client.confirmConnection()
            scale = airsim.Vector3r(1.0, 1.0, 1.0)
            spawned_cnt = 0
            for a in self._actors:
                try:
                    init_client.simDestroyObject(a.name)
                except Exception:
                    pass
                yaw_rad = math.radians(a.cur_yaw_deg + a.yaw_offset_deg)
                pose = airsim.Pose(
                    airsim.Vector3r(a.cur_x, a.cur_y, a.z_ned),
                    airsim.to_quaternion(0.0, 0.0, yaw_rad),
                )
                res_name = init_client.simSpawnObject(a.name, a.asset, pose, scale, physics_enabled=False)
                if res_name:
                    a.spawned_name = str(res_name)
                    spawned_cnt += 1
                else:
                    logger.warning("DynamicTraffic: Konnte Asset '%s' (%s) nicht spawnen.", a.asset, a.name)

            if spawned_cnt == 0:
                return {"ok": False, "error": "Keine dynamischen Objekte konnten in AirSim gespawnt werden."}

            # Optional: Drohne direkt auf die perfekte Overwatch-Position über der Kreuzung setzen
            if position_overwatch:
                try:
                    init_client.enableApiControl(True)
                    init_client.armDisarm(True)
                    st_now = init_client.getMultirotorState()
                    if -st_now.kinematics_estimated.position.z_val < 1.2:
                        init_client.takeoffAsync(timeout_sec=3.0).join()
                    ow_pose = airsim.Pose(
                        airsim.Vector3r(-16.0, -1.0, -13.5),
                        airsim.to_quaternion(0.0, 0.0, 0.0),
                    )
                    init_client.simSetVehiclePose(ow_pose, True)
                    init_client.moveByVelocityZAsync(0.0, 0.0, -13.5, 0.8).join()
                    init_client.hoverAsync().join()
                    if airsim_bridge is not None:
                        with airsim_bridge.lock:
                            airsim_bridge.target_alt_m = 13.5
                        if hasattr(airsim_bridge, "sync_target_alt_to_current"):
                            airsim_bridge.sync_target_alt_to_current()
                        if hasattr(airsim_bridge, "set_gimbal"):
                            airsim_bridge.set_gimbal(-34.0, smooth=False)
                except Exception as e_ow:
                    logger.warning("DynamicTraffic Overwatch-Positionierung fehlgeschlagen: %s", e_ow)

        except Exception as e:
            self._last_error = str(e)
            return {"ok": False, "error": f"AirSim-Verbindung für Live-Verkehr fehlgeschlagen: {e}"}

        with self._lock:
            self._running = True
            self._started_ts = time.time()
            self._thread = threading.Thread(target=self._run_loop, name="DynamicTrafficLoop", daemon=True)
            self._thread.start()

        logger.info(
            "DynamicTraffic '%s' gestartet (%d bewegte 3D-Objekte @ %.0f Hz).",
            self._scenario_name,
            spawned_cnt,
            self.tick_hz,
        )
        return {
            "ok": True,
            "scenario": self._scenario_name,
            "actors": spawned_cnt,
            "message": f"Live-Verkehr gestartet ({spawned_cnt} bewegte 3D-Objekte: Autos, LKW & Radfahrer).",
        }

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            was_running = self._running
            self._running = False
            self._stop_ev.set()
            th = self._thread
            self._thread = None

        if th is not None and th.is_alive():
            th.join(timeout=2.5)

        removed = self._destroy_all_actors()
        return {
            "ok": True,
            "was_running": was_running,
            "removed": removed,
            "message": f"Live-Verkehr gestoppt ({removed} dynamische Objekte entfernt).",
        }

    def _destroy_all_actors(self) -> int:
        if not HAS_AIRSIM:
            return 0
        removed = 0
        with self._lock:
            names = [a.spawned_name or a.name for a in self._actors]
        if not names:
            return 0
        try:
            c = airsim.MultirotorClient()
            c.confirmConnection()
            for n in names:
                try:
                    if c.simDestroyObject(n):
                        removed += 1
                except Exception:
                    pass
        except Exception:
            pass
        with self._lock:
            for a in self._actors:
                a.spawned_name = None
        return removed

    def _run_loop(self) -> None:
        dt_target = 1.0 / self.tick_hz
        client = None
        last_t = time.monotonic()
        try:
            client = airsim.MultirotorClient()
            client.confirmConnection()
            while not self._stop_ev.is_set():
                now = time.monotonic()
                dt = max(0.01, min(0.20, now - last_t))
                last_t = now

                with self._lock:
                    if not self._running:
                        break
                    actors_snap = list(self._actors)

                for a in actors_snap:
                    if not a.spawned_name:
                        continue
                    x, y, yaw_deg = a.step(dt)
                    yaw_rad = math.radians(yaw_deg + a.yaw_offset_deg)
                    pose = airsim.Pose(
                        airsim.Vector3r(x, y, a.z_ned),
                        airsim.to_quaternion(0.0, 0.0, yaw_rad),
                    )
                    try:
                        client.simSetObjectPose(a.spawned_name, pose, True)
                    except Exception as e:
                        self._last_error = str(e)

                with self._lock:
                    self._tick_count += 1

                elapsed = time.monotonic() - now
                sleep_s = max(0.005, dt_target - elapsed)
                self._stop_ev.wait(timeout=sleep_s)
        except Exception as e:
            logger.error("DynamicTrafficLoop Fehler: %s", e)
            with self._lock:
                self._last_error = str(e)
                self._running = False

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            actors_info = [
                {
                    "name": a.name,
                    "asset": a.asset,
                    "kind": a.kind,
                    "active": bool(a.spawned_name),
                    "speed_mps": round(a.cur_speed_mps, 2),
                    # Hinweis: NUR zu Simulations-Status-/Evaluationszwecken (wird NICHT an die KI übergeben!)
                    "sim_enu_m": [round(a.cur_y, 2), round(a.cur_x, 2), round(-a.z_ned, 2)],
                    "heading_deg": round((a.cur_yaw_deg + 360.0) % 360.0, 1),
                }
                for a in self._actors
            ]
            return {
                "running": self._running,
                "scenario": self._scenario_name,
                "actor_count": sum(1 for a in self._actors if a.spawned_name),
                "tick_count": self._tick_count,
                "uptime_s": round(max(0.0, time.time() - self._started_ts), 1) if self._running else 0.0,
                "error": self._last_error,
                "actors": actors_info,
            }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    mgr = DynamicTrafficManager(tick_hz=20.0)
    res = mgr.start(position_overwatch=True)
    print(res)
    try:
        while mgr.is_running:
            time.sleep(2.0)
            st = mgr.get_status()
            print(f"Live-Verkehr aktiv ({st['uptime_s']}s, {st['actor_count']} Objekte, Ticks={st['tick_count']})")
    except KeyboardInterrupt:
        print(mgr.stop())
