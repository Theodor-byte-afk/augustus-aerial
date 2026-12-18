"""
AirSimNH Multi-Scenario Crowd Safety, Rescue-Lane & Vehicle-Intrusion Simulator
===============================================================================
Unterstützt zwei eigenständige, umschaltbare 3D-Forschungs-Szenarien in AirSimNH:

1) `festival_engstelle` (Festival- & Demo-Engstelle):
   - 28 bewegte Personen-Agenten + Absperrgitter-Engstelle (`Fence_01`) + Polizei/RTW.
   - Phasen: `normal_flow`, `bottleneck_surge`, `outside_group`, `scatter_panic`.
   - Overwatch: `(x=0.0, y=-1.0, z=-13.0, yaw=0°, gimbal=-38°)`.

2) `weihnachtsmarkt_zufahrt` (Weihnachtsmarkt-Zufahrt, Rettungsgasse & Fahrzeug-Frühwarnung):
   - Marktplatz-Kulisse aus Marktbuden/Tischen (`table_01`, `Bench_01`), 6 Verkehrskegeln/Pollern
     (`Cone`), seitlichen Absperrgittern (`Fence_01`), Polizeiwagen & Rettungswagen.
   - 24 bewegte Marktbesucher + 3 dynamisch fahrende 3D-Fahrzeuge:
       * `MarketTruck_Intruder` (`boxtruck_WithHeadlights_boxtruck_fixedtransforms_LOD0`)
       * `MarketSUV_Approach` (`009_SUV_ISM_NewMat`)
       * `MarketBus_Cross` (`Schoolbus_Small_FixedTransforms`)
   - 4 realistische Testphasen:
       1. `market_normal`              : Lockerer Marktbetrieb, 3.5-m-Rettungsgasse frei, Bus quert außen.
       2. `rescue_lane_choke`          : Verdichtung vor den Ständen -> Rettungsgasse < 3.5 m blockiert!
       3. `vehicle_approach_intrusion` : LKW + SUV beschleunigen mit ~28 km/h auf Zufahrt & Sperrzone ->
                                         löst harte Sicherheitsregel `VEHICLE_FAST_IN_RESTRICTED_ZONE` aus!
       4. `evacuation_east`            : Geordnete Räumung über OSM-Ausweichkorridor Ost (`ausgang_ost`),
                                         Rettungsgasse öffnet sich wieder & RTW rückt nach.
   - Neuer schräger Seiten-Overwatch: `(x=-5.5, y=-6.5, z=-19.0, yaw=+18°, gimbal=-42°)`.

Stabilitätsgarantie:
- Kein `simDestroyObject` + Respawn (vermeidet UE4-Crash in AirSimNH): bestehende Actors werden
  wiederverwendet, ungenutzte sauber unterirdisch geparkt (`z=+45.0`).
- 100 % Sim-to-Real-Parität: Ground Truth fließt NIEMALS in Tracking, Pointcloud oder Flugsteuerung!
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("sim_crowd_scenario")

try:
    import airsim
    HAS_AIRSIM = True
except Exception:
    airsim = None
    HAS_AIRSIM = False

SCENARIO_PHASES: Dict[str, Tuple[str, ...]] = {
    "festival_engstelle": ("normal_flow", "bottleneck_surge", "outside_group", "scatter_panic"),
    "weihnachtsmarkt_zufahrt": (
        "market_normal",
        "rescue_lane_choke",
        "vehicle_approach_intrusion",
        "evacuation_east",
    ),
}

PHASES = SCENARIO_PHASES["festival_engstelle"] + SCENARIO_PHASES["weihnachtsmarkt_zufahrt"]

PHASE_DURATIONS_S: Dict[str, float] = {
    "normal_flow": 16.0,
    "bottleneck_surge": 22.0,
    "outside_group": 16.0,
    "scatter_panic": 14.0,
    "market_normal": 14.0,
    "rescue_lane_choke": 16.0,
    "vehicle_approach_intrusion": 16.0,
    "evacuation_east": 14.0,
}

PARK_Z_UNDERGROUND = 45.0


@dataclass
class CrowdAgent:
    name: str
    role: str  # "main_north" | "counter_south" | "outside_group" | "market_west" | "market_east" | "market_center"
    x: float   # AirSim NED x (North)
    y: float   # AirSim NED y (East)
    vx: float = 0.0
    vy: float = 0.0
    yaw_deg: float = 0.0
    spawned_name: Optional[str] = None


@dataclass
class DynamicVehicle:
    name: str
    asset: str
    role: str  # "intruder_truck" | "approach_suv" | "cross_bus"
    x: float
    y: float
    z: float = 0.20
    vx: float = 0.0
    vy: float = 0.0
    yaw_deg: float = 0.0
    spawned_name: Optional[str] = None


class CrowdScenarioManager:
    """
    Steuert wahlweise `festival_engstelle` oder `weihnachtsmarkt_zufahrt` in AirSimNH (10–15 Hz Loop).
    """

    def __init__(self, n_agents: int = 28, tick_hz: float = 12.0) -> None:
        self.n_agents = max(12, min(48, int(n_agents)))
        self.tick_hz = max(5.0, min(20.0, float(tick_hz)))
        self._lock = threading.RLock()
        self._running = False
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._scenario: str = "festival_engstelle"
        self._agents: List[CrowdAgent] = []
        self._vehicles: List[DynamicVehicle] = []
        self._props: List[str] = []
        self._all_spawned_names: set[str] = set()
        self._phase: str = "normal_flow"
        self._auto_cycle: bool = True
        self._phase_started_ts: float = 0.0
        self._started_ts: float = 0.0
        self._tick_count: int = 0
        self._last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def _build_initial_agents(self, scenario: str) -> List[CrowdAgent]:
        rng = random.Random(2026 if scenario == "festival_engstelle" else 2027)
        agents: List[CrowdAgent] = []
        if scenario == "weihnachtsmarkt_zufahrt":
            count = min(self.n_agents, 24)
            for i in range(count):
                if i < 10:
                    role = "market_west"
                    x = rng.uniform(15.0, 29.0)
                    y = rng.uniform(-4.4, -1.6)
                    yaw = rng.uniform(-35.0, 35.0)
                elif i < 18:
                    role = "market_east"
                    x = rng.uniform(15.0, 29.0)
                    y = rng.uniform(0.2, 2.5)
                    yaw = rng.uniform(140.0, 220.0)
                else:
                    role = "market_center"
                    x = rng.uniform(17.5, 25.5)
                    y = rng.uniform(-2.8, 1.4)
                    yaw = rng.uniform(-180.0, 180.0)
                agents.append(CrowdAgent(name=f"CrowdAgent_{i:02d}", role=role, x=x, y=y, yaw_deg=yaw))
            return agents

        for i in range(self.n_agents):
            if i < int(self.n_agents * 0.55):
                role = "main_north"
                x = rng.uniform(8.0, 22.0)
                y = rng.uniform(-3.8, 1.6)
                yaw = 0.0
            elif i < int(self.n_agents * 0.80):
                role = "counter_south"
                x = rng.uniform(24.0, 36.0)
                y = rng.uniform(-3.6, 1.5)
                yaw = 180.0
            else:
                role = "outside_group"
                x = rng.uniform(11.0, 17.0)
                y = rng.uniform(1.0, 2.6)
                yaw = 15.0
            agents.append(CrowdAgent(name=f"CrowdAgent_{i:02d}", role=role, x=x, y=y, yaw_deg=yaw))
        return agents

    @staticmethod
    def _build_initial_vehicles(scenario: str) -> List[DynamicVehicle]:
        if scenario != "weihnachtsmarkt_zufahrt":
            return []
        return [
            DynamicVehicle(
                name="MarketTruck_Intruder",
                asset="boxtruck_WithHeadlights_boxtruck_fixedtransforms_LOD0",
                role="intruder_truck",
                x=-14.0,
                y=-1.2,
                z=0.20,
                yaw_deg=0.0,
            ),
            DynamicVehicle(
                name="MarketSUV_Approach",
                asset="009_SUV_ISM_NewMat",
                role="approach_suv",
                x=-22.5,
                y=0.6,
                z=0.20,
                yaw_deg=0.0,
            ),
            DynamicVehicle(
                name="MarketBus_Cross",
                asset="Schoolbus_Small_FixedTransforms",
                role="cross_bus",
                x=1.2,
                y=-22.0,
                z=0.20,
                yaw_deg=90.0,
            ),
        ]

    @staticmethod
    def _prop_specs_for(scenario: str) -> List[Tuple[str, str, float, float, float, float]]:
        if scenario == "weihnachtsmarkt_zufahrt":
            return [
                # Marktbuden-Tische & Bänke entlang West- und Ostseite
                ("MarketTable_W1", "table_01", 19.0, -4.3, 0.20, 90.0),
                ("MarketTable_W2", "table_01", 25.0, -4.3, 0.20, 90.0),
                ("MarketTable_E1", "table_01", 19.5, 2.7, 0.20, 90.0),
                ("MarketTable_E2", "table_01", 25.5, 2.7, 0.20, 90.0),
                ("MarketBench_W1", "Bench_01", 22.0, -4.2, 0.20, 90.0),
                ("MarketBench_E1", "Bench_01", 22.5, 2.6, 0.20, -90.0),
                # Zufahrts-Poller / Verkehrskegel-Linie bei x = 14.0 m
                ("MarketCone_1", "Cone", 14.0, -4.2, 0.20, 0.0),
                ("MarketCone_2", "Cone", 14.0, -2.7, 0.20, 0.0),
                ("MarketCone_3", "Cone", 14.0, -1.2, 0.20, 0.0),
                ("MarketCone_4", "Cone", 14.0, 0.3, 0.20, 0.0),
                ("MarketCone_5", "Cone", 14.0, 1.8, 0.20, 0.0),
                ("MarketCone_6", "Cone", 14.0, 3.0, 0.20, 0.0),
                # Seitliche Absperrung + Einsatzkräfte am Rand
                ("MarketFence_W1", "Fence_01", 15.0, -4.7, 0.20, 90.0),
                ("MarketFence_E1", "Fence_01", 15.0, 3.1, 0.20, 90.0),
                ("MarketPolice_N", "Vehicle_Police_ISM", 34.0, -2.6, 0.20, 180.0),
                ("MarketAmb_S", "Ambulance_Truck_FixedTransforms", 8.5, 2.8, 0.20, 0.0),
            ]
        return [
            ("CrowdFence_W1", "Fence_01", 22.0, -4.4, 0.20, 90.0),
            ("CrowdFence_E1", "Fence_01", 22.0, 2.2, 0.20, 90.0),
            ("CrowdFence_W2", "Fence_01", 25.0, -4.4, 0.20, 90.0),
            ("CrowdFence_E2", "Fence_01", 25.0, 2.2, 0.20, 90.0),
            ("CrowdPolice_N", "Vehicle_Police_ISM", 39.5, -2.8, 0.20, 180.0),
            ("CrowdAmb_S", "Ambulance_Truck_FixedTransforms", 4.5, 2.6, 0.20, 0.0),
        ]

    @staticmethod
    def _overwatch_for(scenario: str) -> Tuple[float, float, float, float, float]:
        """(ned_x, ned_y, alt_m, yaw_deg, gimbal_pitch_deg)"""
        if scenario == "weihnachtsmarkt_zufahrt":
            # Schräger Seiten-Overwatch: Zufahrtsstraße + Poller + Marktplatz + Ost-Fluchtweg im Bild!
            return (-4.5, -6.2, 18.5, 16.0, -42.0)
        return (0.0, -1.0, 13.0, 0.0, -38.0)

    def start(
        self,
        phase: Optional[str] = None,
        auto_cycle: bool = True,
        position_overwatch: bool = True,
        airsim_bridge: Any = None,
        scenario: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not HAS_AIRSIM:
            return {"ok": False, "error": "AirSim-Paket nicht installiert."}

        # Szenario aus Parameter oder Phase ableiten
        req_scenario = scenario
        if req_scenario not in SCENARIO_PHASES:
            if phase in SCENARIO_PHASES["weihnachtsmarkt_zufahrt"]:
                req_scenario = "weihnachtsmarkt_zufahrt"
            else:
                req_scenario = "festival_engstelle"

        valid_phases = SCENARIO_PHASES[req_scenario]
        req_phase = phase if phase in valid_phases else (
            "rescue_lane_choke" if req_scenario == "weihnachtsmarkt_zufahrt" else "bottleneck_surge"
        )

        # Falls Szenario wechselt während Loop läuft: sauber stoppen (parken statt UE4-Destroy!)
        need_switch = False
        with self._lock:
            if self._running and self._scenario == req_scenario:
                self._phase = req_phase
                self._auto_cycle = bool(auto_cycle)
                self._phase_started_ts = time.monotonic()
                return {
                    "ok": True,
                    "already_running": True,
                    "scenario": self._scenario,
                    "phase": self._phase,
                    "available_phases": list(valid_phases),
                    "agents": len(self._agents),
                    "vehicles": len(self._vehicles),
                    "message": f"Szenario '{self._scenario}' läuft bereits — Phase gewechselt auf '{self._phase}'.",
                }
            if self._running:
                need_switch = True

        if need_switch:
            self.stop()

        with self._lock:
            self._scenario = req_scenario
            self._agents = self._build_initial_agents(req_scenario)
            self._vehicles = self._build_initial_vehicles(req_scenario)
            self._props = []
            self._phase = req_phase
            self._auto_cycle = bool(auto_cycle)
            self._phase_started_ts = time.monotonic()
            self._stop_ev.clear()
            self._last_error = None
            self._tick_count = 0

        try:
            c = airsim.MultirotorClient()
            c.confirmConnection()
            scale_1 = airsim.Vector3r(1.0, 1.0, 1.0)

            existing_crowd = set(c.simListSceneObjects("Crowd.*"))
            existing_market = set(c.simListSceneObjects("Market.*"))
            existing_all = existing_crowd | existing_market

            # Nicht benötigte Props/Fahrzeuge des jeweils anderen Szenarios sauber unterirdisch parken
            active_prop_specs = self._prop_specs_for(req_scenario)
            active_names = (
                {spec[0] for spec in active_prop_specs}
                | {a.name for a in self._agents}
                | {v.name for v in self._vehicles}
            )
            park_pose = airsim.Pose(airsim.Vector3r(0.0, 0.0, PARK_Z_UNDERGROUND), airsim.to_quaternion(0.0, 0.0, 0.0))
            for stale_name in existing_all:
                if stale_name not in active_names:
                    try:
                        c.simSetObjectPose(stale_name, park_pose, True)
                    except Exception:
                        pass

            # 1) Kulisse spawnen oder wiederverwenden
            for pname, asset, px, py, pz, pyaw in active_prop_specs:
                pose_p = airsim.Pose(airsim.Vector3r(px, py, pz), airsim.to_quaternion(0.0, 0.0, math.radians(pyaw)))
                if pname in existing_all:
                    c.simSetObjectPose(pname, pose_p, True)
                    self._props.append(pname)
                    self._all_spawned_names.add(pname)
                else:
                    r = c.simSpawnObject(pname, asset, pose_p, scale_1, physics_enabled=False)
                    if r:
                        self._props.append(str(r))
                        self._all_spawned_names.add(str(r))

            # 2) Dynamische Fahrzeuge (nur in weihnachtsmarkt_zufahrt)
            spawned_veh = 0
            for v in self._vehicles:
                pose_v = airsim.Pose(airsim.Vector3r(v.x, v.y, v.z), airsim.to_quaternion(0.0, 0.0, math.radians(v.yaw_deg)))
                if v.name in existing_all:
                    c.simSetObjectPose(v.name, pose_v, True)
                    v.spawned_name = v.name
                    self._all_spawned_names.add(v.name)
                    spawned_veh += 1
                else:
                    r = c.simSpawnObject(v.name, v.asset, pose_v, scale_1, physics_enabled=False)
                    if r:
                        v.spawned_name = str(r)
                        self._all_spawned_names.add(str(r))
                        spawned_veh += 1

            # 3) Dynamische Personen-Agenten spawnen oder direkt repositionieren
            spawned = 0
            for ag in self._agents:
                pose_a = airsim.Pose(airsim.Vector3r(ag.x, ag.y, 0.20), airsim.to_quaternion(0.0, 0.0, math.radians(ag.yaw_deg)))
                if ag.name in existing_all:
                    c.simSetObjectPose(ag.name, pose_a, True)
                    ag.spawned_name = ag.name
                    self._all_spawned_names.add(ag.name)
                    spawned += 1
                else:
                    r = c.simSpawnObject(ag.name, "BicycleMan", pose_a, scale_1, physics_enabled=False)
                    if r:
                        ag.spawned_name = str(r)
                        self._all_spawned_names.add(str(r))
                        spawned += 1

            if spawned == 0:
                return {"ok": False, "error": "Konnte keine Crowd-Agenten in AirSimNH spawnen."}

            # 4) Gesetzeskonforme Overwatch-Position über den EINEN airsim_bridge Control-Client
            if position_overwatch:
                ow_x, ow_y, ow_alt, ow_yaw, ow_gimbal = self._overwatch_for(req_scenario)
                try:
                    def _set_ow(ctrl_c: Any) -> Dict[str, Any]:
                        ctrl_c.enableApiControl(True)
                        ctrl_c.armDisarm(True)
                        st_now = ctrl_c.getMultirotorState()
                        if -st_now.kinematics_estimated.position.z_val < 1.2:
                            ctrl_c.takeoffAsync(timeout_sec=3.0).join()
                        ow_pose = airsim.Pose(
                            airsim.Vector3r(ow_x, ow_y, -ow_alt),
                            airsim.to_quaternion(0.0, 0.0, math.radians(ow_yaw)),
                        )
                        ctrl_c.simSetVehiclePose(ow_pose, True)
                        ctrl_c.moveByVelocityZAsync(0.0, 0.0, -ow_alt, 0.6).join()
                        return {"ok": True}

                    if airsim_bridge is not None and hasattr(airsim_bridge, "_run_ctrl"):
                        airsim_bridge._run_ctrl(_set_ow, timeout=8.0)
                        with airsim_bridge.lock:
                            airsim_bridge.target_alt_m = ow_alt
                        if hasattr(airsim_bridge, "set_gimbal"):
                            airsim_bridge.set_gimbal(ow_gimbal, smooth=False)
                    else:
                        _set_ow(c)
                except Exception as e_ow:
                    logger.warning("Overwatch-Positionierung fehlgeschlagen: %s", e_ow)

        except Exception as e:
            self._last_error = str(e)
            return {"ok": False, "error": f"AirSim-Verbindung für Testszenario fehlgeschlagen: {e}"}

        with self._lock:
            self._running = True
            self._started_ts = time.time()
            self._phase_started_ts = time.monotonic()
            self._thread = threading.Thread(target=self._run_loop, name="CrowdScenarioLoop", daemon=True)
            self._thread.start()

        label = (
            "Weihnachtsmarkt-Zufahrt & Fahrzeug-Frühwarnung"
            if req_scenario == "weihnachtsmarkt_zufahrt"
            else "Festival-Engstelle"
        )
        logger.info("Szenario '%s' gestartet (%d Personen, %d Fahrzeuge, Phase '%s').", req_scenario, spawned, spawned_veh, self._phase)
        return {
            "ok": True,
            "scenario": self._scenario,
            "phase": self._phase,
            "available_phases": list(valid_phases),
            "auto_cycle": self._auto_cycle,
            "agents": spawned,
            "vehicles": spawned_veh,
            "props": len(self._props),
            "message": f"{label} gestartet ({spawned} Personen, {spawned_veh} Fahrzeuge, Phase: {self._phase}).",
        }

    def set_phase(self, phase: str, auto_cycle: Optional[bool] = None) -> Dict[str, Any]:
        with self._lock:
            valid = SCENARIO_PHASES.get(self._scenario, PHASES)
            if phase not in valid:
                return {"ok": False, "error": f"Phase '{phase}' passt nicht zu Szenario '{self._scenario}'. Erlaubt: {list(valid)}"}
            self._phase = phase
            self._phase_started_ts = time.monotonic()
            if auto_cycle is not None:
                self._auto_cycle = bool(auto_cycle)
        return {"ok": True, "scenario": self._scenario, "phase": phase, "auto_cycle": self._auto_cycle}

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            was_running = self._running
            self._running = False
            self._stop_ev.set()
            th = self._thread
            self._thread = None

        if th is not None and th.is_alive():
            th.join(timeout=2.5)

        parked = self._park_all_underground()
        return {
            "ok": True,
            "was_running": was_running,
            "removed": parked,
            "message": f"Testszenario gestoppt ({parked} Objekte sauber geparkt).",
        }

    def _park_all_underground(self) -> int:
        """Parkt Actors unterirdisch statt `simDestroyObject` (verhindert UE4-Respawn-Crash!)."""
        if not HAS_AIRSIM:
            return 0
        with self._lock:
            names = list(
                {a.spawned_name or a.name for a in self._agents}
                | {v.spawned_name or v.name for v in self._vehicles}
                | set(self._props)
            )
        if not names:
            return 0
        parked = 0
        try:
            c = airsim.MultirotorClient()
            c.confirmConnection()
            park_pose = airsim.Pose(airsim.Vector3r(0.0, 0.0, PARK_Z_UNDERGROUND), airsim.to_quaternion(0.0, 0.0, 0.0))
            for n in names:
                try:
                    c.simSetObjectPose(n, park_pose, True)
                    parked += 1
                except Exception:
                    pass
        except Exception:
            pass
        with self._lock:
            for a in self._agents:
                a.spawned_name = None
            for v in self._vehicles:
                v.spawned_name = None
            self._props.clear()
        return parked

    def _step_physics(self, dt: float) -> None:
        """Social-Force-Bewegung für Personen + realistische Fahrzeug-Trajektorien je Szenario & Phase."""
        now = time.monotonic()
        with self._lock:
            valid_phases = SCENARIO_PHASES.get(self._scenario, SCENARIO_PHASES["festival_engstelle"])
            if self._auto_cycle:
                dur = PHASE_DURATIONS_S.get(self._phase, 16.0)
                if (now - self._phase_started_ts) >= dur:
                    idx = (valid_phases.index(self._phase) + 1) % len(valid_phases)
                    self._phase = valid_phases[idx]
                    self._phase_started_ts = now
                    # Bei Start von vehicle_approach_intrusion: LKW + SUV sauber an Zufahrtsbeginn ansetzen
                    if self._phase == "vehicle_approach_intrusion":
                        for v in self._vehicles:
                            if v.role == "intruder_truck":
                                v.x, v.y, v.vx, v.vy, v.yaw_deg = -4.0, -1.2, 7.6, 0.0, 0.0
                            elif v.role == "approach_suv":
                                v.x, v.y, v.vx, v.vy, v.yaw_deg = -13.5, 0.5, 7.0, 0.0, 0.0
            scenario = self._scenario
            phase = self._phase
            phase_t = now - self._phase_started_ts
            agents = self._agents
            vehicles = self._vehicles

        if scenario == "weihnachtsmarkt_zufahrt":
            self._step_market_physics(dt, phase, phase_t, agents, vehicles)
            return

        bn_x, bn_y = 17.5, -1.1
        for i, a in enumerate(agents):
            if phase == "normal_flow":
                tx_v, ty_v = 1.35, 0.0
                if a.x > 36.0:
                    a.x = 7.0
                if a.role == "outside_group":
                    ty_v = max(-1.2, min(1.2, (-1.0 - a.y) * 0.4))
            elif phase == "bottleneck_surge":
                if a.role == "main_north":
                    dx, dy = (bn_x - 0.5) - a.x, (bn_y - 0.4) - a.y
                    dist = max(0.3, math.hypot(dx, dy))
                    spd = 1.8 if dist > 2.5 else 0.7
                    tx_v, ty_v = spd * dx / dist, spd * dy / dist
                elif a.role == "counter_south":
                    dx, dy = (bn_x + 0.5) - a.x, (bn_y + 0.4) - a.y
                    dist = max(0.3, math.hypot(dx, dy))
                    spd = 1.9 if dist > 2.5 else 0.8
                    tx_v, ty_v = spd * dx / dist, spd * dy / dist
                else:
                    dx, dy = bn_x - a.x, bn_y - a.y
                    dist = max(0.3, math.hypot(dx, dy))
                    tx_v, ty_v = 1.5 * dx / dist, 1.5 * dy / dist
            elif phase == "outside_group":
                if a.role == "outside_group":
                    dx, dy = 22.0 - a.x, 5.8 - a.y
                    dist = max(0.4, math.hypot(dx, dy))
                    spd = 2.1 if dist > 2.0 else 0.6
                    tx_v, ty_v = spd * dx / dist, spd * dy / dist
                else:
                    tx_v = 1.1 if a.role == "main_north" else -0.9
                    ty_v = max(-0.8, min(0.8, (-1.1 - a.y) * 0.25))
                    if a.x > 36.0:
                        a.x = 8.0
                    elif a.x < 7.0:
                        a.x = 35.0
            else:  # scatter_panic
                dx, dy = a.x - bn_x, a.y - bn_y
                dist = math.hypot(dx, dy)
                if dist < 0.4:
                    ang = (i * 1.618) * math.pi * 2.0
                    dx, dy, dist = math.cos(ang), math.sin(ang), 1.0
                tx_v, ty_v = 3.4 * dx / dist, 3.4 * dy / dist

            rep_x, rep_y = 0.0, 0.0
            for j, b in enumerate(agents):
                if i == j:
                    continue
                rx, ry = a.x - b.x, a.y - b.y
                d2 = rx * rx + ry * ry
                if 0.01 < d2 < 1.35:
                    d = math.sqrt(d2)
                    f = (1.16 - d) * 2.6
                    rep_x += (rx / d) * f
                    rep_y += (ry / d) * f

            a.vx = 0.70 * a.vx + 0.30 * (tx_v + rep_x)
            a.vy = 0.70 * a.vy + 0.30 * (ty_v + rep_y)
            spd_now = math.hypot(a.vx, a.vy)
            max_spd = 3.8 if phase == "scatter_panic" else 2.4
            if spd_now > max_spd:
                a.vx *= max_spd / spd_now
                a.vy *= max_spd / spd_now

            a.x = max(6.5, min(37.5, a.x + a.vx * dt))
            a.y += a.vy * dt
            if a.role == "outside_group" and phase == "outside_group":
                a.y = max(-4.5, min(8.2, a.y))
            elif phase == "scatter_panic":
                a.y = max(-6.5, min(6.5, a.y))
            else:
                a.y = max(-4.0, min(1.9, a.y))

            if spd_now > 0.25:
                target_yaw = math.degrees(math.atan2(a.vy, a.vx))
                diff = ((target_yaw - a.yaw_deg + 180.0) % 360.0) - 180.0
                a.yaw_deg = (a.yaw_deg + diff * 0.30 + 180.0) % 360.0 - 180.0

    def _step_market_physics(
        self,
        dt: float,
        phase: str,
        phase_t: float,
        agents: List[CrowdAgent],
        vehicles: List[DynamicVehicle],
    ) -> None:
        """Physik-Update für `weihnachtsmarkt_zufahrt` (Besucher + Zufahrts-LKW/SUV/Bus)."""
        # 1) Fahrzeuge aktualisieren
        for v in vehicles:
            if v.role == "cross_bus":
                # Shuttle-Bus quert ruhig auf der Querstraße (x = 1.2 m) von West nach Ost
                v.vx = 0.0
                v.vy = 4.2
                v.y += v.vy * dt
                v.yaw_deg = 90.0
                if v.y > 26.0:
                    v.y = -24.0
            elif v.role == "intruder_truck":
                if phase == "vehicle_approach_intrusion":
                    # Beschleunigt mit ~7.8 m/s (~28 km/h) in die Zufahrt & Sperrzone -> bremst kurz vor Pollern!
                    if v.x < 11.8:
                        v.vx = 7.8
                    else:
                        v.vx = max(0.0, v.vx - 9.0 * dt)
                    v.x += v.vx * dt
                    v.y = -1.2 + 0.3 * math.sin(phase_t * 2.0)
                    v.yaw_deg = 0.0
                    # Zyklischer Neustart nach Halt, falls Phase manuell festgehalten wird
                    if v.x >= 12.2 and v.vx < 0.1 and phase_t > 8.0 and int(phase_t) % 9 == 0:
                        v.x = -5.0
                elif phase == "evacuation_east":
                    # Steht gestoppt vor den Pollern
                    v.vx = 0.0
                    v.x = min(v.x, 11.8)
                else:
                    # Wartet außerhalb im Süden (Zufahrt noch ruhig)
                    v.vx = 0.0
                    v.x = -14.0
                    v.y = -1.2
            elif v.role == "approach_suv":
                if phase == "vehicle_approach_intrusion":
                    if v.x < 5.5:
                        v.vx = 7.2
                    else:
                        v.vx = max(0.0, v.vx - 8.0 * dt)
                    v.x += v.vx * dt
                    v.y = 0.7
                    v.yaw_deg = 0.0
                elif phase == "evacuation_east":
                    v.vx = 0.0
                else:
                    v.vx = 0.0
                    v.x = -22.5
                    v.y = 0.7

        # 2) 24 Marktbesucher je Phase steuern
        for i, a in enumerate(agents):
            if phase == "market_normal":
                # Lockeres Flanieren an den West- und Ost-Buden -> Mitte (-1.2 .. +2.4) bleibt als >3.5m Gasse frei!
                if a.role == "market_west":
                    ty = -3.4
                    tx_v = 0.85 if (i % 2 == 0) else -0.85
                else:
                    ty = -3.2 if (i % 3 == 0) else 2.2
                    tx_v = 0.75 if (i % 2 == 0) else -0.75
                ty_v = max(-1.2, min(1.2, (ty - a.y) * 0.8))
                if a.x > 29.5:
                    a.x = 15.5
                elif a.x < 15.2:
                    a.x = 29.0
            elif phase == "rescue_lane_choke":
                # Besucher strömen quer über die gesamte Marktstraße vor die Stände (x=19..24) -> Gasse < 3.5m!
                lane_slot = -3.8 + (i % 8) * 0.90
                tgt_x = 20.5 + (i // 8) * 1.4
                dx, dy = tgt_x - a.x, lane_slot - a.y
                dist = max(0.3, math.hypot(dx, dy))
                spd = 1.6 if dist > 1.2 else 0.35
                tx_v, ty_v = spd * dx / dist, spd * dy / dist
            elif phase == "vehicle_approach_intrusion":
                # Schreckreaktion weg vom anrollenden LKW bei (12, -1.2) nach Nordost!
                dx, dy = a.x - 12.5, a.y - (-1.2)
                dist = max(0.5, math.hypot(dx, dy))
                tx_v = 2.6 * (dx / dist) + 0.8
                ty_v = 2.4 * (dy / dist) + 0.9
            else:  # evacuation_east
                # Geordnete Räumung Richtung OSM-Ausweichkorridor Ost (`ausgang_ost`, y = +5.5 .. +8.5)!
                tgt_x = 16.5 + (i % 6) * 1.5
                tgt_y = 6.2 + (i % 3) * 0.8
                dx, dy = tgt_x - a.x, tgt_y - a.y
                dist = max(0.4, math.hypot(dx, dy))
                spd = 2.2 if dist > 1.5 else 0.5
                tx_v, ty_v = spd * dx / dist, spd * dy / dist

            rep_x, rep_y = 0.0, 0.0
            for j, b in enumerate(agents):
                if i == j:
                    continue
                rx, ry = a.x - b.x, a.y - b.y
                d2 = rx * rx + ry * ry
                if 0.01 < d2 < 1.25:
                    d = math.sqrt(d2)
                    f = (1.12 - d) * 2.4
                    rep_x += (rx / d) * f
                    rep_y += (ry / d) * f

            a.vx = 0.72 * a.vx + 0.28 * (tx_v + rep_x)
            a.vy = 0.72 * a.vy + 0.28 * (ty_v + rep_y)
            spd_now = math.hypot(a.vx, a.vy)
            max_spd = 3.2 if phase == "vehicle_approach_intrusion" else 2.2
            if spd_now > max_spd:
                a.vx *= max_spd / spd_now
                a.vy *= max_spd / spd_now

            a.x = max(14.8, min(32.5, a.x + a.vx * dt))
            a.y += a.vy * dt
            if phase in ("evacuation_east", "vehicle_approach_intrusion"):
                a.y = max(-4.8, min(9.5, a.y))
            else:
                a.y = max(-4.4, min(2.6, a.y))

            if spd_now > 0.22:
                target_yaw = math.degrees(math.atan2(a.vy, a.vx))
                diff = ((target_yaw - a.yaw_deg + 180.0) % 360.0) - 180.0
                a.yaw_deg = (a.yaw_deg + diff * 0.30 + 180.0) % 360.0 - 180.0

    def _run_loop(self) -> None:
        dt_target = 1.0 / self.tick_hz
        last_t = time.monotonic()
        try:
            client = airsim.MultirotorClient()
            client.confirmConnection()
            while not self._stop_ev.is_set():
                now = time.monotonic()
                dt = max(0.02, min(0.18, now - last_t))
                last_t = now
                with self._lock:
                    if not self._running:
                        break
                self._step_physics(dt)
                with self._lock:
                    ag_snap = [(a.spawned_name, a.x, a.y, a.yaw_deg) for a in self._agents if a.spawned_name]
                    vh_snap = [(v.spawned_name, v.x, v.y, v.z, v.yaw_deg) for v in self._vehicles if v.spawned_name]
                for sname, ax, ay, ayaw in ag_snap:
                    try:
                        client.simSetObjectPose(
                            sname,
                            airsim.Pose(airsim.Vector3r(ax, ay, 0.20), airsim.to_quaternion(0.0, 0.0, math.radians(ayaw))),
                            True,
                        )
                    except Exception as e:
                        self._last_error = str(e)
                for vname, vx, vy, vz, vyaw in vh_snap:
                    try:
                        client.simSetObjectPose(
                            vname,
                            airsim.Pose(airsim.Vector3r(vx, vy, vz), airsim.to_quaternion(0.0, 0.0, math.radians(vyaw))),
                            True,
                        )
                    except Exception as e:
                        self._last_error = str(e)
                with self._lock:
                    self._tick_count += 1
                elapsed = time.monotonic() - now
                self._stop_ev.wait(timeout=max(0.005, dt_target - elapsed))
        except Exception as e:
            logger.error("CrowdScenarioLoop Fehler: %s", e)
            with self._lock:
                self._last_error = str(e)
                self._running = False

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            phase_elapsed = round(max(0.0, time.monotonic() - self._phase_started_ts), 1) if self._running else 0.0
            valid_phases = SCENARIO_PHASES.get(self._scenario, SCENARIO_PHASES["festival_engstelle"])
            return {
                "running": self._running,
                "scenario": self._scenario,
                "available_scenarios": list(SCENARIO_PHASES.keys()),
                "phase": self._phase,
                "available_phases": list(valid_phases),
                "auto_cycle": self._auto_cycle,
                "phase_elapsed_s": phase_elapsed,
                "agent_count": sum(1 for a in self._agents if a.spawned_name),
                "vehicle_count": sum(1 for v in self._vehicles if v.spawned_name),
                "prop_count": len(self._props),
                "tick_count": self._tick_count,
                "uptime_s": round(max(0.0, time.time() - self._started_ts), 1) if self._running else 0.0,
                "error": self._last_error,
            }

    def evaluate_against_report(self, crowd_report: Dict[str, Any]) -> Dict[str, Any]:
        """
        NUR für Forschungs-Evaluation (/api/crowd/eval):
        Vergleicht echte Simulator-Crowd-Ground-Truth (2×2 m Zellen & Zählung) gegen die rein
        visuelle Drohnen-Analyse -> Counting MAE & Density Error!
        """
        with self._lock:
            gt_agents = [(a.y, a.x) for a in self._agents if a.spawned_name]  # ENU: E=y, N=x
            phase = self._phase
            scenario = self._scenario
        gt_total = len(gt_agents)
        cells: Dict[Tuple[int, int], int] = {}
        gt_outside = 0
        for e, n in gt_agents:
            gx, gy = int(math.floor(e / 2.0)), int(math.floor(n / 2.0))
            cells[(gx, gy)] = cells.get((gx, gy), 0) + 1
            if not (-5.5 <= e <= 3.2 and 4.0 <= n <= 42.0):
                gt_outside += 1
        gt_max_density = round(max(cells.values(), default=0) / 4.0, 3)

        est_total = int(crowd_report.get("total_detected_persons", 0))
        est_max_density = float(crowd_report.get("max_density_p_m2", 0.0))
        est_outside = int(crowd_report.get("outside_geofence_count", 0))

        return {
            "schema": "mavic_crowd_eval_v1",
            "scenario": scenario,
            "sim_phase": phase,
            "gt_total_persons": gt_total,
            "est_detected_persons": est_total,
            "counting_abs_error": abs(gt_total - est_total),
            "detection_recall_pct": round(100.0 * est_total / max(1, gt_total), 1),
            "gt_max_density_p_m2": gt_max_density,
            "est_max_density_p_m2": est_max_density,
            "density_abs_error_p_m2": round(abs(gt_max_density - est_max_density), 3),
            "gt_outside_geofence": gt_outside,
            "est_outside_geofence": est_outside,
            "risk_level": crowd_report.get("risk_level", "NORMAL"),
            "active_alert_types": [a.get("type") for a in crowd_report.get("active_alerts", [])],
        }
