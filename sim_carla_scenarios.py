#!/usr/bin/env python3
"""
Realistische CARLA 0.9.16 Großveranstaltungs- & Stadtszenarien (`sim_carla_scenarios.py`)
=========================================================================================
Nutzt CARLA's echte animierte UE-Fußgänger (`walker.pedestrian.*` + `controller.ai.walker`
mit NavMesh-Wegfindung) und echten KI-Stadtverkehr (`TrafficManager`) in `Town10HD` / `Town03`:

3 umschaltbare realistische Forschungsszenarien:
1. `plaza_crowd_surge`        : 90 echte animierte Fußgänger rund um den Innenstadtplatz/Kreuzung
                                mit dichter Verdichtung + 20 KI-Fahrzeugen, Tageslicht.
2. `plaza_vehicle_intrusion`  : Belebter Platz + gezielt auf die Fußgängerzone zufahrende Fahrzeuge
                                (Fahrzeug-Frühwarnung & Rettungsgassen-Test).
3. `night_rain_overwatch`     : Nacht, Straßenbeleuchtung, starker Regen & Pfützen-Reflexionen
                                als Wahrnehmungs-Stresstest für Dual-YOLO & Jev-1.14.

100 % Sim-to-Real-Parität:
- Ground-Truth-Positionen aus CARLA (`evaluate_against_situation`) werden AUSSCHLIESSLICH für
  objektive Forschungs-Auswertung (Counting MAE, 3D-GPS-Fehler, Vorwarnzeit) genutzt — NIEMALS
  für Tracking, Pointcloud oder Flugsteuerung!
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("sim_carla_scenarios")

try:
    import carla  # type: ignore

    HAS_CARLA = True
except Exception:
    carla = None  # type: ignore
    HAS_CARLA = False

CARLA_SCENARIOS = ("plaza_crowd_surge", "plaza_vehicle_intrusion", "night_rain_overwatch")


class CarlaScenarioManager:
    """Spawnt & verwaltet echte animierte Fußgängermengen, KI-Verkehr und Wetter in CARLA 0.9.16."""

    def __init__(self, host: str = "127.0.0.1", port: int = 2000) -> None:
        self.host = host
        self.port = port
        self._lock = threading.RLock()
        self._running = False
        self._scenario = "plaza_crowd_surge"
        self._started_ts = 0.0
        self._walker_actors: List[Any] = []
        self._controller_actors: List[Any] = []
        self._vehicle_actors: List[Any] = []
        self._plaza_center: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def _apply_weather(self, world: Any, scenario: str) -> None:
        if scenario == "night_rain_overwatch":
            w = carla.WeatherParameters(
                cloudiness=85.0,
                precipitation=65.0,
                precipitation_deposits=60.0,
                wind_intensity=35.0,
                sun_azimuth_angle=180.0,
                sun_altitude_angle=-12.0,  # Nacht + Straßenlaternen!
                fog_density=18.0,
                wetness=80.0,
            )
        elif scenario == "plaza_vehicle_intrusion":
            w = carla.WeatherParameters(
                cloudiness=40.0,
                precipitation=0.0,
                sun_azimuth_angle=220.0,
                sun_altitude_angle=28.0,  # Nachmittags-Schatten (Weihnachtsmarkt-Licht)
                fog_density=6.0,
            )
        else:
            w = carla.WeatherParameters.ClearNoon
        world.set_weather(w)

    def start(
        self,
        scenario: str = "plaza_crowd_surge",
        n_walkers: int = 85,
        n_vehicles: int = 22,
        carla_bridge: Any = None,
    ) -> Dict[str, Any]:
        if not HAS_CARLA:
            return {"ok": False, "error": "Python-Paket 'carla' nicht installiert."}

        req_sc = scenario if scenario in CARLA_SCENARIOS else "plaza_crowd_surge"
        if self.is_running:
            self.stop()

        try:
            client = carla.Client(self.host, self.port)
            client.set_timeout(12.0)
            world = client.get_world()
            self._apply_weather(world, req_sc)

            bp_lib = world.get_blueprint_library()
            m = world.get_map()
            spawn_points = m.get_spawn_points()
            if not spawn_points:
                return {"ok": False, "error": "Keine Spawn-Punkte auf der CARLA-Karte gefunden."}

            # Zentralen, belebten Innenstadt-Schnittpunkt als Beobachtungsplatz wählen
            xs = [sp.location.x for sp in spawn_points]
            ys = [sp.location.y for sp in spawn_points]
            zs = [sp.location.z for sp in spawn_points]
            cx = float(sorted(xs)[len(xs) // 2])
            cy = float(sorted(ys)[len(ys) // 2])
            cz = float(sorted(zs)[len(zs) // 2])

            rng = random.Random(2026)

            # 1) KI-Verkehr spawnen (Autos, Vans, Busse, LKW, Motorräder)
            tm = client.get_trafficmanager(8000)
            tm.set_global_distance_to_leading_vehicle(2.5)
            veh_bps = [bp for bp in bp_lib.filter("vehicle.*") if int(bp.get_attribute("number_of_wheels")) >= 2]
            rng.shuffle(spawn_points)
            spawned_vehs: List[Any] = []
            for sp in spawn_points[: min(len(spawn_points), max(6, int(n_vehicles)))]:
                bp = rng.choice(veh_bps)
                if bp.has_attribute("color"):
                    bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
                if bp.has_attribute("role_name"):
                    bp.set_attribute("role_name", "autopilot")
                v = world.try_spawn_actor(bp, sp)
                if v is not None:
                    try:
                        v.set_autopilot(True, tm.get_port())
                        if req_sc == "plaza_vehicle_intrusion" and len(spawned_vehs) < 3:
                            # 3 Fahrzeuge mit leicht erhöhtem Tempo im Annäherungskorridor
                            tm.vehicle_percentage_speed_difference(v, -25.0)
                    except Exception:
                        pass
                    spawned_vehs.append(v)

            # 2) Echte animierte Fußgängermenge rund um das Platz-Zentrum spawnen!
            walker_bps = bp_lib.filter("walker.pedestrian.*")
            ctrl_bp = bp_lib.find("controller.ai.walker")
            spawned_walkers: List[Any] = []
            spawned_ctrls: List[Any] = []
            target_n = max(20, min(150, int(n_walkers)))
            attempts = 0
            while len(spawned_walkers) < target_n and attempts < target_n * 6:
                attempts += 1
                loc = world.get_random_location_from_navigation()
                if loc is None:
                    continue
                # 75 % der Fußgänger gezielt im 42-m-Radius rund um unseren beobachteten Platz konzentrieren!
                if len(spawned_walkers) < int(target_n * 0.75):
                    if math.hypot(loc.x - cx, loc.y - cy) > 42.0:
                        continue
                wbp = rng.choice(walker_bps)
                if wbp.has_attribute("is_invincible"):
                    wbp.set_attribute("is_invincible", "false")
                tf = carla.Transform(loc, carla.Rotation(yaw=rng.uniform(-180.0, 180.0)))
                w_actor = world.try_spawn_actor(wbp, tf)
                if w_actor is not None:
                    spawned_walkers.append(w_actor)

            # AI-Walker-Controller starten (echte Geh-Animation + NavMesh-Ziel!)
            world.set_pedestrians_cross_factor(0.35 if req_sc == "plaza_crowd_surge" else 0.18)
            for w_actor in spawned_walkers:
                ctrl = world.try_spawn_actor(ctrl_bp, carla.Transform(), attach_to=w_actor)
                if ctrl is not None:
                    spawned_ctrls.append(ctrl)
            time.sleep(0.15)
            for ctrl in spawned_ctrls:
                try:
                    ctrl.start()
                    dst = world.get_random_location_from_navigation()
                    if dst is not None:
                        ctrl.go_to_location(dst)
                    ctrl.set_max_speed(rng.uniform(1.1, 2.2))
                except Exception:
                    pass

            # 3) Drohne im schrägen Overwatch genau über dem dichtesten Fußgänger-Cluster positionieren
            if spawned_walkers:
                wxs = [w.get_location().x for w in spawned_walkers]
                wys = [w.get_location().y for w in spawned_walkers]
                wzs = [w.get_location().z for w in spawned_walkers]
                cx = float(sorted(wxs)[len(wxs) // 2])
                cy = float(sorted(wys)[len(wys) // 2])
                cz = float(sorted(wzs)[len(wzs) // 2])

            if carla_bridge is not None and hasattr(carla_bridge, "set_overwatch_pose"):
                carla_bridge.set_overwatch_pose(
                    carla_x=cx - 16.0,
                    carla_y=cy - 10.0,
                    alt_above_ground_m=22.0,
                    yaw_deg=32.0,
                    gimbal_pitch_deg=-44.0,
                    ground_z=cz,
                )

            with self._lock:
                self._running = True
                self._scenario = req_sc
                self._started_ts = time.time()
                self._walker_actors = spawned_walkers
                self._controller_actors = spawned_ctrls
                self._vehicle_actors = spawned_vehs
                self._plaza_center = (cx, cy, cz)
                self._last_error = None

            return {
                "ok": True,
                "scenario": req_sc,
                "walkers": len(spawned_walkers),
                "vehicles": len(spawned_vehs),
                "plaza_center": [round(cx, 1), round(cy, 1), round(cz, 1)],
                "message": f"CARLA-Szenario '{req_sc}' gestartet ({len(spawned_walkers)} echte Fußgänger, {len(spawned_vehs)} KI-Fahrzeuge).",
            }
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            return {"ok": False, "error": f"CARLA-Szenario fehlgeschlagen: {exc}"}

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            ctrls = list(self._controller_actors)
            walkers = list(self._walker_actors)
            vehs = list(self._vehicle_actors)
            self._controller_actors.clear()
            self._walker_actors.clear()
            self._vehicle_actors.clear()
            was_running = self._running
            self._running = False

        removed = 0
        for c in ctrls:
            try:
                c.stop()
                c.destroy()
                removed += 1
            except Exception:
                pass
        for a in walkers + vehs:
            try:
                a.destroy()
                removed += 1
            except Exception:
                pass
        return {"ok": True, "was_running": was_running, "removed": removed}

    def get_ground_truth_walkers_enu(self, carla_bridge: Any) -> List[Dict[str, Any]]:
        """NUR für die Forschungs-Testsuite / Evaluation (nie für Live-Tracking!)."""
        if carla_bridge is None:
            return []
        gt = carla_bridge.get_ground_truth_pose()
        hx, hy, hz = gt.get("home_xyz", [0.0, 0.0, 0.0])
        out: List[Dict[str, Any]] = []
        with self._lock:
            walkers = list(self._walker_actors)
        for w in walkers:
            try:
                loc = w.get_location()
                vel = w.get_velocity()
                out.append(
                    {
                        "id": int(w.id),
                        "enu_m": [round(loc.y - hy, 2), round(loc.x - hx, 2), round(loc.z - hz, 2)],
                        "speed_mps": round(math.hypot(vel.x, vel.y), 2),
                    }
                )
            except Exception:
                continue
        return out

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "scenario": self._scenario,
                "available_scenarios": list(CARLA_SCENARIOS),
                "walker_count": len(self._walker_actors),
                "vehicle_count": len(self._vehicle_actors),
                "uptime_s": round(max(0.0, time.time() - self._started_ts), 1) if self._running else 0.0,
                "error": self._last_error,
            }
