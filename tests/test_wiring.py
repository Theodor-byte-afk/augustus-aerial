#!/usr/bin/env python3
"""
Welle 0 / SN4 – Echte Verdrahtungstests (prüfen den realen Aufrufpfad statt isolierter Mocks!):
1. HN1: `RosettaDroneBridge.move_forward()` mit gesetztem (aber nicht lebendigem) `self.mav` + AirSim `SIM_REALISM=1`
   sendet TATSÄCHLICH 20-Hz-Velocity-Impulse an `airsim.move_velocity_body_step` (NICHT den Attrappenzweig `[SIM]`!).
2. S1/AN2: `SkillRunner` Stopp + sofortiger Neustart mit eigenem Stop-Event & Generationszähler ->
   alter Skill kann weder `active_skill` des neuen Laufs abräumen noch ihn stoppen.
3. AN4/WN1/AN3: Echtes `TemporalMemory.update()` -> `NEW_OBJECT` inkl. `dist_m` -> `ReflexEngine` löst `person_in_zone` aus,
   stoppt dabei laufenden Skill und Zustandsregel (`wind_high`) schluckt Ereignis NICHT weg!
"""

import threading
import time
import unittest

import numpy as np

from drone_bridge import RosettaDroneBridge
from flight_skills import SkillRunner
from reflex_engine import ReflexEngine
from shared_state import SharedState
from temporal_memory import TemporalMemory


class _FakeAirSim:
    def __init__(self) -> None:
        self.sim_realism = True
        self.vel_steps = []
        self.hovered = 0

    def is_connected(self) -> bool:
        return True

    def get_telemetry(self):
        return {
            "connected": True,
            "alt_m": 4.0,
            "yaw_deg": 0.0,
            "lat": 47.641468,
            "lon": -122.140165,
            "gimbal_pitch_deg": -10.0,
            "armed": True,
            "battery_pct": 95.0,
            "sim_realism": True,
            "wind_mps": 0.0,
            "collided": False,
            "collision_object": "",
            "collision_count": 0,
            "sim_level": "CityEnviron",
            "front_stereo_m": 15.0,
            "downward_ultrasonic_m": 4.0,
            "front_dist_m": 15.0,
        }

    def move_velocity_body_step(self, vx, vy, vz, yaw_dps, duration_s=0.08):
        self.vel_steps.append((vx, vy, vz, yaw_dps, duration_s))
        return {"ok": True}

    def hover(self):
        self.hovered += 1
        return {"ok": True}


class TestRealWiring(unittest.TestCase):
    def test_1_hn1_airsim_realism_actually_moves_even_when_mav_socket_exists(self) -> None:
        """HN1-Verdrahtungstest: `self.mav` ist gesetzt (Socket offen), aber kein Heartbeat -> MUSS AirSim steuern!"""
        fake_sim = _FakeAirSim()
        bridge = RosettaDroneBridge(airsim_bridge=fake_sim)
        bridge.running = True
        bridge.mav = object()  # Genau wie nach Start von _mavlink_loop ohne RosettaDrone!
        bridge.last_heartbeat = 0.0  # Kein echtes MAVLink-Heartbeat!
        bridge.safety.set_home(47.641468, -122.140165)

        res = bridge.move_forward(0.4, desk_mode=False)
        self.assertTrue(res["ok"], res)
        self.assertNotIn("simulated", res)
        self.assertGreaterEqual(len(fake_sim.vel_steps), 1, "AirSim erhielt KEINEN Velocity-Befehl (HN1-Regression)!")
        self.assertGreater(max(v[0] for v in fake_sim.vel_steps), 0.25)

    def test_2_s1_skill_runner_stop_and_restart_isolation(self) -> None:
        """S1/AN2-Verdrahtungstest: Alter Skill-Lauf darf neuen Lauf niemals abräumen oder stoppen."""
        st = SharedState(desk_mode=False, video_source_mode="sim")
        fake_sim = _FakeAirSim()
        bridge = RosettaDroneBridge(airsim_bridge=fake_sim)
        done_results = []
        runner = SkillRunner(state=st, drone=bridge, on_skill_done=lambda r: done_results.append(r))

        started_second = threading.Event()
        release_first = threading.Event()

        def _slow_first(_p):
            release_first.wait(timeout=1.5)
            return {"ok": True, "summary": "first"}

        def _second(_p):
            started_second.set()
            time.sleep(0.25)
            return {"ok": True, "summary": "second"}

        runner._resolve_skill = lambda name: _slow_first if name == "first" else _second
        runner.start_skill("first", {})
        time.sleep(0.05)
        runner.start_skill("second", {})
        self.assertTrue(started_second.wait(timeout=1.0))
        release_first.set()
        time.sleep(0.35)
        # Zweiter Skill muss sauber fertig sein & active_skill im SharedState leer!
        self.assertIsNone(st.active_skill)
        self.assertTrue(any(r.get("summary") == "second" for r in done_results))

    def test_3_an4_wn1_temporal_new_object_fires_person_in_zone_not_swallowed_by_wind(self) -> None:
        """AN4/WN1/AN3-Verdrahtungstest: TemporalMemory -> NEW_OBJECT(dist_m) -> ReflexEngine person_in_zone!"""
        st = SharedState(desk_mode=False, video_source_mode="sim")
        st.competence = {"overall": 0.6, "vo": 0.9, "wind": 0.90}  # wind_high ist aktiv!
        fake_sim = _FakeAirSim()
        bridge = RosettaDroneBridge(airsim_bridge=fake_sim)

        stopped_skills = []

        class _DummyRunner:
            def stop(self, reason=""):
                stopped_skills.append(reason)

        tm = TemporalMemory()
        tm.configure_watcher(enabled=True, watch_labels="person,car")
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        telem = {"armed": True, "rel_alt_m": 4.0, "heading_deg": 90.0, "gimbal_pitch_deg": -15.0, "front_dist_m": 12.0}
        ev = None
        for _ in range(7):
            got = tm.update(
                raw_frame=frame,
                yolo_objects=[{"id": 77, "label": "person", "offset_x": 0.05, "offset_y": 0.0, "box_h": 0.14, "d_front_m": 9.5}],
                telem=telem,
            )
            if got is not None:
                ev = got
                break
        self.assertIsNotNone(ev)
        self.assertEqual(ev["event_type"], "NEW_OBJECT")
        self.assertEqual(ev["dist_m"], 9.5)

        unhandled = []
        re_eng = ReflexEngine(
            state=st,
            drone=bridge,
            skill_runner=_DummyRunner(),
            on_unhandled_event=lambda e: unhandled.append(e),
            rules_path="nonexistent_wiring_test.yaml",
        )
        # Ereignis-Pass MUSS person_in_zone auslösen (NICHT von Zustandsregel wind_high geschluckt!)
        fired = re_eng.evaluate_event(ev)
        self.assertEqual(fired, "person_in_zone")
        self.assertGreaterEqual(fake_sim.hovered, 1)
        self.assertTrue(len(stopped_skills) >= 1, "Reflex-Hover muss laufenden Skill stoppen (AN3)!")
        self.assertEqual(st.active_track_id, 77)


if __name__ == "__main__":
    unittest.main()
