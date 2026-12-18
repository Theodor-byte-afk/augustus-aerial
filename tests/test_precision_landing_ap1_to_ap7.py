#!/usr/bin/env python3
"""Unit- & Verdrahtungstests für den gesamten Verbesserungsplan AP1 bis AP7."""

import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from depth_estimator import DepthEstimator
from drone_bridge import RosettaDroneBridge as DroneBridge
from flight_skills import SkillRunner as FlightSkillRunner
from safety_gate import SafetyGate
from shared_state import SharedState
from vision_tracker import VisionTracker
from world_model_3d import WorldModel3D


class _DummyAirSim:
    """Minimaler AirSim-Mock für AP2-vel_cb & Höhen-Sync-Tests."""

    def __init__(self) -> None:
        self.sim_realism = True
        self.running = True
        self.target_alt_m = 10.0
        self.alt_m = 10.0
        self.cmds = []
        self.synced_count = 0
        self.hover_count = 0
        self.gimbal_calls = []

    def is_connected(self) -> bool:
        return True

    def get_telemetry(self) -> dict:
        return {
            "connected": True,
            "alt_m": self.alt_m,
            "yaw_deg": 0.0,
            "lat": 47.641468,
            "lon": -122.140165,
            "gimbal_pitch_deg": -90.0,
            "armed": True,
            "battery_pct": 90.0,
            "sim_realism": True,
            "wind_mps": 0.0,
            "collided": False,
            "collision_object": "",
            "collision_count": 0,
            "sim_level": "AirSimNH",
            "front_stereo_m": 20.0,
            "downward_ultrasonic_m": max(0.3, self.alt_m - 1.7),
            "front_dist_m": 20.0,
        }

    def move_velocity_body_step(self, vx: float, vy: float, vz: float, yaw: float, duration_s: float = 0.2) -> dict:
        self.cmds.append((round(vx, 3), round(vy, 3), round(vz, 3), round(yaw, 1)))
        if abs(vz) >= 0.05:
            self.alt_m = max(1.7, self.alt_m - vz * 0.25)
            self.target_alt_m = round(self.alt_m, 2)
        return {"ok": True}

    def sync_target_alt_to_current(self) -> float:
        self.synced_count += 1
        self.target_alt_m = round(self.alt_m, 2)
        return self.target_alt_m

    def hover(self) -> dict:
        self.hover_count += 1
        return {"ok": True}

    def set_gimbal(self, pitch: float, smooth: bool = True) -> dict:
        self.gimbal_calls.append((round(pitch, 1), smooth))
        return {"ok": True}


class TestPrecisionLandingAP1ToAP7(unittest.TestCase):
    def test_ap2_vel_cb_and_altitude_sync(self) -> None:
        """AP2: vel_cb steuert 20Hz-Velocity durch SafetyGate, beendet bei None & synchronisiert Sollhöhe."""
        br = DroneBridge()
        br.flight_commands_enabled = True
        br.running = True
        br.safety.set_flight_profile("outdoor_free")
        br.safety.set_home(47.641468, -122.140165)
        sim = _DummyAirSim()
        br.airsim = sim

        ticks = {"n": 0}

        def _vel_cb(st: dict):
            ticks["n"] += 1
            if ticks["n"] <= 6:
                return (0.3, -0.2, 0.4, 0.0)  # Sinken mit vz_ned = +0.4 m/s
            return None

        res = br.move_velocity(duration_s=5.0, desk_mode=False, vel_cb=_vel_cb)
        self.assertTrue(res["ok"], msg=str(res))
        self.assertTrue(res.get("stopped_by_cb"))
        self.assertGreaterEqual(len(sim.cmds), 1)
        self.assertGreaterEqual(sim.synced_count, 1)
        self.assertLess(sim.target_alt_m, 10.0)  # Sollhöhe wurde nach Sinkflug abgesenkt (kein Gummiband!)

    def test_ap3_landing_target_radar_exemption_keeps_other_obstacles(self) -> None:
        """AP3: Landeziel-ID wird im Seitenradar ausgenommen, ein zweites Auto bremst aber weiter!"""
        st = SharedState(desk_mode=False, video_source_mode="sim")
        wm = st.world_model
        wm.home_lat, wm.home_lon = 47.641468, -122.140165
        now = time.monotonic()

        # Drohne bei (0, 0, 2.5m), Heading 0°; Zielauto #10 bei (1.4m Ost), Nachbarauto #11 bei (-1.5m West)
        wm.drone_enu = (0.0, 0.0, 2.5)
        wm._landmarks[10] = {
            "id": 10, "label": "car", "category": "dynamic",
            "enu_m": [1.4, 0.0, 0.0], "height_m": 1.75, "width_m": 2.0,
            "last_seen_mono": now, "observations": 5, "unconfirmed": False,
        }
        wm._landmarks[11] = {
            "id": 11, "label": "car", "category": "dynamic",
            "enu_m": [-1.5, 0.0, 0.0], "height_m": 1.75, "width_m": 2.0,
            "last_seen_mono": now, "observations": 5, "unconfirmed": False,
        }

        # Ohne Ausnahme: beide Richtungen (E=Rechts, W=Links) geblockt!
        with wm.lock:
            wm._update_radar_locked(
                now=now, depth_map_m=None, drone_enu=(0.0, 0.0, 2.5),
                heading_deg=0.0, gimbal_deg=-90.0, front_stereo_m=None, ultra_m=2.5, alt_m=2.5,
            )
        r8_no_exempt = wm.get_radar_8()
        e_sec = next(s for s in r8_no_exempt if s["sector"] == "E")
        w_sec = next(s for s in r8_no_exempt if s["sector"] == "W")
        self.assertLess(e_sec["dist_m"], 2.0)
        self.assertLess(w_sec["dist_m"], 2.0)

        # Mit AP3-Ausnahme für Zielauto #10: E (Rechts) ist FREI, aber Nachbarauto #11 im Westen bremst weiter!
        st.set_landing_target_id(10)
        with wm.lock:
            wm._update_radar_locked(
                now=now + 2.0, depth_map_m=None, drone_enu=(0.0, 0.0, 2.5),
                heading_deg=0.0, gimbal_deg=-90.0, front_stereo_m=None, ultra_m=2.5, alt_m=2.5,
            )
        r8_exempt = wm.get_radar_8()
        e_sec2 = next(s for s in r8_exempt if s["sector"] == "E")
        w_sec2 = next(s for s in r8_exempt if s["sector"] == "W")
        self.assertGreater(e_sec2["dist_m"], 20.0)  # Zielauto #10 ausgenommen!
        self.assertLess(w_sec2["dist_m"], 2.0)      # Nachbarauto #11 bremst weiter!

        gate = SafetyGate()
        gate.set_home(47.641468, -122.140165)
        telem = {"connected": True, "rel_alt_m": 2.5, "heading_deg": 0.0, "lat": 47.641468, "lon": -122.140165}
        ok_right, _ = gate.check_live_motion_tick(telem, False, True, right_mps=0.4, radar_8=r8_exempt)
        ok_left, _ = gate.check_live_motion_tick(telem, False, True, right_mps=-0.4, radar_8=r8_exempt)
        self.assertTrue(ok_right)
        self.assertFalse(ok_left)

    def test_ap4_land_on_target_aborts_on_moving_and_person(self) -> None:
        """AP4: land_on_target bricht strikt ab, wenn das Ziel fährt oder eine Person < 5 m entfernt steht."""
        st = SharedState(desk_mode=False, video_source_mode="sim")
        drone = MagicMock()
        drone.get_status.return_value = {
            "airsim_connected": True, "armed": True, "rel_alt_m": 8.0, "heading_deg": 0.0,
            "downward_ultrasonic_m": 7.9, "front_dist_m": 20.0,
        }
        drone.safety = SafetyGate()
        runner = FlightSkillRunner(st, drone)

        # Fall 1: Bewegtes Auto -> Abbruch!
        st.yolo_objects = [
            {"id": 42, "label": "car", "enu_m": [2.0, 2.0, 0.0], "height_m": 1.6, "motion_state": "moving", "speed_ms": 2.4}
        ]
        res_mov = runner._skill_land_on_target({"track_id": 42, "target_label": "car"})
        self.assertFalse(res_mov["ok"])
        self.assertIn("bewegt sich", res_mov["summary"])

        # Fall 2: Stehendes Auto, aber Person 2.5 m daneben -> Abbruch!
        st.yolo_objects = [
            {"id": 42, "label": "car", "enu_m": [2.0, 2.0, 0.0], "height_m": 1.6, "motion_state": "stationary", "speed_ms": 0.0},
            {"id": 99, "label": "person", "enu_m": [4.0, 2.0, 0.0], "height_m": 1.7, "motion_state": "stationary", "speed_ms": 0.0},
        ]
        res_pers = runner._skill_land_on_target({"track_id": 42, "target_label": "car"})
        self.assertFalse(res_pers["ok"])
        self.assertIn("Person", res_pers["summary"])
        self.assertIsNone(st.landing_target_id)

    def test_ap5_non_blocking_actuator_and_8s_hold(self) -> None:
        """AP5: VisionTracker hat 8s Hold und nicht-blockierendes request_gimbal(smooth=False)."""
        st = SharedState(desk_mode=False, video_source_mode="sim")
        sim = _DummyAirSim()
        drone = SimpleNamespace(set_gimbal=sim.set_gimbal, turn_by=lambda d, desk_mode=False: {"ok": True})
        vt = VisionTracker(st, drone)
        self.assertEqual(vt.target_lost_hold_sec, 8.0)

        # Actuator-Thread starten und nicht-blockierenden Gimbal-Befehl testen
        vt._act_thread = vt._act_thread or None
        import threading
        t = threading.Thread(target=vt._actuator_loop, daemon=True)
        t.start()
        t0 = time.monotonic()
        vt.request_gimbal(-72.0)
        call_ms = (time.monotonic() - t0) * 1000.0
        self.assertLess(call_ms, 50.0)  # Kehrt sofort zurück, blockiert Vision nicht!
        time.sleep(0.15)
        st.running = False
        vt._act_ev.set()
        t.join(timeout=1.0)
        self.assertEqual(sim.gimbal_calls[-1], (-72.0, False))

    def test_ap6_gimbal_aware_depth_calibration_nadir(self) -> None:
        """AP6: Bei Gimbal -90° ignoriert Tiefen-Eichung Front-Stereo & eicht stabil gegen Nadir-Ultraschall."""
        st = SharedState(desk_mode=False, video_source_mode="sim")
        de = DepthEstimator(st)
        raw_depth = np.full((100, 100), 4.0, dtype=np.float32)  # Rohwert 4.0 m, echter Ultraschall = 5.0 m -> Soll-Skala 1.25
        telem_nadir = {
            "gimbal_pitch_deg": -90.0,
            "front_stereo_m": 25.0,  # Zeigt waagrecht nach vorne -> DARF bei -90° NICHT eingemischt werden!
            "downward_ultrasonic_m": 5.0,
            "rel_alt_m": 5.0,
        }
        for _ in range(30):
            de._update_scale_calibration(raw_depth, telem_nadir)
        self.assertEqual(de.calib_source, "nadir_ultrasonic")
        # Erwartetes Verhältnis 5.0 / 4.0 = 1.25 (innerhalb ±10 %!)
        self.assertAlmostEqual(de.scale_factor, 1.25, delta=0.05)

    def test_ap7_find_target_fixed_id_and_haus_synonym(self) -> None:
        """AP7: _find_target hält feste Track-ID und mappt 'haus' auf building_roof/building_wall."""
        st = SharedState(desk_mode=False, video_source_mode="sim")
        drone = MagicMock()
        runner = FlightSkillRunner(st, drone)
        st.yolo_objects = [
            {"id": 1, "label": "car", "d_front_m": 4.0, "box_h": 0.4},
            {"id": 2, "label": "car", "d_front_m": 9.0, "box_h": 0.2},
            {"id": 3, "label": "building_roof", "d_front_m": 14.0, "box_h": 0.5},
        ]
        # Feste Track-ID #2 darf NICHT auf größeres Auto #1 springen!
        picked = runner._find_target("car", track_id=2)
        self.assertIsNotNone(picked)
        self.assertEqual(picked["id"], 2)
        # Synonym 'haus' findet building_roof!
        picked_h = runner._find_target("haus")
        self.assertIsNotNone(picked_h)
        self.assertEqual(picked_h["id"], 3)


if __name__ == "__main__":
    unittest.main()
