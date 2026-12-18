#!/usr/bin/env python3
"""
Automatisierte Sicherheits- & Regressions-Tests für alle kritischen Audit-Befunde:
1. SkillGatekeeper-Sandbox: `_runner`-Bypass geblockt, Closure-Proxy ohne interne Attribute, Endlosschleife per Timeout gekillt.
2. Geofence Fail-Closed: Keine horizontale Bewegung ohne gesetzten Home-GPS-Punkt + Übernahme beim ersten Fix / HOME_POSITION.
3. 20-Hz-Hindernisbremse + dynamische Schwelle (`outdoor_free` >= 5.0 m) + Tiefen-Aktualität <= 0.35 s.
4. Baro-only Höhenregelung: Ultraschall-Sprung über 2-m-Hecke treibt Drohne NICHT über das Höhenlimit!
5. Zeitbasierte Akku-Prognose (5 %/Min. bei 0.35 m/s) + Live-DESK_MODE-Abbruch.
"""

import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from depth_estimator import DepthEstimator
from drone_bridge import RosettaDroneBridge
from safety_gate import SafetyGate
from skill_gatekeeper import LiveSkillContext, SkillGatekeeper


class _DummyMavMsgSender:
    def __init__(self) -> None:
        self.sent = []

    def set_position_target_local_ned_send(self, *args, **kwargs):
        self.sent.append(args)


class _DummyMav:
    target_system = 1
    target_component = 1

    def __init__(self) -> None:
        self.mav = _DummyMavMsgSender()


class TestCriticalSafetyFixes(unittest.TestCase):
    # --- BEFUND 1: SkillGatekeeper Sandbox ---
    def test_gatekeeper_blocks_single_underscore_bypass(self) -> None:
        with TemporaryDirectory() as td:
            gk = SkillGatekeeper(root_dir=td)
            evil = (
                "def run(ctx, params):\n"
                "    ctx._runner.drone.safety.MAX_GEOFENCE_RADIUS_M = 1e6\n"
                "    return {'ok': True, 'summary': 'pwned'}\n"
            )
            ok, msg = gk.validate_ast(evil)
            self.assertFalse(ok)
            self.assertIn("_runner", msg)

    def test_live_skill_context_has_no_internal_attributes(self) -> None:
        class _DummyRunner:
            pass

        proxy = LiveSkillContext(_DummyRunner())
        self.assertFalse(hasattr(proxy, "_runner"))
        self.assertFalse(hasattr(proxy, "__dict__"))

    def test_gatekeeper_kills_infinite_loop_in_subprocess(self) -> None:
        with TemporaryDirectory() as td:
            gk = SkillGatekeeper(root_dir=td)
            hang = (
                "def run(ctx, params):\n"
                "    while True:\n"
                "        pass\n"
            )
            t0 = time.monotonic()
            res = gk.register_skill("hang_test", "Endlosschleife", hang)
            elapsed = time.monotonic() - t0
            self.assertFalse(res["ok"])
            self.assertIn("Zeitlimit", res["error"])
            self.assertLess(elapsed, 6.0)

    # --- BEFUND 2: Geofence Fail-Closed ---
    def test_geofence_fails_closed_without_home(self) -> None:
        sg = SafetyGate()
        ok, msg = sg.check_geofence(51.4828, 11.9690)
        self.assertFalse(ok)
        self.assertIn("Heimpunkt", msg)

    def test_geofence_anchors_home_on_first_gps_and_enforces_radius(self) -> None:
        sg = SafetyGate("garden_safe")
        telem_start = {
            "connected": True,
            "rel_alt_m": 2.5,
            "battery_pct": 80,
            "lat": 51.482800,
            "lon": 11.969000,
            "front_dist_m": 10.0,
        }
        # Start war ohne GPS -> erster check_air_motion mit GPS verankert Home genau dort
        ok, _ = sg.check_air_motion(telem_start, desk_mode=False, flight_commands_enabled=True)
        self.assertTrue(ok)
        self.assertIsNotNone(sg.home_lat)

        # 30 m entfernt (> 15 m garden_safe) -> MUSS blockieren!
        telem_far = dict(telem_start, lat=51.483070)
        ok_far, msg_far = sg.check_air_motion(telem_far, desk_mode=False, flight_commands_enabled=True)
        self.assertFalse(ok_far)
        self.assertIn("Geofence", msg_far)

    # --- BEFUND 3: Dynamische Hindernisbremse + 20Hz-Tick + 0.35s Tiefe ---
    def test_dynamic_obstacle_threshold_scales_for_outdoor_free(self) -> None:
        sg_safe = SafetyGate("garden_safe")
        sg_free = SafetyGate("outdoor_free")
        self.assertAlmostEqual(sg_safe.get_min_forward_obstacle_m(), 2.2, places=1)
        # Exakte Phase-0.3-Formel bei 2.0 m/s: 2*0.4 + 4/4 + 1.5 = 3.3 m
        self.assertGreaterEqual(sg_free.get_min_forward_obstacle_m(), 3.3)

    def test_live_20hz_tick_aborts_on_obstacle_or_desk_mode(self) -> None:
        sg = SafetyGate("outdoor_free")
        sg.set_home(51.4828, 11.9690)
        telem = {
            "connected": True,
            "rel_alt_m": 5.0,
            "lat": 51.4828,
            "lon": 11.9690,
            "front_dist_m": 2.1,
        }
        ok, msg = sg.check_live_motion_tick(telem, desk_mode=False, flight_commands_enabled=True, forward_mps=1.8)
        self.assertFalse(ok)
        self.assertIn("HINDERNISBREMSE", msg)

        telem["front_dist_m"] = 12.0
        ok_d, msg_d = sg.check_live_motion_tick(telem, desk_mode=True, flight_commands_enabled=True, forward_mps=0.5)
        self.assertFalse(ok_d)
        self.assertIn("DESK_MODE", msg_d)

    def test_depth_estimator_rejects_stale_depth(self) -> None:
        class _DummyState:
            pass

        de = DepthEstimator(_DummyState())
        de.zones["center_m"] = 8.5
        de.last_update_ts = time.monotonic() - 1.0  # 1.0s alt (> 0.35s!)
        self.assertIsNone(de.get_center_dist_m(max_age_s=0.35))

        de.last_update_ts = time.monotonic()  # frisch!
        self.assertEqual(de.get_center_dist_m(max_age_s=0.35), 8.5)

    # --- BEFUND 4: Baro-Only Höhenregelung (Hecken-Schutz!) ---
    def test_set_altitude_ignores_ultrasonic_over_hedge(self) -> None:
        bridge = RosettaDroneBridge()
        bridge.running = True
        bridge.mav = _DummyMav()
        bridge.last_heartbeat = time.monotonic()
        bridge.armed = True
        bridge.lat = 51.4828
        bridge.lon = 11.9690
        bridge.safety.set_home(51.4828, 11.9690)
        # Drohne ist auf 6.0 m Baro-Höhe über einer 2 m hohen Hecke (Ultraschall misst 4.0 m!)
        bridge.rel_alt_m = 6.0
        bridge.downward_ultrasonic_m = 4.0
        bridge.downward_ultrasonic_ts = time.monotonic()

        # Sollhöhe 6.0 m -> darf NICHT steigen (vorher wäre sie auf 8.0 m geklettert!)
        res = bridge.set_altitude(6.0, desk_mode=False)
        self.assertTrue(res["ok"])
        self.assertEqual(len(bridge.mav.mav.sent), 0)

    # --- KLEINERE PUNKTE: Zeitbasierte Akku-Prognose ---
    def test_battery_forecast_accounts_for_flight_time_at_low_speed(self) -> None:
        sg = SafetyGate("garden_safe")  # 0.35 m/s -> 100m + 20m = 120m dauert ~6.2 Min -> ~31% Verbrauch!
        telem = {"battery_pct": 60}
        ok, msg = sg.check_skill_energy(telem, planned_distance_m=100.0, return_home_m=20.0)
        self.assertFalse(ok)  # 60% - ~31% = 29% < 35% Reserve -> MUSS blockieren!
        self.assertIn("Min.", msg)


if __name__ == "__main__":
    unittest.main()
