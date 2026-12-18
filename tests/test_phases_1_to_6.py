#!/usr/bin/env python3
"""
Automatisierte Integrations- & Modultests für Phasen 1 bis 6:
- Phase 1: MetricsCollector + Scenario-YAML-Loader
- Phase 2: Cell Uncertainty (U), NBVPlanner (gain/cost im Geofence), CompetenceMonitor (verschärft nur!)
- Phase 3: SkillPredictor (Surprise-Messung), ReflexEngine (Whitelist + 0€ Auslösung)
- Phase 4: EpisodicMemory (SQLite), MapStore (Geohash + Alterung + 2D-ICP + MAP_CHANGE), HardExampleMiner, ModelRegistry
- Phase 5: SkillPromotionManager (draft->sim->shadow_done->live + Auto-Demote + ShadowSkillContext)
- Phase 6: FleetManager (Task-Gen + Greedy-Auktion + FleetSafetyGate 5m/Höhenstaffelung + UGV-Feedback)
"""

import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from competence_monitor import CompetenceMonitor
from episodic_memory import EpisodicMemory
from fleet_manager import FleetManager, FleetSafetyGate
from map_store import MapStore, encode_geohash
from metrics import MetricsCollector
from nbv_planner import NBVPlanner
from predictor import SkillPredictor
from reflex_engine import ReflexEngine
from safety_gate import SafetyGate
from scenario_runner import load_scenarios
from skill_gatekeeper import SkillGatekeeper
from training.evaluate import ModelRegistry
from training.hard_example_miner import HardExampleMiner
from ugv_bridge import UGVBridge
from world_model_3d import WorldModel3D


class TestPhases1To6(unittest.TestCase):
    def test_phase1_scenarios_and_metrics(self) -> None:
        scs = load_scenarios("sim/scenarios", suite="all")
        self.assertGreaterEqual(len(scs), 8)
        with TemporaryDirectory() as td:
            mc = MetricsCollector(runs_dir=td)
            mc.sample_pose_error((1.0, 2.0, 3.0), (1.0, 2.0, 3.0))
            mc.sample_pose_error((3.0, 2.0, 3.0), (1.0, 2.0, 3.0))
            m = mc.finalize("city_explore", "t1", "CityEnviron", 42, True, 500.0, 100.0, 90.0, 0, 0, 2, 1000, 200)
            self.assertEqual(m.area_per_battery_pct, 50.0)
            self.assertGreater(m.pose_rms_error_m, 1.0)
            self.assertTrue((Path(td) / "summary.csv").exists())

    def test_phase2_uncertainty_nbv_and_competence(self) -> None:
        wm = WorldModel3D(map_path="dataset/test_wm_p2.json")
        sg = SafetyGate("outdoor_free")
        sg.set_home(47.641468, -122.140165)

        # Unbekannte Zelle -> U = 1.0; mehrfach aus mehreren Blickwinkeln gesehen -> deutlich kleiner!
        self.assertEqual(wm.cell_uncertainty(None), 1.0)
        well_seen = {"label": "road_paved", "cls_p": {"road_paved": 0.95}, "log_odds": -3.5, "views": 0b11111111, "last_seen_ts": time.monotonic()}
        self.assertLess(wm.cell_uncertainty(well_seen), 0.15)

        u_grid, _ = wm.get_uncertainty_grid(radius_m=10.0)
        self.assertEqual(u_grid.shape[0], 41)

        nbv = NBVPlanner(wm, sg)
        best = nbv.best(n=24, is_sim=True)
        self.assertIsNotNone(best)
        self.assertGreater(best.expected_gain, 0.0)
        self.assertGreater(best.score, 0.0)

        # CompetenceMonitor darf Grenzen NUR verschärfen!
        class _DummyDrone:
            def __init__(self) -> None:
                self.safety = SafetyGate("outdoor_free")

            def get_status(self):
                return {"gps_satellites": 3, "gps_hdop": 8.0, "front_dist_m": None, "wind_mps": 9.0, "battery_pct": 28.0}

        class _DummyState:
            def __init__(self) -> None:
                import threading
                self.lock = threading.Lock()
                self.running = True
                self.competence = {}
                self.vo = None

        d = _DummyDrone()
        st = _DummyState()
        cm = CompetenceMonitor(st, d)
        # WN4 Hysterese: erst nach 3 fehlenden Tiefen-Ticks in Folge greift brake_scale >= 1.5 (kein 2-Hz-Flattern!)
        rep = cm.evaluate_once()
        self.assertLess(rep["overall"], 0.6)
        self.assertLessEqual(d.safety.competence_scale, 0.5)
        rep = cm.evaluate_once()
        rep = cm.evaluate_once()
        self.assertGreaterEqual(d.safety.brake_margin_scale, 1.5)

    def test_phase3_predictor_and_reflex_engine(self) -> None:
        wm = WorldModel3D(map_path="dataset/test_wm_p3.json")
        pred = SkillPredictor()
        exp = pred.expect("explore_unknown", {"max_waypoints": 2, "alt_m": 15.0}, wm, {"battery_pct": 90.0})
        # Sauberes Ergebnis -> niedrige Überraschung (< 0.3)
        s_low, _ = pred.surprise(exp, {"ok": True}, {"battery_pct": 88.0}, wm)
        self.assertLess(s_low, 0.30)
        # Fehlgeschlagen + Kollision -> hohe Überraschung (>= 0.6)
        s_hi, reason = pred.surprise(exp, {"ok": False, "summary": "Kollision"}, {"battery_pct": 70.0, "airsim_collided": True}, wm)
        self.assertGreaterEqual(s_hi, 0.60)
        self.assertTrue(len(reason) > 0)

        # ReflexEngine Whitelist & Auslösung
        import threading

        class _S:
            lock = threading.Lock()
            desk_mode = False
            competence = {"vo": 0.9, "wind": 0.85}
            logs = []
            def log_qwen(self, m): self.logs.append(m)

        class _D:
            profile = "outdoor_free"
            def get_status(self): return {"armed": True, "rel_alt_m": 5.0, "front_dist_m": 10.0}
            def set_flight_profile(self, p): self.profile = p
            def hover(self, from_watchdog=False): pass

        d = _D()
        re_eng = ReflexEngine(_S(), d, rules_path="nonexistent_test_reflexes.yaml")
        fired = re_eng.evaluate_event(None)
        self.assertEqual(fired, "wind_high")
        self.assertEqual(d.profile, "garden_safe")
        # Profil lockern über Reflex MUSS abgelehnt werden!
        bad = re_eng.propose_reflex("unlock_fast", {"armed": True}, [{"set_profile": "outdoor_free"}])
        self.assertFalse(bad["ok"])

    def test_phase4_episodic_mapstore_miner_and_registry(self) -> None:
        with TemporaryDirectory() as td:
            em = EpisodicMemory(db_path=str(Path(td) / "ep.db"))
            em.log_episode("u33d8c7", "sim", "explore_unknown", {}, 2.0, 0.9, 95.0, True, 0.1, "ok", 4.0, 25.0, 180.0)
            em.log_episode("u33d8c7", "sim", "explore_unknown", {}, 6.0, 0.7, 90.0, False, 0.8, "wind", 6.0, 30.0, 10.0)
            em.log_episode("u33d8c7", "sim", "explore_unknown", {}, 6.5, 0.7, 84.0, False, 0.75, "wind", 5.5, 28.0, 15.0)
            st = em.skill_stats("explore_unknown")
            self.assertEqual(st["runs"], 3)
            self.assertEqual(em.recent_failures_streak("explore_unknown"), 2)
            self.assertIn("explore_unknown", em.prompt_summary())

            # MapStore Geohash + Save/Load + Alterung
            gh = encode_geohash(51.4828, 11.9690, precision=7)
            self.assertEqual(len(gh), 7)
            ms = MapStore(maps_dir=str(Path(td) / "maps"))
            wm1 = WorldModel3D(map_path=str(Path(td) / "wm1.json"))
            wm1._grid[(2, 2)] = {"label": "road_paved", "z_m": 0.0, "max_obs_z": 0.0, "ugv_cost": 1.0, "log_odds": -2.0, "views": 3, "hits": 5}
            ms.save_site(wm1, 51.4828, 11.9690)
            wm2 = WorldModel3D(map_path=str(Path(td) / "wm2.json"))
            ld = ms.load_site(wm2, 51.4828, 11.9690)
            self.assertTrue(ld["loaded"])
            self.assertEqual(ld["cells"], 1)

            # HardExampleMiner
            hm = HardExampleMiner(out_dir=str(Path(td) / "hard"), min_interval_s=1.0)
            img = np.zeros((180, 320, 3), dtype=np.uint8)
            cap = hm.maybe_capture(img, [{"label": "person", "conf": 0.42, "bbox_norm": (0.2, 0.2, 0.3, 0.4)}])
            self.assertIsNotNone(cap)
            self.assertEqual(len(hm.list_pending_reviews()), 1)

            # ModelRegistry Holdout Gate
            reg = ModelRegistry(path=str(Path(td) / "reg.json"))
            ok1, _ = reg.gate_and_register("v1", "m1.onnx", {"map50": 0.55, "recall_per_class": {"person": 0.70, "power_pole": 0.60, "pylon": 0.60}})
            self.assertTrue(ok1)
            ok2, _ = reg.gate_and_register("v2", "m2.onnx", {"map50": 0.60, "recall_per_class": {"person": 0.50, "power_pole": 0.60, "pylon": 0.60}})
            self.assertFalse(ok2)  # person recall sank -> geblockt!

    def test_phase5_two_stage_custom_skill_gate(self) -> None:
        with TemporaryDirectory() as td:
            gk = SkillGatekeeper(root_dir=td)
            code = "def run(ctx, params):\n    ctx.take_photo()\n    return {'ok': True, 'summary': 'done'}\n"
            reg = gk.register_skill("snap_test", "Foto", code)
            self.assertTrue(reg["ok"])
            self.assertEqual(gk.get_stage("snap_test"), "draft")

            class _RunnerStub:
                def __init__(self, is_sim: bool) -> None:
                    self._stop_ev = type("_Ev", (), {"is_set": lambda self: False})()
                    self.drone = type("_Dr", (), {"get_status": lambda self: {"airsim_connected": is_sim}})()
                def _desk_mode(self): return False
                def _take_clean_photo(self): return {"ok": True}
                def _get_objects(self): return []
                def _sleep_interruptible(self, s): return True
                def _log(self, m): pass

            # SN1: In Stufe 'draft' im Simulator ERLAUBT, auf echter Drohne GEBLOCKT!
            res_sim = gk.execute_live("snap_test", _RunnerStub(is_sim=True), {})
            self.assertTrue(res_sim["ok"], res_sim)
            res_real_blocked = gk.execute_live("snap_test", _RunnerStub(is_sim=False), {})
            self.assertFalse(res_real_blocked["ok"])

            # Ohne explizite Cockpit-Freigabe kein 'live'
            self.assertFalse(gk.promote_to_live("snap_test", human_approved=False)["ok"])
            self.assertEqual(gk.get_stage("snap_test"), "draft")
            # Nach Cockpit-Freigabe -> 'live' auch auf echter Drohne erlaubt!
            self.assertTrue(gk.promote_to_live("snap_test", human_approved=True)["ok"])
            self.assertEqual(gk.get_stage("snap_test"), "live")
            res_real_ok = gk.execute_live("snap_test", _RunnerStub(is_sim=False), {})
            self.assertTrue(res_real_ok["ok"], res_real_ok)

    def test_phase6_fleet_auction_and_ugv_feedback(self) -> None:
        wm = WorldModel3D(map_path="dataset/test_wm_p6.json")
        # Erzeuge kleine Karte mit Straße + UGV-Ziel
        for gx in range(0, 20):
            for gy in range(0, 6):
                wm._grid[(gx, gy)] = {"label": "road_paved", "z_m": 0.0, "max_obs_z": 0.0, "ugv_cost": 1.0, "log_odds": -2.0, "views": 3, "hits": 5}
        fm = FleetManager(wm)

        class _SimUAV:
            def __init__(self, vid, kind, enu):
                self.id = vid
                self.kind = kind
                self._enu = enu
            def capabilities(self):
                return {"map_aerial", "map_area"} if self.kind == "uav_overwatch" else {"look_under_canopy", "inspect_low", "inspect_lz"}
            def status(self):
                return {"id": self.id, "kind": self.kind, "enu_m": list(self._enu), "battery_pct": 85.0, "busy": False, "connected": True}
            def execute(self, task): pass
            def stop(self): pass

        uav1 = _SimUAV("uav1", "uav_overwatch", [0.0, 0.0, 25.0])
        uav2 = _SimUAV("uav2", "uav_scout", [2.0, 2.0, 10.0])
        ugv1 = UGVBridge("ugv1", world_model=wm)
        fm.register_vehicle(uav1)
        fm.register_vehicle(uav2)
        fm.register_vehicle(ugv1)

        fm.add_user_task("map_area", [10.0, 10.0, 25.0], gain=8.0)
        fm.add_user_task("inspect_low", [12.0, 4.0, 8.0], gain=9.0)
        fm.add_user_task("deliver", [8.0, 2.0, 0.0], gain=10.0)
        assigned = fm.allocate(execute_live=False)
        self.assertEqual(len(assigned), 3)
        by_v = {a["vehicle_id"]: a["task_type"] for a in assigned}
        self.assertEqual(by_v["uav1"], "map_area")
        self.assertEqual(by_v["uav2"], "inspect_low")
        self.assertEqual(by_v["ugv1"], "deliver")

        # FleetSafetyGate blockiert Höhenverletzung (Scout auf 25 m -> verboten!)
        ok_fg, _ = FleetSafetyGate().check_assignment(uav2, [10.0, 10.0, 25.0], [uav1, uav2, ugv1])
        self.assertFalse(ok_fg)

        # UGV-Rückkopplung sperrt Zelle in Overwatch-Karte
        ugv1.report_blocked_cell(4.0, 1.0)
        ck = (int(4.0 / wm.GRID_RES_M), int(1.0 / wm.GRID_RES_M))
        self.assertEqual(wm._grid[ck]["ugv_cost"], 999.0)


if __name__ == "__main__":
    unittest.main()
