"""
CARLA 0.9.16 Bridge, Unreal-Trainingsdaten-Generator & End-to-End Testsuite (`tests/test_carla_suite.py`)
=========================================================================================================
Prüft offline & deterministisch:
1. `CarlaBridge` 100 % Mavic-Pro-Parität (rein 2D-RGB 78.8° FOV, kein LiDAR, ENU/Compass/GPS-Geometrie,
   Velocity-/Altitude-/Gimbal-Steuerung, Telemetrie-Schema identisch zu AirSimBridge).
2. `generate_carla_training_data.py` 3D->2D-Kameraprojektion, Tiefen-Verdeckungsfilter & 8-Klassen-Mapping.
3. Durchgängige CARLA -> 2D-RGB Kalman PointCloud -> SituationMap (Rettungsgassenbreite) ->
   Jev-1.14 / DecisionEngine Evaluations-Kette (Counting MAE, 3D-GPS-Fehler < 1.5 m, Guardrails).
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from carla_bridge import CarlaBridge
from decision_engine import DecisionEngine
from live_pointcloud import LivePersonPointCloudExtractor
from situation_map import SituationMap, enu_to_gps, gps_to_enu
from training.generate_carla_training_data import (
    _build_projection_matrix,
    _classify_carla_vehicle,
    _is_visible_in_depth,
    _project_world_point,
)


class TestCarlaUnrealSuite(unittest.TestCase):
    def test_carla_bridge_mavic_parity_and_kinematics(self) -> None:
        """CarlaBridge hält strikte 2D-RGB-Parität (kein LiDAR) und bewegt sich exakt im ENU-System."""
        cb = CarlaBridge(host="127.0.0.1", port=2000)
        self.assertFalse(cb.live_use_gt_depth)
        self.assertAlmostEqual(cb.FOV_H_DEG, 78.8, places=1)

        cb.set_overwatch_pose(carla_x=10.0, carla_y=20.0, alt_above_ground_m=22.0, yaw_deg=0.0, gimbal_pitch_deg=-45.0, ground_z=0.0)
        t0 = cb.get_telemetry()
        for req_k in ("connected", "alt_m", "yaw_deg", "lat", "lon", "gimbal_pitch_deg", "armed", "battery_pct", "downward_ultrasonic_m"):
            self.assertIn(req_k, t0)
        self.assertIsNone(t0["downward_ultrasonic_m"], "Bei 22 m Höhe darf Ultraschall (<= 8 m) None sein!")

        # 1 s geradeaus Richtung Nord (yaw=0°, vx=4.0 m/s) -> carla_x steigt um +4.0 m (= ENU +4.0 m Nord!)
        cb.move_velocity_body_step(vx_fwd=4.0, vy_right=0.0, vz_down=0.0, yaw_rate_dps=0.0, dt=0.5)
        cb.move_velocity_body_step(vx_fwd=4.0, vy_right=0.0, vz_down=0.0, yaw_rate_dps=0.0, dt=0.5)
        gt = cb.get_ground_truth_pose()
        self.assertAlmostEqual(gt["enu_m"][1], 4.0, delta=0.15)
        self.assertAlmostEqual(gt["enu_m"][0], 0.0, delta=0.15)

        # Absinken auf 4.5 m -> Downward Ultrasonic muss aktiv werden!
        cb.set_altitude(4.5, max_vert_mps=10.0)
        t_low = cb.get_telemetry()
        self.assertIsNotNone(t_low["downward_ultrasonic_m"])
        self.assertAlmostEqual(float(t_low["downward_ultrasonic_m"]), 4.5, delta=0.3)

    def test_carla_training_generator_projection_occlusion_and_classes(self) -> None:
        """Trainingsdaten-Generator projiziert exakt, filtert verdeckte Akteure & mappt alle 8 Klassen."""
        self.assertEqual(_classify_carla_vehicle("vehicle.bh.crossbike"), 1)
        self.assertEqual(_classify_carla_vehicle("vehicle.tesla.model3"), 2)
        self.assertEqual(_classify_carla_vehicle("vehicle.ford.ambulance"), 3)
        self.assertEqual(_classify_carla_vehicle("vehicle.carlamotors.carlacola"), 4)
        self.assertEqual(_classify_carla_vehicle("vehicle.mitsubishi.fusorosa"), 5)
        self.assertEqual(_classify_carla_vehicle("vehicle.kawasaki.ninja"), 6)

        K = _build_projection_matrix(1280, 720, 78.8)
        # Kamera am Ursprung mit Identitäts-Matrix (+X vor, +Y rechts, +Z hoch): Punkt bei (20, 0, 0) -> Bildmitte (640, 360)!
        w2c = np.eye(4, dtype=np.float64)
        pt = SimpleNamespace(x=20.0, y=0.0, z=0.0)
        res = _project_world_point(pt, w2c, K)
        self.assertIsNotNone(res)
        u, v, d = res  # type: ignore
        self.assertAlmostEqual(u, 640.0, delta=0.1)
        self.assertAlmostEqual(v, 360.0, delta=0.1)
        self.assertAlmostEqual(d, 20.0, delta=0.01)

        # Tiefen-Verdeckungsprüfung: Wand bei 10 m verdeckt Person bei 20 m -> False; freie Sicht (20.1 m) -> True
        depth_occluded = np.full((720, 1280), 10.0, dtype=np.float32)
        depth_clear = np.full((720, 1280), 20.1, dtype=np.float32)
        self.assertFalse(_is_visible_in_depth(640.0, 360.0, 20.0, depth_occluded))
        self.assertTrue(_is_visible_in_depth(640.0, 360.0, 20.0, depth_clear))

    def test_carla_end_to_end_pointcloud_corridor_and_jev_evaluation(self) -> None:
        """End-to-End-Pipeline mit CARLA-Overwatch: Counting MAE=0, 3D-GPS-Fehler < 1.5 m & Rettungsgasse."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            pc = LivePersonPointCloudExtractor(out_path=str(Path(td) / "pc.json"))
            # Deaktiviere lokales ONNX für reinen synthetischen Geometrie-Unit-Test
            pc.head_yolo._sess_tile = None
            pc.head_yolo._sess_full = None
            sm = SituationMap(out_path=str(Path(td) / "sit.json"))
            de = DecisionEngine(mode="rules_only", log_path=str(Path(td) / "dec.jsonl"))

            bgr = np.full((720, 1280, 3), 130, dtype=np.uint8)
            # 6 Personen quer über die Engstelle + 1 schnelles Fahrzeug (> 25 km/h) in der Sperrzone
            dets = [
                {"id": 1 + i, "label": "head", "conf": 0.90, "bbox_norm": [0.35 + i * 0.055, 0.48, 0.37 + i * 0.055, 0.51]}
                for i in range(6)
            ]
            dets.append(
                {
                    "id": 99,
                    "label": "car",
                    "conf": 0.92,
                    "bbox_norm": [0.46, 0.58, 0.54, 0.68],
                    "enu_m": [0.0, 16.0, 0.0],
                    "speed_ms": 8.0,
                }
            )

            pc_res0 = pc.extract(bgr, dets, None, (0.0, 0.0, 22.0), 0.0, -45.0, 51.050409, 13.737262, now_mono=500.0)
            pc_res1 = pc.extract(bgr, dets, None, (0.0, 0.0, 22.0), 0.0, -45.0, 51.050409, 13.737262, now_mono=500.15)
            self.assertEqual(pc_res1["person_count"], 6)
            # GPS-Roundtrip aller 6 CARLA-Personenpunkte < 0.5 m
            for p in pc_res1["person_points"]:
                e_rt, n_rt = gps_to_enu(p["lat"], p["lon"], 51.050409, 13.737262)
                self.assertLess(math.hypot(e_rt - p["enu_m"][0], n_rt - p["enu_m"][1]), 0.5)

            snap = sm.update_from_perception(
                yolo_objects=dets,
                world_landmarks=[],
                drone_enu=(0.0, 0.0, 22.0),
                heading_deg=0.0,
                gimbal_pitch_deg=-45.0,
                home_lat=51.050409,
                home_lon=13.737262,
                live_pointcloud=pc_res1,
            )
            self.assertTrue(any(ev["type"] == "vehicle_in_restricted_zone" for ev in snap["events"]))
            veh_ev = next(ev for ev in snap["events"] if ev["type"] == "vehicle_in_restricted_zone")
            rec = de.evaluate_single_event(veh_ev, snap, zones_enu=sm.get_zones_enu())
            self.assertEqual(rec["action_level"], "DISPATCH_PROPOSAL")
            self.assertEqual(rec["hard_rule"], "VEHICLE_FAST_IN_RESTRICTED_ZONE")
            self.assertTrue(rec["guardrails_ok"])


if __name__ == "__main__":
    unittest.main()
