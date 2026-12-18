"""
Vollständige Unit- & Evaluations-Testsuite für LJ1–LJ8 (GPS-Lagekarte + TypeSafe AI Jev)
"""

from __future__ import annotations

import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict

from decision_engine import DecisionEngine
from jev_client import JevClient, JevResult
from jev_state import build_event_state
from situation_map import (
    DEFAULT_HOME_LAT,
    DEFAULT_HOME_LON,
    SituationMap,
    enu_to_gps,
    gps_to_enu,
    project_image_point_to_ground_enu,
)


class _CountingStubJev(JevClient):
    """Test-Stub für TypeSafe Jev mit steuerbarer Antwort & Aufrufzähler."""

    def __init__(self, canned: JevResult) -> None:
        super().__init__(api_key="test-key", model="jev-1.13", timeout_s=1.0)
        self.canned = canned
        self.calls = 0

    def evaluate_event_state(self, event_state: Dict[str, Any]) -> JevResult:
        self.calls += 1
        return self.canned


class TestLagekarteJevLJ1ToLJ8(unittest.TestCase):
    def test_lj2_georeferencing_accuracy_50m(self) -> None:
        """LJ2: Bei 50 m Flughöhe muss die Bodenprojektion + GPS-Rückrechnung < 2.0 m genau sein."""
        drone_enu = (10.0, -5.0, 50.0)
        heading_deg = 30.0
        gimbal_pitch_deg = -45.0
        # Bildmitte (u=0.5, v=0.5) bei -45° und 50m Höhe liegt exakt 50m in Blickrichtung (30°)!
        e_est, n_est = project_image_point_to_ground_enu(
            0.5, 0.5, drone_enu, heading_deg, gimbal_pitch_deg, target_z_m=0.0
        )
        e_true = 10.0 + 50.0 * math.sin(math.radians(30.0))
        n_true = -5.0 + 50.0 * math.cos(math.radians(30.0))
        err_enu = math.hypot(e_est - e_true, n_est - n_true)
        self.assertLess(err_enu, 0.2, f"ENU-Projektionsfehler zu groß: {err_enu:.3f}m")

        # GPS-Roundtrip prüfen
        lat, lon = enu_to_gps(e_est, n_est, DEFAULT_HOME_LAT, DEFAULT_HOME_LON)
        e_rt, n_rt = gps_to_enu(lat, lon, DEFAULT_HOME_LAT, DEFAULT_HOME_LON)
        err_gps = math.hypot(e_rt - e_true, n_rt - n_true)
        self.assertLess(err_gps, 0.5, f"GPS-Roundtrip-Fehler zu groß: {err_gps:.3f}m")

    def test_lj3_situation_map_schema_and_anonymity(self) -> None:
        """LJ3: Lagekarte enthält alle Schema-Felder, Zeitstempel je Objekt & nur anonyme Gruppen."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            sm = SituationMap(out_path=str(Path(td) / "sit.json"))
            # 4 Personen nahe beieinander + 1 Auto in Sperrzone
            objs = [
                {"id": 1, "label": "person", "enu_m": [-1.0, 20.0, 0.0], "ve_ms": 0.5, "vn_ms": 1.2, "speed_ms": 1.3},
                {"id": 2, "label": "person", "enu_m": [-0.2, 20.5, 0.0], "ve_ms": 0.4, "vn_ms": 1.1, "speed_ms": 1.2},
                {"id": 3, "label": "person", "enu_m": [-1.4, 21.0, 0.0], "ve_ms": -0.2, "vn_ms": -0.9, "speed_ms": 0.9},
                {"id": 4, "label": "person", "enu_m": [-0.5, 21.2, 0.0], "ve_ms": 0.3, "vn_ms": 1.0, "speed_ms": 1.0},
                {"id": 50, "label": "car", "enu_m": [0.0, 15.0, 0.0], "ve_ms": 0.0, "vn_ms": 8.0, "speed_ms": 8.0},
            ]
            snap = sm.update_from_perception(
                yolo_objects=objs,
                world_landmarks=[],
                drone_enu=(0.0, 0.0, 35.0),
                heading_deg=0.0,
                gimbal_pitch_deg=-50.0,
            )
            for req in ("schema", "t", "ts", "source", "alt_agl_m", "home_gps", "zones", "cells", "tracks", "events", "units"):
                self.assertIn(req, snap)
            self.assertEqual(snap["schema"], "augustus_situation_map_v1")
            self.assertTrue(len(snap["cells"]) >= 1)
            # Anonymität: keine Einzel-Personen-Klasse in tracks, nur person_group!
            for tr in snap["tracks"]:
                self.assertNotEqual(tr["cls"], "person")
                self.assertIn("t", tr)
            self.assertTrue(any(tr["cls"] == "person_group" and tr["n"] == 4 for tr in snap["tracks"]))
            # Fahrzeug in Sperrzone muss als Event auftauchen
            self.assertTrue(any(ev["type"] == "vehicle_in_restricted_zone" for ev in snap["events"]))

    def test_lj4_state_builder_token_budget_and_stale_block(self) -> None:
        """LJ4: Zustand < 1500 Tokens, Top-3 freie Einheiten sortiert, Daten > 3s blocken Jev."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            sm = SituationMap(out_path=str(Path(td) / "sit.json"))
            t0 = 1000.0
            snap = sm.update_from_perception(
                yolo_objects=[{"id": 50, "label": "car", "enu_m": [0.0, 15.0, 0.0], "speed_ms": 8.0}],
                world_landmarks=[],
                drone_enu=(0.0, 0.0, 30.0),
                heading_deg=0.0,
                gimbal_pitch_deg=-50.0,
                now_mono=t0,
            )
            ev = snap["events"][0]
            st_fresh = build_event_state(ev, snap, zones_enu=sm.get_zones_enu())
            self.assertFalse(st_fresh["is_stale"])
            self.assertLess(st_fresh["token_estimate"], 1500)
            self.assertEqual(len(st_fresh["nearest_free_units"]), 3)
            dists = [u["walking_dist_m"] for u in st_fresh["nearest_free_units"]]
            self.assertEqual(dists, sorted(dists))

            # Jetzt veraltet simulieren (+4.5 s -> > 3.0 s)
            stale_snap = sm.get_snapshot(now_mono=t0 + 4.5)
            stub = _CountingStubJev(JevResult(ok=True, alarm="sofort Kräfte entsenden", alarm_prob=0.95, dringlichkeit=0.95))
            de = DecisionEngine(jev_client=stub, mode="jev_hybrid", log_path=str(Path(td) / "dec.jsonl"))
            rec = de.evaluate_single_event(ev, stale_snap, zones_enu=sm.get_zones_enu())
            self.assertEqual(rec["action_level"], "LAGE_UNKLAR")
            self.assertEqual(stub.calls, 0, "Jev darf bei Daten > 3s NICHT aufgerufen werden!")

    def test_lj5_and_lj6_offline_fallback_hard_rule_and_second_opinion(self) -> None:
        """LJ5/LJ6: Offline-Fallback, harte Regel >20km/h Sperrzone & Zweitmeinung bei Konfidenz < 0.7."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            sm = SituationMap(out_path=str(Path(td) / "sit.json"))
            snap = sm.update_from_perception(
                yolo_objects=[{"id": 50, "label": "car", "enu_m": [0.0, 15.0, 0.0], "speed_ms": 9.0}],  # 32.4 km/h!
                world_landmarks=[],
                drone_enu=(0.0, 0.0, 30.0),
                heading_deg=0.0,
                gimbal_pitch_deg=-50.0,
            )
            ev = snap["events"][0]

            # 1) Offline-Fallback (kein Key gesetzt)
            offline_client = JevClient(api_key="", timeout_s=0.5)
            de_off = DecisionEngine(jev_client=offline_client, mode="jev_hybrid", log_path=str(Path(td) / "d1.jsonl"))
            r_off = de_off.evaluate_single_event(ev, snap, zones_enu=sm.get_zones_enu())
            self.assertTrue(r_off["jev_offline"])
            self.assertEqual(r_off["action_level"], "DISPATCH_PROPOSAL")
            self.assertEqual(r_off["hard_rule"], "VEHICLE_FAST_IN_RESTRICTED_ZONE")

            # 2) Harte Regel überstimmt sogar ein fälschlich "nein" sagendes Jev!
            wrong_jev = _CountingStubJev(JevResult(ok=True, alarm="nein", alarm_prob=0.9, lage="normal", dringlichkeit=0.1, confidence=0.9))
            de_hard = DecisionEngine(jev_client=wrong_jev, mode="jev_hybrid", log_path=str(Path(td) / "d2.jsonl"))
            r_hard = de_hard.evaluate_single_event(ev, snap, zones_enu=sm.get_zones_enu())
            self.assertEqual(r_hard["action_level"], "DISPATCH_PROPOSAL")
            self.assertEqual(r_hard["alarm"], "sofort Kräfte entsenden")
            self.assertEqual(r_hard["hard_rule"], "VEHICLE_FAST_IN_RESTRICTED_ZONE")

            # 3) Niedrige Jev-Konfidenz (< 0.7) bei "sofort Kräfte entsenden" -> Zweitmeinung!
            low_conf_jev = _CountingStubJev(
                JevResult(ok=True, alarm="sofort Kräfte entsenden", alarm_prob=0.80, lage="Gerangel", einheit="sec_2", dringlichkeit=0.85, confidence=0.62)
            )
            crowd_ev = {
                "id": "ev_crowd_1",
                "cell": "c_0_4",
                "type": "crowd_surge",
                "lat": DEFAULT_HOME_LAT,
                "lon": DEFAULT_HOME_LON,
                "enu_m": [0.0, 20.0],
                "since_s": 8.0,
                "metrics": {"density_pm2": 4.2, "density_trend": 0.6},
                "t": snap["t"],
            }
            de_low = DecisionEngine(jev_client=low_conf_jev, mode="jev_hybrid", log_path=str(Path(td) / "d3.jsonl"))
            r_low = de_low.evaluate_single_event(crowd_ev, snap, zones_enu=sm.get_zones_enu())
            self.assertTrue(r_low["needs_second_opinion"])
            self.assertTrue(r_low["requires_human_confirm"])

    def test_lj7_and_lj8_five_scenarios_audit_and_human_confirm(self) -> None:
        """LJ7/LJ8: Alle 5 Soll-Szenarien (Stau, Gegenstrom, Fahrzeug, Gruppe, Normallage) + Audit-Log."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            log_p = Path(td) / "decisions.jsonl"
            sm = SituationMap(out_path=str(Path(td) / "sit.json"))
            snap = sm.update_from_perception(
                yolo_objects=[],
                world_landmarks=[],
                drone_enu=(0.0, 0.0, 30.0),
                heading_deg=0.0,
                gimbal_pitch_deg=-50.0,
            )
            de = DecisionEngine(mode="rules_only", log_path=str(log_p))

            scenarios = [
                # (Name, Event, erwartetes action_level)
                ("Stau am Ausgang", {"id": "s1", "cell": "c_0_4", "type": "crowd_surge", "lat": DEFAULT_HOME_LAT, "lon": DEFAULT_HOME_LON, "enu_m": [2.0, 20.0], "since_s": 9.0, "metrics": {"density_pm2": 4.5, "density_trend": 0.8}, "t": snap["t"]}, "DISPATCH_PROPOSAL"),
                ("Gegenstrom", {"id": "s2", "cell": "c_0_4", "type": "counter_flow", "lat": DEFAULT_HOME_LAT, "lon": DEFAULT_HOME_LON, "enu_m": [-1.0, 20.0], "since_s": 6.0, "metrics": {"counter_flow_ratio": 0.45, "density_pm2": 1.1}, "t": snap["t"]}, "DISPATCH_PROPOSAL"),
                ("Fahrzeug auf Marktgelände", {"id": "s3", "cell": "c_0_3", "type": "vehicle_in_restricted_zone", "lat": DEFAULT_HOME_LAT, "lon": DEFAULT_HOME_LON, "enu_m": [0.0, 15.0], "since_s": 2.0, "metrics": {"vehicle_speed_kmh": 36.0}, "t": snap["t"]}, "DISPATCH_PROPOSAL"),
                ("Gruppe Richtung Absperrung", {"id": "s4", "cell": "c_1_4", "type": "outside_geofence_group", "lat": DEFAULT_HOME_LAT, "lon": DEFAULT_HOME_LON, "enu_m": [5.0, 21.0], "since_s": 5.0, "metrics": {"group_size": 6}, "t": snap["t"]}, "DISPATCH_PROPOSAL"),
                ("Ruhige Normallage", {"id": "s5", "cell": "c_0_2", "type": "normal", "lat": DEFAULT_HOME_LAT, "lon": DEFAULT_HOME_LON, "enu_m": [0.0, 10.0], "since_s": 1.0, "metrics": {"density_pm2": 0.2}, "t": snap["t"]}, "NONE"),
            ]
            recs = []
            for name, ev, expected_lvl in scenarios:
                r = de.evaluate_single_event(ev, snap, zones_enu=sm.get_zones_enu())
                self.assertEqual(r["action_level"], expected_lvl, f"Szenario '{name}' falsch bewertet: {r['action_level']}")
                recs.append(r)

            # Mensch bestätigt 1. Vorschlag (Stau) -> Einheit wird auf dispatched gesetzt; verwirft 4. Vorschlag
            ok_c = de.resolve_proposal(recs[0]["decision_id"], "confirmed", situation_map=sm)
            self.assertTrue(ok_c["ok"])
            dispatched_id = recs[0]["einheit"]
            u_after = {u["id"]: u["status"] for u in sm.get_snapshot()["units"]}
            self.assertEqual(u_after[dispatched_id], "dispatched")

            ok_r = de.resolve_proposal(recs[3]["decision_id"], "rejected", situation_map=sm)
            self.assertTrue(ok_r["ok"])

            # Audit-Log & Metriken prüfen
            self.assertTrue(log_p.exists())
            metrics = de.compute_audit_metrics()
            self.assertEqual(metrics["total_evaluations"], 5)
            self.assertEqual(metrics["proposals"], 4)
            self.assertEqual(metrics["confirmed"], 1)
            self.assertEqual(metrics["rejected"], 1)
            self.assertEqual(metrics["pending"], 2)

    def test_corridor_rescue_width_osm_and_pointcloud(self) -> None:
        """Punkt 3: Freie Rettungsgassenbreite aus 3D-PointCloud + OSM-Prior (DIN 14090 = 3.5 m)."""
        from osm_prior import OSMPrior

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            osm = OSMPrior(cache_dir=td)
            osm.set_sim_level("AirSimNH")
            osm.features = osm._build_airsim_nh_prior()
            osm.loaded_home = (DEFAULT_HOME_LAT, DEFAULT_HOME_LON)
            osm.source = "airsim_nh_polygon_geojson"

            sm = SituationMap(out_path=str(Path(td) / "sit.json"), osm_prior=osm)
            # Personen stehen quer über die Engstelle (e = -4.0 .. +2.0 bei n = 20.0) -> keine 3.5m Gasse mehr!
            blocked_persons = [
                {"id": 10 + i, "label": "person", "enu_m": [-4.0 + i * 1.2, 20.0, 0.0], "ve_ms": 0.0, "vn_ms": 0.1, "speed_ms": 0.1}
                for i in range(6)
            ]
            # Zustrom von Süden (n = 12.0, vn = +1.2 m/s)
            blocked_persons.append(
                {"id": 30, "label": "person", "enu_m": [-1.0, 12.0, 0.0], "ve_ms": 0.0, "vn_ms": 1.2, "speed_ms": 1.2}
            )
            snap = sm.update_from_perception(
                yolo_objects=blocked_persons,
                world_landmarks=[],
                drone_enu=(0.0, 0.0, 30.0),
                heading_deg=0.0,
                gimbal_pitch_deg=-55.0,
            )
            corr = next(c for c in snap["corridors"] if c["zone_id"] == "engstelle_mitte")
            self.assertTrue(corr["corridor_blocked"])
            self.assertLess(corr["free_corridor_width_m"], 3.5)
            self.assertEqual(corr["osm_required_rescue_width_m"], 3.5)
            self.assertGreater(corr["inflow_speed_mps"], 0.5)
            self.assertTrue(len(corr["osm_alternatives"]) >= 1)
            self.assertTrue(any(ev["type"] == "rescue_lane_blocked" for ev in snap["events"]))

            # State Builder transportiert Rettungsgassen- & OSM-Werte kompakt (< 1500 Tokens)
            rl_ev = next(ev for ev in snap["events"] if ev["type"] == "rescue_lane_blocked")
            st = build_event_state(rl_ev, snap, zones_enu=sm.get_zones_enu())
            self.assertTrue(st["metrics"]["corridor_blocked"])
            self.assertLess(st["metrics"]["free_corridor_width_m"], 3.5)
            self.assertLess(st["token_estimate"], 1500)

    def test_jev114_systemone_payload_and_response_parser(self) -> None:
        """Punkt 1: Jev 1.14 /v1/systemone Payload (noul, score, choice, kein Bild-Upload) & Parser."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            sm = SituationMap(out_path=str(Path(td) / "sit.json"))
            snap = sm.update_from_perception(
                yolo_objects=[],
                world_landmarks=[],
                drone_enu=(0.0, 0.0, 30.0),
                heading_deg=0.0,
                gimbal_pitch_deg=-55.0,
            )
            ev = {
                "id": "ev_test_114",
                "cell": "c_0_4",
                "type": "crowd_surge",
                "lat": DEFAULT_HOME_LAT,
                "lon": DEFAULT_HOME_LON,
                "enu_m": [0.0, 20.0],
                "since_s": 7.0,
                "metrics": {"density_pm2": 4.1, "flow_mps": 0.18, "inflow_speed_mps": 1.25, "free_corridor_width_m": 1.4, "osm_required_rescue_width_m": 3.5, "corridor_blocked": True},
                "t": snap["t"],
            }
            st = build_event_state(ev, snap, zones_enu=sm.get_zones_enu())
            client = JevClient(api_key="test-key", model="jev-1.14.0", timeout_s=1.0)
            payload = client.build_systemone_payload(st, image_b64="FAKE_IMG")
            self.assertEqual(payload["model"], "jev-1.14.0")
            # Datenschutz: standardmäßig KEIN Bild-Upload und kein box-Primitive!
            self.assertNotIn("image_b64", payload["state"])
            self.assertNotIn("hotspot_box", payload["questions"])
            self.assertEqual(payload["questions"]["is_bottleneck_critical"]["type"], "noul")
            self.assertEqual(payload["questions"]["is_rescue_lane_blocked"]["type"], "noul")
            self.assertEqual(payload["questions"]["risk_level"]["type"], "score")
            self.assertEqual(payload["questions"]["next_action"]["type"], "choice")

            # Jev 1.14 SystemOne-Antwort parsen
            raw_resp = {
                "results": {
                    "is_bottleneck_critical": {"probability": 0.91, "confidence": 0.88},
                    "is_rescue_lane_blocked": {"probability": 0.95, "confidence": 0.92},
                    "is_vehicle_threat": {"probability": 0.02, "confidence": 0.98},
                    "risk_level": {"score": 4.6, "confidence": 0.86},
                    "next_action": {"value": "WAKE_DEEPSEEK_PLANNER", "probability": 0.90, "confidence": 0.85},
                    "alarm": {"value": "sofort Kräfte entsenden", "probability": 0.92, "confidence": 0.87},
                    "lage": {"value": "Rettungsgasse blockiert", "probability": 0.89, "confidence": 0.86},
                    "einheit": {"value": "sec_2", "probability": 0.84, "confidence": 0.84},
                }
            }
            parsed = client._parse_json_response(raw_resp, latency_ms=145.0)
            self.assertTrue(parsed.ok)
            self.assertEqual(parsed.next_action, "WAKE_DEEPSEEK_PLANNER")
            self.assertAlmostEqual(parsed.risk_level, 4.6, places=2)
            self.assertAlmostEqual(parsed.dringlichkeit, 0.9, places=2)
            self.assertAlmostEqual(parsed.noul["is_rescue_lane_blocked"], 0.95, places=2)
            self.assertEqual(parsed.einheit, "sec_2")

    def test_confidence_routing_wakes_deepseek_and_attaches_assessment(self) -> None:
        """Punkt 2: Routing by Confidence weckt DeepSeek System-2 und hängt geprüfte Bewertung an."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            sm = SituationMap(out_path=str(Path(td) / "sit.json"))
            snap = sm.update_from_perception(
                yolo_objects=[],
                world_landmarks=[],
                drone_enu=(0.0, 0.0, 30.0),
                heading_deg=0.0,
                gimbal_pitch_deg=-55.0,
            )
            woken = []
            stub_jev = _CountingStubJev(
                JevResult(
                    ok=True,
                    model="jev-1.14.0",
                    alarm="Einsatzleitung informieren",
                    alarm_prob=0.84,
                    lage="Rettungsgasse blockiert",
                    einheit="sec_2",
                    dringlichkeit=0.82,
                    risk_level=4.3,
                    next_action="WAKE_DEEPSEEK_PLANNER",
                    noul={"is_bottleneck_critical": 0.82, "is_rescue_lane_blocked": 0.93, "is_vehicle_threat": 0.02},
                    confidence=0.64,
                )
            )
            de = DecisionEngine(
                jev_client=stub_jev,
                mode="jev_hybrid",
                log_path=str(Path(td) / "dec_s2.jsonl"),
                on_wake_system2=lambda r: woken.append(r),
            )
            ev = {
                "id": "ev_rl_1",
                "cell": "c_0_4",
                "type": "rescue_lane_blocked",
                "lat": DEFAULT_HOME_LAT,
                "lon": DEFAULT_HOME_LON,
                "enu_m": [0.0, 20.0],
                "since_s": 5.0,
                "metrics": {"free_corridor_width_m": 1.6, "osm_required_rescue_width_m": 3.5, "corridor_blocked": True},
                "t": snap["t"],
            }
            rec = de.evaluate_single_event(ev, snap, zones_enu=sm.get_zones_enu())
            self.assertTrue(rec["wake_system2"])
            self.assertTrue(rec["guardrails_ok"])
            self.assertEqual(len(woken), 1)
            self.assertEqual(rec["system2_status"], "queued")

            # System-2-Bewertung von DeepSeek anhängen & Guardrails re-validieren
            att = de.attach_system2_assessment(
                rec["decision_id"],
                "OSM-Ausweichkorridor NH_East_Escape_Corridor (6.5 m) 11 m östlich frei; sec_2 entsenden empfohlen.",
                ok=True,
                latency_ms=820.0,
            )
            self.assertTrue(att["ok"])
            self.assertEqual(att["decision"]["system2_status"], "completed")
            self.assertTrue(att["decision"]["guardrails_ok"])
            self.assertIn("NH_East_Escape_Corridor", att["decision"]["system2_assessment"])

    def test_2d_rgb_kalman_pointcloud_v3_exclusions_and_persistence(self) -> None:
        """2D-RGB PointCloud v3: keine Punkte auf LKW-Dach, kein Kegel-Rauschen, kein Fahrrad-Duplikat, feste Kalman-IDs."""
        import numpy as np
        from live_pointcloud import LivePersonPointCloudExtractor

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            pc = LivePersonPointCloudExtractor(out_path=str(Path(td) / "pc.json"))
            bgr = np.full((360, 640, 3), 120, dtype=np.uint8)
            dets_t0 = [
                # Echte Person 1 (links)
                {"id": 1, "label": "person", "conf": 0.85, "bbox_norm": [0.30, 0.40, 0.34, 0.56]},
                # Fahrrad direkt auf derselben Person -> darf KEINEN 2. Punkt erzeugen!
                {"id": 2, "label": "bicycle", "conf": 0.80, "bbox_norm": [0.30, 0.46, 0.34, 0.57]},
                # Echte Person 2 (rechts)
                {"id": 3, "label": "person", "conf": 0.82, "bbox_norm": [0.55, 0.42, 0.59, 0.58]},
                # LKW rechts unten + fälschliche Person auf LKW-Dach -> MUSS blockiert werden!
                {"id": 10, "label": "truck", "conf": 0.90, "bbox_norm": [0.65, 0.50, 0.85, 0.85]},
                {"id": 11, "label": "person", "conf": 0.70, "bbox_norm": [0.72, 0.54, 0.76, 0.66]},
                # Niedrig-Konfidenz-Kegel -> MUSS blockiert werden!
                {"id": 12, "label": "person", "conf": 0.19, "bbox_norm": [0.45, 0.60, 0.47, 0.66]},
            ]
            r0 = pc.extract(bgr, dets_t0, None, (0.0, 0.0, 18.0), 0.0, -42.0, DEFAULT_HOME_LAT, DEFAULT_HOME_LON, now_mono=100.0)
            self.assertEqual(r0["person_count"], 2, f"Erwartet exakt 2 echte Personen, erhalten: {r0['person_points']}")
            ids_t0 = {p["pt_id"] for p in r0["person_points"]}

            # 2 Frames später: beide Personen leicht verschoben -> exakt dieselben 2 persistenten IDs!
            dets_t1 = [
                {"id": 1, "label": "person", "conf": 0.86, "bbox_norm": [0.305, 0.39, 0.345, 0.55]},
                {"id": 3, "label": "person", "conf": 0.84, "bbox_norm": [0.555, 0.41, 0.595, 0.57]},
                {"id": 10, "label": "truck", "conf": 0.90, "bbox_norm": [0.65, 0.50, 0.85, 0.85]},
                {"id": 11, "label": "person", "conf": 0.70, "bbox_norm": [0.72, 0.54, 0.76, 0.66]},
            ]
            r1 = pc.extract(bgr, dets_t1, None, (0.0, 0.0, 18.0), 0.0, -42.0, DEFAULT_HOME_LAT, DEFAULT_HOME_LON, now_mono=100.15)
            ids_t1 = {p["pt_id"] for p in r1["person_points"]}
            self.assertEqual(ids_t0, ids_t1, "Persistente Kalman-IDs müssen exakt stabil bleiben!")
            self.assertEqual(r1["schema"], "augustus_live_pointcloud_v3_rgb_kalman")


if __name__ == "__main__":
    unittest.main()
