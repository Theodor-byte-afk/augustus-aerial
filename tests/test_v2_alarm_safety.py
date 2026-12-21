"""
Regressionstests für alle 6 nachgewiesenen Alarmlogik-Fehler & Sicherheits-Fixes
================================================================================
Prüft exakt die Befunde aus der Softwareanalyse vom 21.12.2026:
  - Fehler 1: Verworfene Ereignisse kehren nach Sperrzeit ODER Eskalation wieder zurück.
  - Fehler 2: Offene (`pending`) Vorschläge werden auch bei > 20 Einträgen NIE gelöscht.
  - Fehler 3: Turbulenz, Fluchtbewegung, Liegende & Dichte nutzen koordinatenfreie, stabile Schlüssel.
  - Fehler 4: Ohne Eichung (`default`) setzt Dichte höchstens `ERHOEHT` (nie `KRITISCH`).
  - Fehler 5: Fahrzeugzone kommt aus `SiteConfig` (Polygon); fahrendes Auto ohne Menschen -> nie KRITISCH „Richtung Menge“.
  - Fehler 6: `Seit`-Zähler hält 1-Frame-Aussetzer dank 4-s-Hysterese stabil.
  - Sicherheit: `/api/v2/video/select` blockt Pfad-Traversal (`/etc/passwd`, `../../.env`) mit 403.
  - Kalibrierung: Vermessene feste Kamera liefert `ground_plane` statt `default`.
"""

from __future__ import annotations

from pathlib import Path

from augustus.command.server import AugustusV2Runtime, create_v2_app
from augustus.contracts import AlertProposal, CameraPose, PerceptionFrame, Person3D, SpatialFrame
from augustus.situation.engine import SituationEngine
from augustus.spatial.projector import SpatialProjector
from augustus.spatial.site_config import SiteConfig, ZonePolygon


def test_fehler1_dismissed_returns_after_cooldown_or_escalation(tmp_path: Path):
    rt = AugustusV2Runtime(video_path=None, enable_ai=False, audit_path=tmp_path / "audit.jsonl")
    rt.dismiss_cooldown_s = 600.0
    p1 = AlertProposal(
        proposal_id="R_DENSITY_CRITICAL:Sektor_Mitte-Zentrum",
        event_key="R_DENSITY_CRITICAL:Sektor_Mitte-Zentrum",
        rule_id="R_DENSITY_CRITICAL",
        severity="critical",
        title="Kritische Personendichte",
        reason="4.2 Pers./m²",
        metrics={"max_density_pm2": 4.2},
        ts_wall=1000.0,
    )
    rt._merge_proposal_locked(p1)
    rt.decide_proposal(p1.event_key, "dismissed")
    assert rt._proposals[p1.event_key].status == "dismissed"

    # Kurz danach gleicher Wert -> bleibt dismissed
    p2 = AlertProposal(
        proposal_id=p1.event_key,
        event_key=p1.event_key,
        rule_id="R_DENSITY_CRITICAL",
        severity="critical",
        title="Kritische Personendichte",
        reason="4.3 Pers./m²",
        metrics={"max_density_pm2": 4.3},
        ts_wall=1030.0,
    )
    rt._merge_proposal_locked(p2)
    assert rt._proposals[p1.event_key].status == "dismissed"

    # Deutliche Eskalation (+30% Dichte: 4.2 -> 5.8) -> sofort wieder pending!
    p3 = AlertProposal(
        proposal_id=p1.event_key,
        event_key=p1.event_key,
        rule_id="R_DENSITY_CRITICAL",
        severity="critical",
        title="Kritische Personendichte",
        reason="5.8 Pers./m²",
        metrics={"max_density_pm2": 5.8},
        ts_wall=1060.0,
    )
    rt._merge_proposal_locked(p3)
    assert rt._proposals[p1.event_key].status == "pending"

    # Erneut verwerfen -> nach Ablauf der Sperrzeit (600 s) wieder pending!
    rt.decide_proposal(p1.event_key, "dismissed")
    p4 = AlertProposal(
        proposal_id=p1.event_key,
        event_key=p1.event_key,
        rule_id="R_DENSITY_CRITICAL",
        severity="critical",
        title="Kritische Personendichte",
        reason="5.8 Pers./m²",
        metrics={"max_density_pm2": 5.8},
        ts_wall=1700.0,
    )
    rt._merge_proposal_locked(p4)
    assert rt._proposals[p1.event_key].status == "pending"


def test_fehler2_pending_proposals_never_deleted_over_limit(tmp_path: Path):
    rt = AugustusV2Runtime(video_path=None, enable_ai=False, audit_path=tmp_path / "audit.jsonl")
    crit_key = "R_VEHICLE_MOVING_CROWD:fussgaengerzone_altmarkt"
    rt._merge_proposal_locked(
        AlertProposal(
            proposal_id=crit_key,
            event_key=crit_key,
            rule_id="R_VEHICLE_MOVING_CROWD",
            severity="critical",
            title="FAHRENDES Fahrzeug Richtung Menge",
            reason="Test",
            ts_wall=100.0,
        )
    )
    # 25 weitere offene Vorschläge einspeisen -> der erste offene kritische Alarm darf NIEMALS gelöscht werden!
    for i in range(25):
        k = f"R_TEST_{i}:Sektor_Nord-Ost"
        rt._merge_proposal_locked(
            AlertProposal(proposal_id=k, event_key=k, rule_id=f"R_TEST_{i}", severity="warn", title=f"T{i}", reason="x", ts_wall=101.0 + i)
        )
    assert crit_key in rt._proposals
    assert rt._proposals[crit_key].status == "pending"


def test_fehler3_and_fehler6_stable_keys_and_hysteresis():
    eng = SituationEngine(cell_size_m=2.0)
    # 20 Personen bei (1.0, 16.0) und 1m daneben (1.8, 16.8) -> gleicher Sektor-Schlüssel!
    sf1 = SpatialFrame(
        cam_id="c",
        ts_wall=100.0,
        persons=[Person3D(track_id=i, e_m=1.0, n_m=16.0) for i in range(20)],
        depth_calib_source="laser",
    )
    s1 = eng.evaluate(sf1, pose_counts={"lying": 1})
    keys1 = {p.event_key for p in s1.proposals}
    assert "R_DENSITY_CRITICAL:Sektor_Mitte-Zentrum" in keys1
    assert "R_POSE_LYING:Sektor_Mitte-Zentrum" in keys1

    # 1-Frame-Aussetzer (2s später, < 4s Hysterese): 0 Personen
    sf_gap = SpatialFrame(cam_id="c", ts_wall=102.0, persons=[], depth_calib_source="laser")
    eng.evaluate(sf_gap)

    # 1m weiter gewandert, 3s später (insgesamt 5s seit t=100) -> gleicher Key & Seit-Zähler bleibt >= 5.0s!
    sf2 = SpatialFrame(
        cam_id="c",
        ts_wall=105.0,
        persons=[Person3D(track_id=i, e_m=1.8, n_m=16.8) for i in range(20)],
        depth_calib_source="laser",
    )
    s2 = eng.evaluate(sf2, pose_counts={"lying": 1})
    p_dens = [p for p in s2.proposals if p.rule_id == "R_DENSITY_CRITICAL"][0]
    assert p_dens.event_key == "R_DENSITY_CRITICAL:Sektor_Mitte-Zentrum"
    assert p_dens.metrics["since_s"] >= 5.0


def test_fehler4_uncalibrated_density_never_critical():
    eng = SituationEngine(cell_size_m=2.0)
    sf = SpatialFrame(
        cam_id="c",
        ts_wall=100.0,
        persons=[Person3D(track_id=i, e_m=1.0, n_m=16.0) for i in range(20)],
        depth_calib_source="default",
    )
    snap = eng.evaluate(sf)
    assert snap.is_calibrated is False
    assert snap.risk_level == "ERHOEHT"
    assert all(p.severity != "critical" for p in snap.proposals)


def test_fehler5_site_polygon_and_no_false_moving_crowd_without_people():
    # Einsatzort ohne Fußgängerzone bei (5, 20): Auto dort ohne Menschen -> KEIN Alarm!
    empty_site = SiteConfig(site_id="custom", pedestrian_zones=[ZonePolygon("z1", "Platz", [(50.0, 50.0), (60.0, 50.0), (60.0, 60.0), (50.0, 60.0)])])
    eng_empty = SituationEngine(cell_size_m=2.0, site_config=empty_site)
    sf_no_p = SpatialFrame(
        cam_id="c",
        ts_wall=100.0,
        persons=[],
        vehicles=[{"track_id": "V1", "cls": "car", "enu_m": [5.0, 20.0], "speed_ms": 5.0, "is_moving": True}],
        depth_calib_source="laser",
    )
    snap0 = eng_empty.evaluate(sf_no_p)
    assert snap0.risk_level == "NORMAL"
    assert len(snap0.proposals) == 0

    # Fahrendes Auto in konfigurierter Zone, aber 0 Menschen -> höchstens warn, NIE KRITISCH „Richtung Menge“!
    eng_def = SituationEngine(cell_size_m=2.0)
    snap1 = eng_def.evaluate(sf_no_p)
    assert snap1.risk_level == "ERHOEHT"
    assert all(p.rule_id != "R_VEHICLE_MOVING_CROWD" for p in snap1.proposals)


def test_video_select_blocks_path_traversal(tmp_path: Path):
    rt = AugustusV2Runtime(video_path=None, enable_ai=False, audit_path=tmp_path / "audit.jsonl")
    app = create_v2_app(rt)
    client = app.test_client()
    r1 = client.post("/api/v2/video/select", json={"video_path": "/etc/passwd"})
    assert r1.status_code == 403
    r2 = client.post("/api/v2/video/select", json={"video_path": "../../.env"})
    assert r2.status_code == 403


def test_ground_plane_calibration_for_surveyed_camera():
    proj = SpatialProjector()
    pf = PerceptionFrame(
        cam_id="cam_fixed",
        pose=CameraPose(cam_id="cam_fixed", kind="fixed_calibrated", enu_m=(0.0, 0.0, 14.0), pitch_deg=-30.0),
        ts_wall=100.0,
        ts_mono=10.0,
        frame_w=1280,
        frame_h=720,
    )
    sp = proj.project(pf)
    assert sp.depth_calib_source == "ground_plane"


def test_three_point_laser_ground_plane_recovers_wrong_camera_height():
    from augustus.contracts import HeadPoint, LaserPoint
    from camera_model import CameraModel

    # Wahre Kamera auf 16.0m Höhe; wir messen 3 echte Laserpunkte auf dem Boden (z=0)
    true_cam = CameraModel(width_px=1280, height_px=720, height_m=16.0, pitch_deg=-32.0, fov_h_deg=72.0, yaw_deg=0.0)
    lpts = []
    for u, v in ((0.50, 0.78), (0.43, 0.44), (0.57, 0.44)):
        g = true_cam.point_to_ground(u * 1280, v * 720, 0.0, 120.0)
        assert g is not None
        d = (g[0] ** 2 + g[1] ** 2 + 16.0 ** 2) ** 0.5
        lpts.append(LaserPoint(u_norm=u, v_norm=v, distance_m=d, quality=1.0))

    # Projektion mit 4m FALSCHER Kamerahöhe (12.0m), aber den 3 echten Laserpunkten!
    proj = SpatialProjector()
    pf = PerceptionFrame(
        cam_id="cam_lrf",
        pose=CameraPose(cam_id="cam_lrf", kind="video_file", enu_m=(0.0, 0.0, 12.0), pitch_deg=-32.0, fov_h_deg=72.0),
        ts_wall=100.0,
        ts_mono=10.0,
        frame_w=1280,
        frame_h=720,
        head_points=[HeadPoint(u_norm=0.50, v_norm=0.56, conf=0.9)],
        laser_points=lpts,
    )
    sp = proj.project(pf)
    assert sp.depth_calib_source == "laser"
    assert sp.laser_points_used == 3
    g_true = true_cam.point_to_ground(0.50 * 1280, 0.56 * 720, 1.60, 120.0)
    assert abs(sp.persons[0].e_m - g_true[0]) < 0.25
    assert abs(sp.persons[0].n_m - g_true[1]) < 0.25
