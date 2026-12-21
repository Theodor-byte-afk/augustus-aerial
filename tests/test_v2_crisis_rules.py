"""Regressionstests für Krisenregeln: Fluchtwelle (R_PANIC_DIVERGENCE), Tumult (R_POSE_SCUFFLE) & Geister-Fahrzeug-Guard."""

from __future__ import annotations

from augustus.contracts import Person3D, SpatialFrame
from augustus.situation.engine import SituationEngine
from augustus.spatial.projector import SpatialProjector


def _sf(ts: float, persons: list[Person3D]) -> SpatialFrame:
    return SpatialFrame(
        cam_id="cam_test",
        ts_wall=ts,
        persons=persons,
        vehicles=[],
        depth_calib_source="laser",
        laser_points_used=3,
    )


def test_sprint_wave_triggers_panic_divergence_and_calm_walk_does_not():
    eng = SituationEngine()
    # Ruhiges Gehen (0.7 m/s) -> kein Panik-Alarm
    calm = [Person3D(track_id=i + 1, e_m=float(i - 5), n_m=18.0, vx_ms=0.6, vy_ms=0.3) for i in range(12)]
    for t in (1000.0, 1000.5, 1001.0):
        snap = eng.evaluate(_sf(t, calm))
        assert not any(p.rule_id == "R_PANIC_DIVERGENCE" for p in snap.proposals)

    # Akute Fluchtwelle (>= 8 Personen rennen >= 2.0 m/s bei Dichte >= 1.0/m2) -> Alarm nach 2 Ticks
    sprinting = [Person3D(track_id=i + 1, e_m=float(i % 2) * 0.5, n_m=18.0 + float(i // 5) * 0.5, vx_ms=2.4 if i % 2 == 0 else -2.3, vy_ms=1.0) for i in range(10)]
    snap1 = eng.evaluate(_sf(1002.0, sprinting))
    assert not any(p.rule_id == "R_PANIC_DIVERGENCE" for p in snap1.proposals)
    snap2 = eng.evaluate(_sf(1002.5, sprinting))
    pan = [p for p in snap2.proposals if p.rule_id == "R_PANIC_DIVERGENCE"]
    assert len(pan) == 1
    assert pan[0].severity == "critical"


def test_opposing_fast_cluster_triggers_tumult_scuffle():
    eng = SituationEngine()
    # 3 Personen in derselben 4x4m-Zelle mit hoher gegenläufiger Geschwindigkeit
    tumult = [
        Person3D(track_id=1, e_m=1.0, n_m=16.0, vx_ms=2.2, vy_ms=0.2),
        Person3D(track_id=2, e_m=2.0, n_m=16.5, vx_ms=-2.1, vy_ms=-0.1),
        Person3D(track_id=3, e_m=1.5, n_m=17.0, vx_ms=0.3, vy_ms=2.0),
    ]
    eng.evaluate(_sf(2000.0, tumult))
    snap = eng.evaluate(_sf(2000.5, tumult))
    sc = [p for p in snap.proposals if p.rule_id == "R_POSE_SCUFFLE"]
    assert len(sc) == 1
    assert "Tumult" in sc[0].title


def test_standing_low_conf_ghost_vehicle_filtered_out():
    proj = SpatialProjector()
    raw = [{"bbox": (0.70, 0.55, 0.85, 0.72), "enu": (6.0, 14.0), "cls": "car", "conf": 0.55}]
    # Stehendes Geister-Fahrzeug (conf=0.55 < 0.62) über 3 Ticks -> wird rausgefiltert!
    for t in (10.0, 10.5, 11.0):
        vehs = proj._update_vehicle_tracks(raw, t, [])
        assert vehs == []

    # Echtes stehendes Fahrzeug (conf=0.72 >= 0.62, >= 2 Hits) -> bleibt drin!
    raw_real = [{"bbox": (0.70, 0.55, 0.85, 0.72), "enu": (6.0, 14.0), "cls": "car", "conf": 0.72}]
    proj2 = SpatialProjector()
    proj2._update_vehicle_tracks(raw_real, 20.0, [])
    vehs2 = proj2._update_vehicle_tracks(raw_real, 20.5, [])
    assert len(vehs2) == 1
    assert vehs2[0]["conf"] == 0.72
