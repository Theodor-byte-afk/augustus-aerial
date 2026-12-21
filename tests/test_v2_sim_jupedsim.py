"""Tests für die JuPedSim 3D-Crowd-Simulation (GPS, Laser-Eichung, Ground Truth & 0 Fehlalarme)."""

from __future__ import annotations

from augustus.sim.crowd_sim import CrowdSim3D, enu_to_gps
from augustus.situation.engine import SituationEngine
from augustus.spatial.projector import SpatialProjector


def test_jupedsim_engpass_stau_laser_calib_and_gps():
    sim = CrowdSim3D(scenario="engpass_stau", seed=42)
    proj = SpatialProjector(cell_size_m=2.0)
    eng = SituationEngine(cell_size_m=2.0)

    last_sp = None
    last_sit = None
    last_gt = {}
    for _ in range(10):
        sf, pf, gt = sim.step(substeps=6)
        last_sp = proj.project(pf)
        last_sit = eng.evaluate(last_sp, work_bgr=sf.frame_bgr)
        last_gt = gt

    assert last_sp is not None and last_sit is not None
    assert last_sp.depth_calib_source == "laser"
    assert abs(last_sp.depth_scale - sim.TRUE_DEPTH_SCALE) < 0.15, f"Laser-Skala ungenau: {last_sp.depth_scale}"
    assert last_gt["gt_persons"] >= 100
    assert last_sit.person_count >= 80
    lat, lon = last_gt["gt_hotspot_gps"]
    assert 51.04 <= lat <= 51.06 and 13.73 <= lon <= 13.75


def test_jupedsim_normallage_zero_false_alarms():
    sim = CrowdSim3D(scenario="normallage", seed=7)
    proj = SpatialProjector(cell_size_m=2.0)
    eng = SituationEngine(cell_size_m=2.0)

    for _ in range(6):
        sf, pf, _gt = sim.step(substeps=4)
        sp = proj.project(pf)
        sit = eng.evaluate(sp, work_bgr=sf.frame_bgr)
        assert sit.risk_level == "NORMAL", f"Fehlalarm in Normallage: {sit.risk_level} ({sit.max_density_pm2}/m2)"


def test_jupedsim_gegenstrom_and_panik_run_cleanly():
    for sc in ("gegenstrom", "panik_flucht"):
        sim = CrowdSim3D(scenario=sc, seed=9)
        proj = SpatialProjector(cell_size_m=2.0)
        sf, pf, gt = sim.step(substeps=5)
        sp = proj.project(pf)
        assert gt["scenario"] == sc
        assert sp.depth_calib_source == "laser"
        assert len(sp.persons) > 30
        lat, lon = enu_to_gps(0.0, 20.0)
        assert lat > 51.0493
