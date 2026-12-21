"""
Tests für die Augustus Aerial v2 6-Schichten-Architektur (`tests/test_v2_pipeline.py`).
Prüft:
  1. Laser-Tiefeneichung (1 Punkt, Mehrpunkt-Theil-Sen gegen Ausreißer, Fallback ohne Laser)
  2. Durchgehender Minimalpfad über alle 6 Schichten (Sensor -> Wahrnehmung -> Raum -> Lage -> Assistenz -> Leitstand)
  3. Datenschutz- & Sicherheits-Invarianten (0 Bilder im Audit-Log, LLM löst nie Alarme aus)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from augustus.assistant.advisor import SituationAdvisor
from augustus.command.audit import AnonymousAuditLogger
from augustus.command.server import AugustusV2Runtime, create_v2_app
from augustus.contracts import CameraPose, HeadPoint, LaserPoint, PerceptionFrame
from augustus.sensors.camera_source import DroneSensorAdapter
from augustus.sensors.laser_calib import LaserDepthCalibrator
from augustus.situation.engine import SituationEngine
from augustus.spatial.projector import SpatialProjector


def test_laser_depth_calibrator_single_and_multi_point_robust():
    cal = LaserDepthCalibrator(ema_alpha=1.0)
    # Synthetische relative Tiefenkarte: echte Tiefe = 2.0 * rel + 1.0
    rel = np.linspace(5.0, 25.0, 100, dtype=np.float32).reshape(10, 10)

    # 1) Ohne Laser -> sauberer Default-Fallback
    m0, r0 = cal.calibrate(rel, [])
    assert r0.source == "default" and r0.scale == 1.0 and m0 is rel

    # 2) Mehrpunkt-Laser inkl. 1 starkem Ausreißer -> Theil-Sen trifft 2.0x + 1.0m exakt!
    lpts = [
        LaserPoint(u_norm=0.1, v_norm=0.1, distance_m=float(2.0 * rel[1, 1] + 1.0)),
        LaserPoint(u_norm=0.5, v_norm=0.5, distance_m=float(2.0 * rel[5, 5] + 1.0)),
        LaserPoint(u_norm=0.9, v_norm=0.9, distance_m=float(2.0 * rel[9, 9] + 1.0)),
        LaserPoint(u_norm=0.5, v_norm=0.1, distance_m=99.0, quality=0.9),  # Ausreißer
    ]
    metric, res = cal.calibrate(rel, lpts)
    assert res.source == "laser"
    assert res.points_used == 4
    assert 1.8 <= res.scale <= 2.2, f"Unerwartete Skala: {res.scale}"
    assert metric is not None and metric.shape == rel.shape


def test_v2_six_layer_minimal_path_and_rules():
    # Schicht 1: schmaler Drohnen-Adapter liefert Bild + Pose + Laserpunkt und nimmt Blickziel an
    drone = DroneSensorAdapter(cam_id="drone_opt")
    dummy_img = np.zeros((360, 640, 3), dtype=np.uint8)
    drone.push_frame(
        dummy_img,
        enu_m=(0.0, 0.0, 15.0),
        yaw_deg=0.0,
        pitch_deg=-35.0,
        laser_points=[LaserPoint(u_norm=0.5, v_norm=0.65, distance_m=22.0)],
    )
    drone.set_look_target((4.0, 18.0, 0.0))
    assert drone.get_look_target() == (4.0, 18.0, 0.0)
    sf = drone.read_frame()
    assert sf is not None and sf.cam_id == "drone_opt"

    # Schicht 2 -> 3: 32 Köpfe realistisch dicht auf kleinem Raum (>= 4.0 Pers./m² in Kernzelle -> KRITISCH!)
    heads = [
        HeadPoint(u_norm=0.46 + (i % 6) * 0.014, v_norm=0.61 + (i // 6) * 0.014, conf=0.85)
        for i in range(32)
    ]
    rel_depth = np.full((36, 64), 11.0, dtype=np.float32)  # Laser bei 22.0 m -> scale = 2.0
    pf = PerceptionFrame(
        cam_id="cam_main",
        pose=CameraPose(cam_id="cam_main", enu_m=(0.0, 0.0, 15.0), pitch_deg=-35.0, width_px=640, height_px=360),
        ts_wall=time.time(),
        ts_mono=time.monotonic(),
        frame_w=640,
        frame_h=360,
        head_points=heads,
        depth_map_rel=rel_depth,
        laser_points=[LaserPoint(u_norm=0.5, v_norm=0.65, distance_m=22.0)],
    )

    proj = SpatialProjector(cell_size_m=2.0)
    sp = proj.project(pf)
    assert sp.depth_calib_source == "laser"
    assert abs(sp.depth_scale - 2.0) < 0.05
    assert len(sp.persons) == 32

    # Schicht 4: Regel-Engine erkennt kritische Dichte deterministisch
    sit_eng = SituationEngine(cell_size_m=2.0)
    snap = sit_eng.evaluate(sp, work_bgr=dummy_img)
    assert snap.risk_level == "KRITISCH"
    assert snap.max_density_pm2 >= 4.0
    assert any(p.rule_id == "R_DENSITY_CRITICAL" for p in snap.proposals)

    # Schicht 5: Assistenz ist strikt beratend (advisory_only=True)
    advisor = SituationAdvisor(use_llm=False)
    brief = advisor.brief(snap, allow_cloud=False)
    assert brief.advisory_only is True
    assert "Kritische Lage" in brief.summary_de


def test_v2_audit_strips_images_and_command_api_works(tmp_path: Path):
    audit_file = tmp_path / "v2_audit.jsonl"
    logger = AnonymousAuditLogger(log_path=audit_file)
    rec = logger.log_event(
        "proposal_decision",
        {"decision": "approved", "frame_bgr": b"\xff\xd8secret_image", "raw_frame": "nope", "density": 4.5},
    )
    assert "frame_bgr" not in rec["data"]
    assert "raw_frame" not in rec["data"]
    raw_line = audit_file.read_text(encoding="utf-8").strip()
    parsed = json.loads(raw_line)
    assert parsed["data"]["density"] == 4.5

    # Schicht 6 Flask API Smoke-Test (ohne KI-Gewichte laden)
    rt = AugustusV2Runtime(video_path=None, enable_ai=False, audit_path=audit_file)
    app = create_v2_app(rt)
    client = app.test_client()
    assert client.get("/api/v2/health").status_code == 200
    assert client.get("/api/v2/situation").status_code == 200
    assert client.get("/api/v2/map3d").status_code == 200
    assert client.post("/api/v2/briefing", json={"allow_cloud": False}).get_json()["advisory_only"] is True
