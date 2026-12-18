"""Unit-Tests für Prio 2: Crowd-Physik (Homographie, Helbing, Divergenz, Heatmap) & Datenschutz-Schattenbetrieb."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from crowd_physics import CrowdPhysicsEngine, ShadowPrivacyGuard


def test_crowd_physics_detects_radial_panic_divergence_and_helbing_pressure():
    eng = CrowdPhysicsEngine()
    H, W = 360, 640
    # Frame 1: Kreis aus 36 kontrastreichen Punkten um die Bildmitte
    f1 = np.full((H, W, 3), 24, dtype=np.uint8)
    f2 = np.full((H, W, 3), 24, dtype=np.uint8)
    cx, cy = W // 2, H // 2
    for i in range(36):
        ang = (2.0 * math.pi * i) / 36.0
        r1 = 55.0 + (i % 3) * 22.0
        r2 = r1 + 16.0  # Radiale Flucht nach außen!
        p1 = (int(cx + math.cos(ang) * r1), int(cy + math.sin(ang) * r1))
        p2 = (int(cx + math.cos(ang) * r2), int(cy + math.sin(ang) * r2))
        cv2.circle(f1, p1, 7, (220, 220, 220), -1)
        cv2.circle(f2, p2, 7, (220, 220, 220), -1)

    eng.update(f1, max_density_pm2=4.2, person_count=160, now_mono=10.0)
    m = eng.update(f2, max_density_pm2=4.2, person_count=160, now_mono=10.2)
    assert m["active"] is True
    assert m["panic_divergence"] > 5.0, f"Expected radial divergence > 5.0, got {m}"
    assert m["helbing_pressure"] > 0.2, f"Expected Helbing pressure > 0.2, got {m}"
    assert m["mean_flow_px_s"] > 1.0


def test_crowd_physics_still_image_zero_false_alarms():
    eng = CrowdPhysicsEngine()
    rng = np.random.default_rng(7)
    img = rng.integers(30, 200, size=(360, 640, 3), dtype=np.uint8)
    eng.update(img, max_density_pm2=1.2, person_count=40, now_mono=1.0)
    m = eng.update(img, max_density_pm2=1.2, person_count=40, now_mono=1.5)
    assert m["crowd_state"] == "STABIL"
    assert m["panic_divergence"] == 0.0
    assert m["helbing_pressure"] == 0.0


def test_density_heatmap_overlay_modifies_frame_cleanly():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    pts = [{"u_norm": 0.4 + (i % 5) * 0.02, "v_norm": 0.4 + (i // 5) * 0.02, "state": "confirmed"} for i in range(25)]
    CrowdPhysicsEngine.draw_density_heatmap(frame, pts, alpha=0.4)
    assert int(np.count_nonzero(frame)) > 1000


def test_shadow_privacy_guard_blocks_disk_writes_and_logs_anonymous_json(tmp_path: Path):
    audit_file = tmp_path / "shadow_audit.jsonl"
    guard = ShadowPrivacyGuard(audit_path=str(audit_file), enabled=False)
    assert guard.allow_image_disk_write() is True

    st = guard.set_enabled(True)
    assert st["shadow_mode"] is True
    assert guard.allow_image_disk_write() is False
    assert guard.get_status()["blocked_disk_writes"] == 1
    assert guard.get_status()["disk_images_saved"] == 0

    logged = guard.maybe_log_anonymous_sample(
        person_count=178,
        max_density_pm2=3.6,
        physics={"helbing_pressure": 0.42, "panic_divergence": 0.0, "counter_flow_ratio": 0.0, "stop_and_go_index": 0.0, "crowd_state": "STABIL"},
        pose_counts={"normal": 18},
        interval_s=0.0,
    )
    assert logged is True
    lines = audit_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["mode"] == "shadow_anonymous_no_images"
    assert rec["person_count"] == 178
    assert "image" not in rec and "face" not in rec
