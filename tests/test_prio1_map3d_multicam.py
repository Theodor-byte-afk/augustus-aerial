"""Unit tests for Prio 1: Multi-Camera Hub, Active PTZ Scheduler, and Ultra-Light Unified 3D JSON Map."""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera_hub import CameraConfig, MultiCameraHub
from ptz_scheduler import ActivePTZScheduler, compute_pan_tilt_zoom
from unified_map_3d import UnifiedMap3D


def test_multicam_hub_visibility_and_zoom_table():
    hub = MultiCameraHub(load_default_market_setup=True)
    cams = hub.list_cameras()
    assert len(cams) == 3
    ptz = hub.get_camera("cam_ptz1")
    assert ptz is not None
    fov_1x = ptz.effective_fov_h()
    hub.set_ptz_pose("cam_ptz1", yaw_deg=180.0, pitch_deg=-35.0, zoom_x=8.0)
    fov_8x = ptz.effective_fov_h()
    assert fov_8x < fov_1x * 0.5

    # Center of market should be visible by at least 2 cameras
    vis = hub.visibility_for_point(0.0, 2.0)
    assert len(vis) >= 2
    assert all(0.0 < q <= 1.0 for q in vis.values())


def test_unified_map_multicam_fusion_no_double_counting_and_aging():
    hub = MultiCameraHub(load_default_market_setup=True)
    umap = UnifiedMap3D(camera_hub=hub, cell_size_m=2.0, decay_tau_s=10.0)
    umap.demo_sim_enabled = False
    t0 = 1000.0

    # Two cameras observe the exact same cell (0, 1) with density ~3.0/m2
    umap.ingest_camera_observation("cam_east", {(0, 1): (3.1, 0.4, 0.2)}, now=t0)
    umap.ingest_camera_observation("cam_west", {(0, 1): (2.9, 0.2, 0.2)}, now=t0)

    snap_fresh = umap.export_lite_json(now=t0)
    cells = snap_fresh["D"]["c"]
    assert len(cells) == 1
    ix, iy, dens, _trend, vx, vy, conf_fresh, age_fresh = cells[0]
    assert (ix, iy) == (0, 1)
    # Must fuse (average weighted by quality) -> ~3.0, NEVER double-counted 6.0!
    assert 2.8 <= dens <= 3.2
    assert age_fresh == 0.0
    assert conf_fresh > 0.3

    # After 20s without update, age grows and confidence decays significantly
    snap_stale = umap.export_lite_json(now=t0 + 20.0)
    _, _, _, _, _, _, conf_stale, age_stale = snap_stale["D"]["c"][0]
    assert age_stale >= 19.9
    assert conf_stale < conf_fresh * 0.4


def test_ptz_scheduler_risk_uncertainty_age_and_manual_override():
    hub = MultiCameraHub(load_default_market_setup=True)
    sched = ActivePTZScheduler(hub, ptz_cam_id="cam_ptz1", max_revisit_s=15.0, dwell_s=3.0)

    cells = [
        {"id": "calm", "e_m": -4.0, "n_m": 0.0, "density_pm2": 0.8, "trend": 0.0, "zone_weight": 1.0, "confidence": 0.9, "age_s": 1.0},
        {"id": "hot_stale", "e_m": 15.0, "n_m": 2.0, "density_pm2": 4.2, "trend": 0.6, "zone_weight": 1.8, "confidence": 0.35, "age_s": 22.0},
    ]
    ranked = sched.score_candidates(cells)
    assert ranked[0]["cell_id"] == "hot_stale"
    assert ranked[0]["priority"] > ranked[1]["priority"] * 4.0

    t0 = time.time()
    task = sched.step(cells, now=t0)
    assert task is not None
    assert task["cell_id"] == "hot_stale"
    assert task["zoom_x"] >= 2.0

    # Manual goto overrides auto during hold_s
    man = sched.manual_goto(-6.0, -8.0, zoom_x=5.0, hold_s=15.0)
    assert man["ok"] is True
    assert man["task"]["mode"] == "manual"
    task_during_hold = sched.step(cells, now=t0 + 5.0)
    assert task_during_hold["mode"] == "manual"


def test_ultra_light_3d_json_size_delta_gzip_and_roundtrip(tmp_path: Path):
    umap = UnifiedMap3D(cell_size_m=2.0)
    umap.load_default_christmas_market_static()
    umap.step_demo_market()
    umap.step_ptz()

    full_obj = umap.export_lite_json(client_static_rev=None)
    assert "S" in full_obj and len(full_obj["S"]["b"]) >= 15
    full_bytes = json.dumps(full_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    full_gz = gzip.compress(full_bytes, compresslevel=5)

    # Delta request with matching static_rev omits static layer 'S'
    delta_obj = umap.export_lite_json(client_static_rev=full_obj["rev"])
    assert "S" not in delta_obj
    delta_bytes = json.dumps(delta_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    delta_gz = gzip.compress(delta_bytes, compresslevel=5)

    assert len(delta_bytes) < len(full_bytes)
    assert len(full_gz) < 8_000, f"Full gzipped 3D map too large: {len(full_gz)} bytes"
    assert len(delta_gz) < 4_500, f"Delta gzipped 3D map too large: {len(delta_gz)} bytes"

    # Save & reload roundtrip
    out_file = tmp_path / "map3d_lite.json"
    saved_n = umap.save_to_file(out_file)
    assert abs(saved_n - len(full_bytes)) <= 64

    umap2 = UnifiedMap3D(cell_size_m=2.0)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    res = umap2.load_lite_json(loaded)
    assert res["ok"] is True
    assert res["cells"] == full_obj["stats"]["cells"]
    assert res["points"] == full_obj["stats"]["points"]


def test_lidar_xyz_import_updates_static_rev():
    umap = UnifiedMap3D()
    rev0 = umap.export_lite_json()["rev"]
    pts = [(2.1, 3.2, 6.5), (2.4, 3.1, 4.0), (10.0, 10.0, 0.2), (-5.0, 4.0, 2.8)]
    res = umap.import_lidar_points_xyz(pts, voxel_m=2.0)
    assert res["ok"] is True
    assert res["static_rev"] == rev0 + 1
    assert res["voxel_blocks"] == 2  # ground point z=0.2 ignored; first two merge into one voxel
