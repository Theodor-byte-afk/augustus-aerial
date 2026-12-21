"""Tests für die vollautomatische 3D-Umgebungsrekonstruktion live aus Video-Tiefe + Panoptic."""

from __future__ import annotations

import numpy as np

from augustus.contracts import CameraPose, PerceptionFrame
from augustus.spatial.projector import SpatialProjector


def test_video_3d_reconstruction_builds_structures_without_static_json():
    proj = SpatialProjector(enable_video_3d_recon=True, scene_recon_interval_s=5.0)
    pose = CameraPose(
        cam_id="cam_test",
        kind="fixed_calibrated",
        enu_m=(0.0, 0.0, 11.5),
        yaw_deg=0.0,
        pitch_deg=-24.0,
        fov_h_deg=72.0,
        width_px=1280,
        height_px=720,
    )

    # Synthetische metrische Tiefenkarte (15..35 m) + Panoptic-Maske mit Straße, Gebäuden links/rechts und Baum mittig
    h, w = 72, 128
    depth_m = np.linspace(38.0, 12.0, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    aerial_list = ["_ignore_", "road_paved", "building_wall", "tree_single"]
    amap = np.ones((h, w), dtype=np.uint8)  # road_paved
    amap[15:52, 2:28] = 2   # Gebäude / Buden links
    amap[15:52, 100:126] = 2  # Gebäude / Buden rechts
    amap[10:42, 56:72] = 3  # Baum in der Mitte

    pf = PerceptionFrame(
        cam_id="cam_test",
        pose=pose,
        ts_wall=1000.0,
        ts_mono=10.0,
        frame_w=1280,
        frame_h=720,
        depth_map_rel=depth_m,
        aerial_map=amap,
        aerial_list=aerial_list,
    )
    sp = proj.project(pf)
    exp = proj.map3d.export_lite_json()
    blocks = exp.get("S", {}).get("b", [])
    kinds = {b[1] for b in blocks}

    assert sp.map3d_rev > 0
    assert len(blocks) >= 2
    assert ("building" in kinds) or ("stall" in kinds)
    assert "tree" in kinds
