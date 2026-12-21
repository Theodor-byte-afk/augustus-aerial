"""Tests für die anonyme Live-GPS-Kartierung (/api/v2/gps_map) inkl. Hilfebedürftige & Heatmap-Verteilung."""

from __future__ import annotations

from augustus.command.server import AugustusV2Runtime, create_v2_app
from augustus.contracts import Person3D, SituationSnapshot, SpatialFrame


def test_gps_map_endpoint_returns_persons_help_and_heatmap_without_images():
    rt = AugustusV2Runtime(video_path=None)
    rt._last_spatial = SpatialFrame(
        cam_id="cam_test",
        ts_wall=1000.0,
        persons=[
            Person3D(track_id=1, e_m=0.5, n_m=15.0, posture="normal", vx_ms=0.4, vy_ms=0.2),
            Person3D(track_id=2, e_m=1.0, n_m=15.2, posture="normal", vx_ms=0.1, vy_ms=0.1),
            Person3D(track_id=3, e_m=-0.8, n_m=21.4, posture="lying", vx_ms=0.0, vy_ms=0.0),
        ],
        vehicles=[],
        depth_calib_source="laser",
        laser_points_used=3,
    )
    rt._last_situation = SituationSnapshot(
        cam_id="cam_test",
        ts_wall=1000.0,
        risk_level="KRITISCH",
        person_count=3,
        max_density_pm2=0.75,
        active_alerts=[
            {
                "rule_id": "R_POSE_LYING",
                "severity": "critical",
                "what": "MED. NOTFALL: LIEGENDE PERSON (#3)",
                "where": "Sektor Mitte-Zentrum",
                "since_s": 6.0,
                "enu_m": [-0.8, 21.4],
            }
        ],
    )

    app = create_v2_app(rt)
    client = app.test_client()
    resp = client.get("/api/v2/gps_map")
    assert resp.status_code == 200
    data = resp.get_json()

    assert data["is_calibrated"] is True
    assert len(data["persons"]) == 3
    help_p = [p for p in data["persons"] if p["needs_help"]]
    assert len(help_p) == 1
    assert help_p[0]["track_id"] == 3
    assert 50.0 < help_p[0]["lat"] < 55.0
    assert 10.0 < help_p[0]["lon"] < 15.0
    assert len(data["heatmap"]) >= 2
    assert len(data["heatmap"][0]["bounds_gps"]) == 2
    assert len(data["alerts"]) == 1
    assert data["alerts"][0]["gps"] is not None
    # Datenschutz: keine Keypoints, keine Rohbilder
    raw_str = str(data)
    assert "frame_bgr" not in raw_str and "kpts" not in raw_str
