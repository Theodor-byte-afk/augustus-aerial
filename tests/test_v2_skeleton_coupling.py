"""
Tests für optionale 1:1 Punkt-Skelett-Kopplung (`tests/test_v2_skeleton_coupling.py`)
=====================================================================================
Prüft alle Anforderungen des überarbeiteten Plans:
  1. Punkt ohne Skelett -> 1 Track, has_skeleton=False (NICHT 0).
  2. Skelett ohne Punkt: niedrige Konfidenz -> 0; hohe Konfidenz -> 1 Track.
  3. Gekoppeltes Paar über 10 bewegte Frames -> stabile ID, has_skeleton=True (+ 2s Cleanup).
  4. Personenzahl mit Skelett-Modus AN >= Personenzahl mit Skelett-Modus AUS (kein Verlust).
  5. Liegende Person -> z=0.30m, R_POSE_LYING erst nach 5s, genau 1 Vorschlag am Track-Ort.
  6. Person3D.to_dict() enthält KEINE Keypoints.
"""

from __future__ import annotations

from augustus.contracts import CameraPose, HeadPoint, PerceptionFrame
from augustus.situation.engine import SituationEngine
from augustus.spatial.projector import SpatialProjector


def _make_skel(u: float, v: float, conf: float = 0.80, posture: str = "normal") -> dict:
    kpts = [[u, v + 0.01 * k, 0.9] for k in range(17)]
    return {
        "id": 1,
        "conf": conf,
        "posture": posture,
        "posture_conf": 0.88,
        "bbox_norm": [u - 0.03, v - 0.02, u + 0.03, v + 0.16],
        "kpts_norm": kpts,
    }


def _pose() -> CameraPose:
    return CameraPose(cam_id="cam_test", kind="fixed_calibrated", enu_m=(0.0, 0.0, 12.0), pitch_deg=-26.0, fov_h_deg=72.0)


def test_1_point_without_skeleton_remains_tracked():
    proj = SpatialProjector()
    pf = PerceptionFrame(
        cam_id="cam_test",
        pose=_pose(),
        ts_wall=100.0,
        ts_mono=10.0,
        frame_w=1280,
        frame_h=720,
        head_points=[HeadPoint(u_norm=0.50, v_norm=0.55, conf=0.85)],
        pose_result={},
    )
    sp = proj.project(pf)
    assert len(sp.persons) == 1
    assert sp.persons[0].has_skeleton is False
    assert sp.persons[0].posture == "unknown"


def test_2_skeleton_without_point_confidence_gate():
    # Niedrige Konfidenz -> 0 Tracks
    proj_low = SpatialProjector()
    pf_low = PerceptionFrame(
        cam_id="cam_test",
        pose=_pose(),
        ts_wall=100.0,
        ts_mono=10.0,
        frame_w=1280,
        frame_h=720,
        head_points=[],
        pose_result={"active": True, "skeletons": [_make_skel(0.50, 0.60, conf=0.35)]},
    )
    assert len(proj_low.project(pf_low).persons) == 0

    # Hohe Konfidenz -> 1 Track (erhöht Recall im Vordergrund)
    proj_hi = SpatialProjector()
    pf_hi = PerceptionFrame(
        cam_id="cam_test",
        pose=_pose(),
        ts_wall=100.0,
        ts_mono=10.0,
        frame_w=1280,
        frame_h=720,
        head_points=[],
        pose_result={"active": True, "skeletons": [_make_skel(0.50, 0.60, conf=0.82)]},
    )
    sp_hi = proj_hi.project(pf_hi)
    assert len(sp_hi.persons) == 1
    assert sp_hi.persons[0].has_skeleton is True


def test_3_coupled_pair_stable_id_over_10_moving_frames_and_2s_cleanup():
    proj = SpatialProjector()
    first_id = None
    for i in range(10):
        u = 0.42 + i * 0.008
        v = 0.62 - i * 0.003
        pf = PerceptionFrame(
            cam_id="cam_test",
            pose=_pose(),
            ts_wall=100.0 + i * 0.25,
            ts_mono=10.0 + i * 0.25,
            frame_w=1280,
            frame_h=720,
            head_points=[HeadPoint(u_norm=u, v_norm=v, conf=0.90)],
            pose_result={"active": True, "skeletons": [_make_skel(u, v, conf=0.85)]},
        )
        sp = proj.project(pf)
        assert len(sp.persons) == 1
        p = sp.persons[0]
        if first_id is None:
            first_id = p.track_id
        assert p.track_id == first_id
        assert p.has_skeleton is True
        assert proj.get_track_skeleton(p.track_id) is not None

    # Nach > 2.0 s ohne Skelett-Match werden die Keypoints automatisch gelöscht
    pf_later = PerceptionFrame(
        cam_id="cam_test",
        pose=_pose(),
        ts_wall=105.0,
        ts_mono=15.0,
        frame_w=1280,
        frame_h=720,
        head_points=[HeadPoint(u_norm=0.492, v_norm=0.593, conf=0.90)],
        pose_result={},
    )
    sp_later = proj.project(pf_later)
    assert sp_later.persons[0].has_skeleton is False
    assert proj.get_track_skeleton(first_id) is None


def test_4_person_count_with_skeletons_never_drops_below_without():
    heads = [HeadPoint(u_norm=0.25 + 0.05 * i, v_norm=0.50, conf=0.85) for i in range(10)]
    skels = [_make_skel(0.25 + 0.05 * i, 0.50, conf=0.82) for i in range(3)]  # Nur 3 von 10 haben Skelett

    p_off = SpatialProjector().project(
        PerceptionFrame(cam_id="c", pose=_pose(), ts_wall=100.0, ts_mono=10.0, frame_w=1280, frame_h=720, head_points=heads, pose_result={})
    )
    p_on = SpatialProjector().project(
        PerceptionFrame(cam_id="c", pose=_pose(), ts_wall=100.0, ts_mono=10.0, frame_w=1280, frame_h=720, head_points=heads, pose_result={"active": True, "skeletons": skels})
    )
    assert len(p_on.persons) == len(p_off.persons) == 10
    assert sum(1 for p in p_on.persons if p.has_skeleton) == 3


def test_5_lying_person_requires_5s_and_reports_track_position():
    proj = SpatialProjector()
    eng = SituationEngine(cell_size_m=2.0)

    # t=0s und t=3s (< 5s): noch KEIN R_POSE_LYING!
    for t_off in (0.0, 3.0):
        pf = PerceptionFrame(
            cam_id="c",
            pose=_pose(),
            ts_wall=1000.0 + t_off,
            ts_mono=10.0 + t_off,
            frame_w=1280,
            frame_h=720,
            head_points=[HeadPoint(u_norm=0.50, v_norm=0.65, conf=0.9)],
            pose_result={"active": True, "skeletons": [_make_skel(0.50, 0.65, conf=0.85, posture="lying")]},
        )
        sp = proj.project(pf)
        assert sp.persons[0].posture == "lying"
        assert sp.persons[0].z_m == 0.30
        snap = eng.evaluate(sp)
        assert not any(p.rule_id == "R_POSE_LYING" for p in snap.proposals)

    # t=5.5s (>= 5s): genau 1 Vorschlag R_POSE_LYING am exakten Track-Ort!
    pf5 = PerceptionFrame(
        cam_id="c",
        pose=_pose(),
        ts_wall=1005.5,
        ts_mono=15.5,
        frame_w=1280,
        frame_h=720,
        head_points=[HeadPoint(u_norm=0.50, v_norm=0.65, conf=0.9)],
        pose_result={"active": True, "skeletons": [_make_skel(0.50, 0.65, conf=0.85, posture="lying")]},
    )
    sp5 = proj.project(pf5)
    snap5 = eng.evaluate(sp5)
    lying_props = [p for p in snap5.proposals if p.rule_id == "R_POSE_LYING"]
    assert len(lying_props) == 1
    assert lying_props[0].enu_m == (sp5.persons[0].e_m, sp5.persons[0].n_m)


def test_6_to_dict_contains_no_keypoints():
    proj = SpatialProjector()
    pf = PerceptionFrame(
        cam_id="c",
        pose=_pose(),
        ts_wall=100.0,
        ts_mono=10.0,
        frame_w=1280,
        frame_h=720,
        head_points=[HeadPoint(u_norm=0.50, v_norm=0.60, conf=0.9)],
        pose_result={"active": True, "skeletons": [_make_skel(0.50, 0.60, conf=0.85)]},
    )
    sp = proj.project(pf)
    d = sp.persons[0].to_dict()
    assert d["has_skeleton"] is True
    assert d["posture"] == "normal"
    assert "kpts" not in str(d) and "skeleton_kpts" not in d
