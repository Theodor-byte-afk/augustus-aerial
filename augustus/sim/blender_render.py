"""
Augustus Aerial v2 — JuPedSim -> Blender 4.5 3D-Video-Generator & Benchmark (`augustus/sim/blender_render.py`)
===============================================================================================================
Erzeugt vollautomatisch ein fotorealistisches 3D-Weihnachtsmarkt-Testvideo aus echten
JuPedSim-Fußgängerbahnen inkl. exakter Ground Truth (3D-ENU, GPS, Kopfpunkte, Laserpunkte)
und misst direkt alle 4 realen DirectML-Tracking-Modelle (M1 VisDrone, M2 HeadYOLO, M2b P2PNet, M3 Pose).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from augustus.sim.crowd_sim import CrowdSim3D


def find_blender_executable() -> Optional[Path]:
    """Findet Blender ohne feste Benutzerpfade (Env-Var `AUGUSTUS_BLENDER_EXE`, PATH oder Program Files)."""
    env_p = os.getenv("AUGUSTUS_BLENDER_EXE", "").strip()
    if env_p and Path(env_p).exists():
        return Path(env_p)
    in_path = shutil.which("blender")
    if in_path:
        return Path(in_path)
    pf = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
    if pf.exists():
        for exe in sorted(pf.rglob("blender.exe"), reverse=True):
            return exe
    return None


def export_jupedsim_trajectories(
    scenario: str = "engpass_stau",
    num_frames: int = 36,
    substeps_per_frame: int = 4,
    out_json: Path = Path("dataset/sim_blender/trajectories.json"),
) -> Dict[str, Any]:
    """Exportiert JuPedSim-Bahnen, statische 3D-Strukturen, Kamerapose & Ground Truth als JSON."""
    sim_scenario = "normallage" if scenario == "fahrzeug_zufahrt" else scenario
    sim = CrowdSim3D(scenario=sim_scenario, seed=42)
    frames_out: List[Dict[str, Any]] = []

    for fi in range(max(1, int(num_frames))):
        _sf, pf, gt = sim.step(substeps=substeps_per_frame)
        agents_frame = []
        for ag in sim._sim.agents():
            aid = int(ag.id)
            e, n = float(ag.position[0]), float(ag.position[1])
            pe, pn = sim._prev_pos.get(aid, (e, n))
            agents_frame.append({
                "id": aid,
                "e": round(e, 3),
                "n": round(n, 3),
                "vx": round((e - pe) / max(0.05, substeps_per_frame * 0.05), 2),
                "vy": round((n - pn) / max(0.05, substeps_per_frame * 0.05), 2),
            })
        frame_rec: Dict[str, Any] = {
            "frame_idx": fi,
            "sim_time_s": gt["sim_time_s"],
            "gt_persons": gt["gt_persons"],
            "gt_visible_heads": gt["gt_visible_heads"],
            "gt_max_density_pm2": gt["gt_max_density_pm2"],
            "gt_hotspot_gps": gt["gt_hotspot_gps"],
            "agents": agents_frame,
        }
        if scenario == "fahrzeug_zufahrt":
            # Fahrzeug fährt von Süd (n=6m) mit ~25 km/h (~7 m/s) direkt durch die Buden-Engstelle nach Nord (n=34m)
            frac = (fi % max(1, num_frames)) / float(max(1, num_frames - 1))
            veh_n = 6.5 + frac * 26.0
            frame_rec["vehicle"] = {"e": 0.0, "n": round(veh_n, 2), "yaw_deg": 0.0, "speed_kmh": 25.0}
        frames_out.append(frame_rec)

    payload = {
        "scenario": scenario,
        "home_gps": [sim.home_lat, sim.home_lon],
        "pose": {
            "cam_id": sim.pose.cam_id,
            "enu_m": list(sim.pose.enu_m),
            "yaw_deg": sim.pose.yaw_deg,
            "pitch_deg": sim.pose.pitch_deg,
            "fov_h_deg": sim.pose.fov_h_deg,
        },
        "static_blocks": sim.static_blocks,
        "frames": frames_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def render_jupedsim_with_blender(
    scenario: str = "engpass_stau",
    num_frames: int = 36,
    width: int = 1280,
    height: int = 720,
    fps: float = 12.0,
    work_dir: Path = Path("dataset/sim_blender"),
    out_mp4: Optional[Path] = None,
) -> Dict[str, Any]:
    """Führt JuPedSim -> Blender 4.5 Headless Render -> MP4-Export komplett automatisiert aus."""
    blender_exe = find_blender_executable()
    if blender_exe is None:
        return {"ok": False, "error": "Blender nicht gefunden (bitte installieren oder AUGUSTUS_BLENDER_EXE setzen)."}

    work_dir = Path(work_dir)
    frames_dir = work_dir / f"frames_{scenario}"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    traj_json = work_dir / f"traj_{scenario}.json"
    traj = export_jupedsim_trajectories(scenario=scenario, num_frames=num_frames, out_json=traj_json)

    script_path = Path(__file__).resolve().parent / "blender_scene_script.py"
    cmd = [
        str(blender_exe),
        "--background",
        "--python",
        str(script_path),
        "--",
        "--input",
        str(traj_json),
        "--out-dir",
        str(frames_dir),
        "--width",
        str(width),
        "--height",
        str(height),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        return {"ok": False, "error": f"Blender Fehler ({proc.returncode}): {proc.stderr[-400:]}"}

    pngs = sorted(frames_dir.glob("frame_*.png"))
    if not pngs:
        return {"ok": False, "error": "Blender hat keine PNG-Frames erzeugt."}

    mp4_path = out_mp4 or Path(f"dataset/test_videos/sim_blender_{scenario}.mp4")
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(pngs[0]))
    fh, fw = first.shape[:2]
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (fw, fh))
    for p in pngs:
        img = cv2.imread(str(p))
        if img is not None:
            writer.write(img)
    writer.release()

    return {
        "ok": True,
        "scenario": scenario,
        "blender": str(blender_exe),
        "frames": len(pngs),
        "video_path": str(mp4_path),
        "traj_json": str(traj_json),
        "gt_persons_avg": round(sum(f["gt_persons"] for f in traj["frames"]) / max(1, len(traj["frames"])), 1),
    }


def benchmark_models_on_blender_video(mp4_path: Path, traj_json: Path, sample_every: int = 6) -> Dict[str, Any]:
    """Misst alle 4 realen DirectML-Tracking-Modelle gegen die exakte JuPedSim-Ground-Truth."""
    from augustus.contracts import CameraPose, SensorFrame
    from augustus.perception.pipeline import PerceptionPipeline

    traj = json.loads(Path(traj_json).read_text(encoding="utf-8"))
    pose_d = traj["pose"]
    pipe = PerceptionPipeline(enable_yolo=True, enable_heads=True, enable_pose=True)
    pipe.load()

    cap = cv2.VideoCapture(str(mp4_path))
    results = []
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        if idx % max(1, sample_every) == 0 and idx < len(traj["frames"]):
            gt_f = traj["frames"][idx]
            h, w = bgr.shape[:2]
            sf = SensorFrame(
                cam_id="blender_sim",
                pose=CameraPose(
                    cam_id="blender_sim",
                    kind="blender_3d",
                    enu_m=tuple(pose_d["enu_m"]),
                    yaw_deg=pose_d["yaw_deg"],
                    pitch_deg=pose_d["pitch_deg"],
                    fov_h_deg=pose_d["fov_h_deg"],
                    width_px=w,
                    height_px=h,
                ),
                frame_bgr=bgr,
                frame_seq=idx,
            )
            pf = pipe.process(sf)
            m1_p = sum(1 for d in pf.detections if str(d.get("label", "")).lower() == "person")
            hy_p = sum(1 for hp in pf.head_points if hp.source != "p2pnet")
            p2p_p = sum(1 for hp in pf.head_points if hp.source == "p2pnet")
            m3_p = int((pf.pose_result or {}).get("count", 0))
            gt_vis = int(gt_f["gt_visible_heads"])
            best_est = max(m1_p, hy_p, p2p_p)
            results.append({
                "frame": idx,
                "gt_visible": gt_vis,
                "m1_visdrone": m1_p,
                "m2_head_yolo": hy_p,
                "m2b_p2pnet": p2p_p,
                "m3_pose": m3_p,
                "best_recall_pct": round(min(100.0, 100.0 * best_est / max(1, gt_vis)), 1),
                "ms": pf.inference_ms,
            })
        idx += 1
    cap.release()
    return {"ok": True, "samples": results}
