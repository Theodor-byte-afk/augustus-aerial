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
    if scenario == "fahrzeug_zufahrt":
        sim_scenario = "normallage"
    elif scenario == "weihnachtsmarkt_vollbetrieb":
        sim_scenario = "engpass_stau"
    else:
        sim_scenario = scenario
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
        elif scenario == "weihnachtsmarkt_vollbetrieb":
            # Komplexes Real-Szenario: Engpass + 4 Fahrzeugtypen (Van, Einsatz-PKW, LKW, Ring-PKW) + Notfall im Vordergrund
            frac = fi / float(max(1, num_frames - 1))
            # 1) Liefer-Van fährt auf östlicher Zufahrt vor und nähert sich der Absperrung
            van_n = 8.0 + min(1.0, frac * 1.35) * 14.5
            van_e = 9.6 - max(0.0, frac - 0.55) * 4.2
            van_yaw = 0.0 if frac < 0.55 else 28.0
            # 2) Roter PKW fährt auf nördlicher Ringstraße quer vorbei
            ring_e = -17.0 + frac * 34.0
            frame_rec["vehicles"] = [
                {"id": "liefer_van", "kind": "van", "e": round(van_e, 2), "n": round(van_n, 2), "yaw_deg": van_yaw, "rgba": [0.90, 0.91, 0.93, 1.0]},
                {"id": "einsatz_pkw", "kind": "emergency", "e": 13.2, "n": 13.8, "yaw_deg": 12.0, "rgba": [0.74, 0.79, 0.86, 1.0]},
                {"id": "markt_lkw", "kind": "truck", "e": 10.8, "n": 30.2, "yaw_deg": -82.0, "rgba": [0.52, 0.14, 0.12, 1.0]},
                {"id": "ring_pkw", "kind": "car", "e": round(ring_e, 2), "n": 35.5, "yaw_deg": -90.0, "rgba": [0.60, 0.11, 0.11, 1.0]},
            ]
            # 3) Medizinischer Zwischenfall im Vordergrund ab Frame 16 (liegende Person + 2 Helfer für M3 Pose!)
            if fi >= 16:
                agents_frame.append({"id": 9001, "e": -1.6, "n": 10.2, "vx": 0.0, "vy": 0.0, "lying": True, "yaw_deg": 32.0})
                agents_frame.append({"id": 9002, "e": -2.4, "n": 10.5, "vx": 0.0, "vy": 0.0})
                agents_frame.append({"id": 9003, "e": -0.8, "n": 10.6, "vx": 0.0, "vy": 0.0})
        frames_out.append(frame_rec)

    static_blocks = list(sim.static_blocks)
    if scenario == "weihnachtsmarkt_vollbetrieb":
        # Erweiterte Weihnachtsmarkt-Budenzeilen + historische Gebäudekulisse
        static_blocks = [
            ["bude_w1", "stall", -6.8, 12.0, 0.0, 3.6, 4.4, 3.2, 0.0],
            ["bude_w2", "stall", -6.8, 17.5, 0.0, 3.6, 4.4, 3.2, 0.0],
            ["bude_w3", "stall", -6.8, 23.0, 0.0, 3.6, 4.4, 3.2, 0.0],
            ["bude_w4", "stall", -6.8, 28.5, 0.0, 3.6, 4.4, 3.2, 0.0],
            ["bude_e1", "stall", 5.8, 13.5, 0.0, 3.4, 4.4, 3.2, 0.0],
            ["bude_e2", "stall", 5.8, 19.5, 0.0, 3.4, 4.4, 3.2, 0.0],
            ["bude_e3", "stall", 5.8, 25.5, 0.0, 3.4, 4.4, 3.2, 0.0],
            ["baum_altmarkt", "tree", -8.5, 33.0, 0.0, 4.6, 4.6, 11.5, 0.0],
            ["haus_nord_w", "building", -11.0, 43.0, 0.0, 18.0, 8.0, 13.0, 0.0],
            ["haus_nord_e", "building", 10.5, 43.0, 0.0, 18.0, 8.0, 12.0, 0.0],
        ]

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
        "static_blocks": static_blocks,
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
