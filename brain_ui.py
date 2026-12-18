#!/usr/bin/env python3
"""
4-Schichten Drohnen-Harness Web-Frontend (http://127.0.0.1:8080):
- Layer 0:   RosettaDroneBridge (MAVLink UDP 14550, Video UDP 5600, SafetyGate, 500ms Hover-Watchdog)
- Layer 0.5: VisionTracker (YOLO11n + ByteTrack, Set-of-Mark #1/#2, 10-20 Hz Gimbal/Yaw-Regler)
- Layer 1:   QwenWorker (lokales Qwen2.5-VL-3B via llama.cpp Vulkan Port 8081, 1-2 Hz)
- Layer 2:   DeepSeekSupervisor (DeepSeek-V4.1-Flash, 5s Takt + Sofort-Weckruf bei Nutzer-Chat + Obsidian)
"""

import argparse
import gzip
import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_file, stream_with_context

from airsim_bridge import AirSimBridge
from camera_hub import CameraConfig, MultiCameraHub
from competence_monitor import CompetenceMonitor
from depth_estimator import DepthEstimator
import math
from carla_bridge import CarlaBridge
from drone_bridge import RosettaDroneBridge
from drone_harness import DroneHarness
from episodic_memory import EpisodicMemory
from fleet_manager import DroneVehicleAdapter, FleetManager
from flight_skills import SkillRunner
from map_store import MapStore
from nbv_planner import NBVPlanner
from obsidian_vault import ObsidianVault
from osm_prior import OSMPrior
from predictor import SkillPredictor
from ptz_scheduler import ActivePTZScheduler
from reflex_engine import ReflexEngine
from crowd_analyzer import CrowdSafetyAnalyzer
from decision_engine import DecisionEngine
from shared_state import SharedState
from sim_carla_scenarios import CarlaScenarioManager
from sim_crowd_scenario import CrowdScenarioManager
from sim_dynamic_traffic import DynamicTrafficManager
from situation_map import SituationMap
from skill_gatekeeper import SkillGatekeeper
from training.hard_example_miner import HardExampleMiner
from ugv_bridge import UGVBridge
from unified_map_3d import UnifiedMap3D
from vision_tracker import VisionTracker

load_dotenv()

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# SSE Live Event Bus -> pusht alle 4 Schichten live ins Browser-UI
# ---------------------------------------------------------------------------
_event_subscribers: List[queue.Queue] = []
_event_lock = threading.Lock()


def broadcast_event(event: Dict[str, Any]) -> None:
    """S7-Fix: Bei vollem Puffer ältestes Event verwerfen statt den Browser-Tab dauerhaft abzuhängen!"""
    payload = json.dumps(event, ensure_ascii=False, default=str)
    with _event_lock:
        for q in list(_event_subscribers):
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# 4-Schichten-Stack initialisieren & starten
# ---------------------------------------------------------------------------
vault = ObsidianVault(os.getenv("OBSIDIAN_VAULT_PATH", "obsidian_brain"))
MODEL_NAME = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")

state = SharedState(
    on_event=broadcast_event,
    desk_mode=False,
    video_source_mode=os.getenv("DEFAULT_VIDEO_SOURCE", "sim"),
)

airsim_bridge = AirSimBridge()
carla_bridge = CarlaBridge()
carla_mgr = CarlaScenarioManager()
active_sim_backend = os.getenv("SIM_BACKEND", "airsim").strip().lower()
if active_sim_backend == "carla":
    carla_bridge.start()
else:
    active_sim_backend = "airsim"
    airsim_bridge.start()

osm_prior = OSMPrior(cache_dir="dataset/osm_cache")
state.world_model.attach_osm_prior(osm_prior)

depth_estimator = DepthEstimator(state=state, interval_sec=0.06)

drone_bridge = RosettaDroneBridge(
    mavlink_port=int(os.getenv("ROSETTA_MAVLINK_PORT", "14550")),
    video_url=os.getenv("ROSETTA_VIDEO_URL", "udp://0.0.0.0:5600"),
    airsim_bridge=carla_bridge if active_sim_backend == "carla" else airsim_bridge,
    depth_estimator=depth_estimator,
)
drone_bridge.attach_desk_mode_fn(lambda: state.desk_mode)
drone_bridge.attach_world_model(state.world_model)
if state.video_source_mode == "sim":
    # Im 3D-Simulator direkt Outdoor-Free (2.0 m/s), echte Mavic Pro bleibt immer auf garden_safe (0.35 m/s)!
    drone_bridge.set_flight_profile("outdoor_free")
depth_estimator.attach_drone(drone_bridge)
depth_estimator.start()
drone_bridge.start()
# SN3-Fix: UDP-5600-Video/FFmpeg nur starten, wenn Videoquelle wirklich 'drone' ist (-2 Threads, -1 ffmpeg)!
if state.video_source_mode == "drone":
    drone_bridge.start_video()

# Feature-Flags für optionale Module (Welle 0: weniger Threads & Fehlerfläche im Single-UAV-Sim-Betrieb!)
FLEET_ENABLED = os.getenv("FLEET_ENABLED", "0").strip().lower() in ("1", "true", "yes")
HARD_MINING_ENABLED = os.getenv("HARD_MINING", "0").strip().lower() in ("1", "true", "yes")

episodic_memory = EpisodicMemory(db_path="memory/episodes.db")
state.episodic_memory = episodic_memory
map_store = MapStore(maps_dir="maps")
nbv_planner = NBVPlanner(world=state.world_model, safety=drone_bridge.safety)
skill_predictor = SkillPredictor(episodic_memory=episodic_memory)
hard_miner = HardExampleMiner(out_dir="dataset/hard", min_interval_s=2.0) if HARD_MINING_ENABLED else None

vision_tracker = VisionTracker(
    state=state,
    drone=drone_bridge,
    model_name="yolo11n.pt",
    depth_estimator=depth_estimator,
    world_model=state.world_model,
    hard_miner=hard_miner,
)
vision_tracker.start()

skill_gatekeeper = SkillGatekeeper(root_dir="skills")

skill_runner = SkillRunner(
    state=state,
    drone=drone_bridge,
    on_skill_done=state.submit_skill_result,
    gatekeeper=skill_gatekeeper,
    predictor=skill_predictor,
    episodic_memory=episodic_memory,
    nbv_planner=nbv_planner,
)
# M4: Piloten-Übernahme an der DJI-Fernsteuerung stoppt laufende Skills sofort!
drone_bridge.attach_pilot_override_cb(lambda reason: skill_runner.stop(reason=reason))

# AN5-Fix: CompetenceMonitor läuft im selben 10-Hz-Thread wie ReflexEngine (-1 Thread!)
competence_monitor = CompetenceMonitor(
    state=state, drone=drone_bridge, depth_estimator=depth_estimator, interval_s=0.5
)
reflex_engine = ReflexEngine(
    state=state,
    drone=drone_bridge,
    skill_runner=skill_runner,
    vision_tracker=vision_tracker,
    competence_monitor=competence_monitor,
    map_store=map_store,
    on_unhandled_event=state._forward_event_to_harness,
)
state.reflex_engine = reflex_engine
reflex_engine.start()

fleet_manager = None
if FLEET_ENABLED:
    fleet_manager = FleetManager(world_model=state.world_model)
    fleet_manager.register_vehicle(
        DroneVehicleAdapter("uav1_overwatch", "uav_overwatch", drone_bridge, state.world_model, skill_runner)
    )
    fleet_manager.register_vehicle(
        UGVBridge(
            vehicle_id="ugv1_masterpi",
            pi_base_url=os.getenv("MASTERPI_URL"),
            world_model=state.world_model,
            apriltag_id=0,
        )
    )

# Qwen-Worker bewusst entfernt (1 Commander-LLM + deterministische Python-Skills, kein 2.7GB Nebenprozess!)

deepseek_harness = DroneHarness(
    state=state,
    drone=drone_bridge,
    vault=vault,
    skill_runner=skill_runner,
    gatekeeper=skill_gatekeeper,
    vision_tracker=vision_tracker,
    osm_prior=osm_prior,
    reflex_engine=reflex_engine,
    fleet_manager=fleet_manager,
    model=MODEL_NAME,
)
deepseek_harness.start()
traffic_mgr = DynamicTrafficManager(tick_hz=20.0)


def _on_crowd_alert(al: Dict[str, Any]) -> None:
    sev = al.get("severity", "WARNING")
    msg = al.get("message", "")
    state.log_qwen(f"[CROWD {sev}] {msg}")
    broadcast_event(
        {
            "type": "radio",
            "role": "sup",
            "title": f"CROWD-SAFETY {sev} ({al.get('type')})",
            "time": al.get("time", time.strftime("%H:%M:%S")),
            "text": msg,
        }
    )


crowd_analyzer = CrowdSafetyAnalyzer(on_alert=_on_crowd_alert)
crowd_mgr = CrowdScenarioManager(n_agents=28, tick_hz=10.0)
situation_map = SituationMap(source_id="drone-1", osm_prior=osm_prior)
camera_hub = MultiCameraHub(load_default_market_setup=False)
ptz_scheduler = ActivePTZScheduler(camera_hub, ptz_cam_id="cam_ptz1", max_revisit_s=15.0, dwell_s=4.0)
unified_map_3d = UnifiedMap3D(camera_hub=camera_hub, ptz_scheduler=ptz_scheduler, cell_size_m=2.0)


def _on_dispatch_proposal(rec: Dict[str, Any]) -> None:
    corr_txt = (
        f" | Gasse: {rec.get('free_corridor_width_m')}m/{rec.get('osm_required_rescue_width_m')}m"
        if rec.get("free_corridor_width_m") is not None
        else ""
    )
    msg = (
        f"{rec.get('lage')} -> {rec.get('alarm')} | Risk {rec.get('risk_level', '?')}/5 | "
        f"Aktion: {rec.get('next_action', '?')} | Einheit: {rec.get('einheit') or '–'} "
        f"({rec.get('einheit_dist_m') or '?'} m){corr_txt} | Score: {rec.get('score')} "
        f"[{'Jev' if not rec.get('jev_offline') and rec.get('mode') == 'jev_hybrid' else 'Regel'}]"
    )
    state.log_qwen(f"[DISPATCH VORSCHLAG] {msg}")
    broadcast_event(
        {
            "type": "radio",
            "role": "sup",
            "title": f"DISPATCH-VORSCHLAG ({rec.get('decision_id')})",
            "time": time.strftime("%H:%M:%S"),
            "text": msg,
        }
    )


def _on_wake_deepseek(rec: Dict[str, Any]) -> None:
    """Routing by Confidence (System 1 -> System 2): Weckt DeepSeek bei Eskalation oder Konfidenz < 0.70."""
    dec_id = str(rec.get("decision_id") or "")
    wake_payload = {
        "event_type": "JEV_SYSTEM2_ESCALATION",
        "decision_id": dec_id,
        "lage": rec.get("lage"),
        "alarm": rec.get("alarm"),
        "risk_level": rec.get("risk_level"),
        "next_action": rec.get("next_action"),
        "noul": rec.get("noul"),
        "confidence": rec.get("confidence"),
        "wake_reasons": rec.get("wake_system2_reasons"),
        "einheit": rec.get("einheit"),
        "einheit_dist_m": rec.get("einheit_dist_m"),
        "free_corridor_width_m": rec.get("free_corridor_width_m"),
        "osm_required_rescue_width_m": rec.get("osm_required_rescue_width_m"),
        "corridor_blocked": rec.get("corridor_blocked"),
        "osm_alternatives": rec.get("osm_alternatives"),
        "gps": rec.get("gps"),
        "reasons": rec.get("reasons", [])[:3],
    }
    with state.lock:
        if state.supervisor_busy:
            decision_engine.attach_system2_assessment(
                dec_id,
                "DeepSeek System-2 aktuell ausgelastet – System-1-Vorschlag liegt direkt zur Bestätigung vor.",
                ok=False,
                latency_ms=0.0,
            )
            return
        state.pending_scene_event = wake_payload
        state.user_event.set()
    state.log_qwen(
        f"[ROUTING S1->S2] Wecke DeepSeek für {dec_id} ({rec.get('lage')}, Gründe: {', '.join(rec.get('wake_system2_reasons') or [])})"
    )


decision_engine = DecisionEngine(
    mode="jev_hybrid",
    on_proposal=_on_dispatch_proposal,
    on_wake_system2=_on_wake_deepseek,
)
deepseek_harness.on_system2_result = decision_engine.attach_system2_assessment


def _crowd_analysis_loop() -> None:
    """2-Hz Crowd-Safety-Analyse + 1-Hz GPS-Lagekarte (LJ3) + Jev/Regel-Entscheidung (LJ4-LJ7)."""
    tick = 0
    while True:
        try:
            tick += 1
            with state.lock:
                y_objs = list(state.yolo_objects)
                live_pc = dict(state.live_pointcloud) if isinstance(state.live_pointcloud, dict) else None
            wm = state.world_model
            now_m = time.monotonic()
            with wm.lock:
                lms = [wm._compute_landmark_ego_locked(lm, now_m) for lm in wm._landmarks.values()]
                d_enu = tuple(wm.drone_enu)
                d_hdg = float(wm.drone_heading_deg)
                d_gim = float(wm.drone_gimbal_deg)
                h_lat = wm.home_lat
                h_lon = wm.home_lon

            c_rep = None
            if crowd_analyzer.enabled or crowd_mgr.is_running:
                if not crowd_analyzer.enabled:
                    crowd_analyzer.set_enabled(True)
                c_rep = crowd_analyzer.update(y_objs, lms, d_enu, d_hdg, d_gim, live_pointcloud=live_pc)

            # LJ3: Lagekarte jede Sekunde aktualisieren (auch wenn Crowd-Sim aus -> Fahrzeuge & Einheiten live!)
            if tick % 2 == 0:
                snap = situation_map.update_from_perception(
                    yolo_objects=y_objs,
                    world_landmarks=lms,
                    drone_enu=d_enu,
                    heading_deg=d_hdg,
                    gimbal_pitch_deg=d_gim,
                    home_lat=h_lat,
                    home_lon=h_lon,
                    crowd_report=c_rep,
                    live_pointcloud=live_pc,
                )
                decision_engine.process_situation(snap, zones_enu=situation_map.get_zones_enu())
        except Exception:
            pass
        time.sleep(0.5)


threading.Thread(target=_crowd_analysis_loop, name="CrowdAnalyzer2Hz", daemon=True).start()


# ---------------------------------------------------------------------------
# Routen
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_file(BASE_DIR / "brain_ui.html")


@app.route("/api/events")
def api_events():
    q: queue.Queue = queue.Queue(maxsize=200)
    with _event_lock:
        _event_subscribers.append(q)

    def stream():
        try:
            yield 'data: {"type":"connected"}\n\n'
            while True:
                try:
                    data = q.get(timeout=15.0)
                    yield f"data: {data}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            with _event_lock:
                if q in _event_subscribers:
                    _event_subscribers.remove(q)

    return Response(stream_with_context(stream()), mimetype="text/event-stream")


@app.route("/api/state", methods=["GET"])
def api_state():
    tr = traffic_mgr.get_status()
    cs = crowd_mgr.get_status()
    cr = crowd_analyzer.get_report()
    return jsonify(
        {
            "blackboard": state.get_snapshot(),
            "drone": drone_bridge.get_status(),
            "yolo_models": vision_tracker.get_yolo_models_status(),
            "camera_calib": dict(vision_tracker._pc_extractor.calib.last),
            "crowd_physics": vision_tracker.crowd_physics.get_metrics(),
            "privacy": vision_tracker.privacy_guard.get_status(),
            "heatmap_enabled": bool(vision_tracker.heatmap_overlay_enabled),
            "model": MODEL_NAME,
            "traffic": {
                "running": tr["running"],
                "scenario": tr["scenario"],
                "actor_count": tr["actor_count"],
                "uptime_s": tr["uptime_s"],
            },
            "crowd": {
                "running": cs["running"],
                "scenario": cs.get("scenario", "festival_engstelle"),
                "phase": cs["phase"],
                "agent_count": cs["agent_count"],
                "vehicle_count": cs.get("vehicle_count", 0),
                "risk_level": cr.get("risk_level", "NORMAL"),
                "detected_persons": cr.get("total_detected_persons", 0),
                "max_density_p_m2": cr.get("max_density_p_m2", 0.0),
                "active_alert_count": len(cr.get("active_alerts", [])),
            },
            "sim_backend": active_sim_backend,
            "carla": {
                "connected": carla_bridge.is_connected(),
                **carla_mgr.get_status(),
            },
            "decisions": decision_engine.get_dashboard_state(),
        }
    )


@app.route("/api/config", methods=["POST"])
def api_config():
    data = request.get_json(silent=True) or {}
    trigger_desk_stop = False
    with state.lock:
        if "desk_mode" in data:
            new_desk = bool(data["desk_mode"])
            if new_desk:
                trigger_desk_stop = True
                state.active_skill = None
            if new_desk != state.desk_mode and state.mission_contract.get("status") == "ACTIVE":
                state.mission_contract["status"] = "IDLE"
                state.mission_contract["current_step"] = "Modus gewechselt – bereit für neuen Auftrag"
                state.mission_contract["supervisor_hint"] = ""
            state.desk_mode = new_desk
        if "video_source_mode" in data and data["video_source_mode"] in ("drone", "webcam", "sim", "video"):
            state.video_source_mode = str(data["video_source_mode"])
            state.active_track_id = None
            if state.video_source_mode == "drone":
                drone_bridge.start_video()
        if "loop_enabled" in data:
            state.loop_enabled = bool(data["loop_enabled"])
        if "contact_sheet_enabled" in data:
            state.temporal.contact_sheet_enabled = bool(data["contact_sheet_enabled"])
        if "watch_enabled" in data:
            state.temporal.configure_watcher(
                enabled=bool(data["watch_enabled"]),
                watch_labels=data.get("watch_labels"),
            )
    if trigger_desk_stop:
        skill_runner.stop()
        drone_bridge.hover(from_watchdog=False)
    if "thinking_override" in data:
        deepseek_harness.set_thinking_override(str(data["thinking_override"]))
    if "flight_profile" in data:
        drone_bridge.set_flight_profile(str(data["flight_profile"]))
    return jsonify(state.get_snapshot())


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """Weckt DeepSeek (Layer 2) sofort über user_event auf – Antwort kommt live per SSE."""
    data = request.get_json(silent=True) or {}
    msg = (data.get("message") or "").strip()
    img_b64 = data.get("image_b64")
    if not msg and not img_b64:
        return jsonify({"error": "Nachricht ist leer"}), 400
    deepseek_harness.preempt()
    state.submit_user_message(msg or "Analysiere das Bild.", image_b64=img_b64)
    return jsonify({"ok": True})


@app.route("/api/mission/stop", methods=["POST"])
def api_mission_stop():
    state.set_autonomy_hold("Pilot: Mission Stopp")
    deepseek_harness.preempt()
    skill_runner.stop()
    with state.lock:
        state.active_skill = None
    state.set_mission_contract(
        {
            "status": "IDLE",
            "current_step": "Manuell gestoppt (Hover).",
            "supervisor_hint": "",
        },
        decision="COMPLETE",
    )
    drone_bridge.hover(from_watchdog=False)
    return jsonify({"ok": True})


@app.route("/api/vision/video_feed", methods=["GET"])
def api_vision_video_feed():
    """Live MJPEG Stream aus Layer 0.5 (W6: zählt aktive Zuschauer für Zero-Overhead-Rendering)."""
    def generate():
        with state.lock:
            state.mjpeg_viewers += 1
        try:
            seq = 0
            while True:
                seq, jpeg = state.wait_for_annotated_jpeg(seq, timeout=1.0)
                if jpeg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
        finally:
            with state.lock:
                state.mjpeg_viewers = max(0, state.mjpeg_viewers - 1)

    return Response(
        stream_with_context(generate()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/vision/contact_sheet.jpg", methods=["GET"])
def api_contact_sheet():
    """Gibt das aktuelle 2×2 Temporal Contact Sheet (letzte ~3s) als JPEG zurück."""
    with state.lock:
        raw = None if state.raw_frame is None else state.raw_frame.copy()
    jpg = state.temporal.build_contact_sheet_jpeg(fallback_frame=raw, quality=80)
    if not jpg:
        return jsonify({"error": "Noch kein Frame im Puffer"}), 404
    return Response(jpg, mimetype="image/jpeg")


@app.route("/api/vision/depth.jpg", methods=["GET"])
def api_depth_map():
    """Gibt die lokale Depth-Anything-V2-Tiefenkarte (Turbo-Colormap) als JPEG zurück."""
    jpg = depth_estimator.get_colormap_jpeg()
    if not jpg:
        return jsonify({"error": "Depth Anything V2 initialisiert noch..."}), 404
    return Response(jpg, mimetype="image/jpeg")


@app.route("/api/skills", methods=["GET"])
def api_skills():
    return jsonify({"custom_skills": skill_gatekeeper.list_skills()})


@app.route("/api/drone/status", methods=["GET"])
def api_drone_status():
    return jsonify(drone_bridge.get_status())


@app.route("/api/drone/gimbal", methods=["POST"])
def api_drone_gimbal():
    data = request.get_json(silent=True) or {}
    # FIX-G: Eingabe prüfen statt 500er bzw. stillem Sprung auf 0°.
    try:
        pitch = float(data["pitch"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"ok": False, "error": "Feld 'pitch' (Zahl, -90 bis 0) fehlt oder ist ungültig."}), 400
    if pitch != pitch:  # NaN
        return jsonify({"ok": False, "error": "pitch ist NaN."}), 400
    return jsonify(drone_bridge.set_gimbal(max(-90.0, min(0.0, pitch))))


@app.route("/api/drone/hover", methods=["POST"])
def api_drone_hover():
    # FIX-1: Hover-Knopf stoppt auch laufende Skills & Commander-Runden (sonst fliegt der Skill weiter).
    state.set_autonomy_hold("Pilot: Hover")
    deepseek_harness.preempt()
    skill_runner.stop()
    with state.lock:
        state.active_skill = None
    return jsonify(drone_bridge.hover(from_watchdog=False))


@app.route("/api/drone/video_reset", methods=["POST"])
def api_drone_video_reset():
    return jsonify(drone_bridge.reset_video())


@app.route("/api/sim/reset", methods=["POST"])
def api_sim_reset():
    """Setzt den AirSim-Simulator sauber auf die Startposition zurück & leert die 3D-Weltkarte."""
    state.set_autonomy_hold("Pilot: Sim-Reset")
    deepseek_harness.preempt()
    skill_runner.stop()
    with state.lock:
        state.active_skill = None
        state.active_track_id = None
    res = drone_bridge.reset_sim()
    if res.get("ok"):
        state.world_model.clear_map()
        if hasattr(state, "vo") and state.vo is not None:
            state.vo.reset()
        state.set_mission_contract(
            {
                "status": "IDLE",
                "current_step": "Simulator zurückgesetzt (Startposition, kollisionsfrei)",
                "supervisor_hint": "",
            },
            decision="COMPLETE",
        )
    return jsonify(res)


@app.route("/api/drone/land", methods=["POST"])
def api_drone_land():
    state.set_autonomy_hold("Pilot: Landung")
    deepseek_harness.preempt()
    skill_runner.stop()
    with state.lock:
        state.active_skill = None
    state.set_mission_contract({"status": "IDLE", "current_step": "Not-Landung"}, decision="COMPLETE")
    return jsonify(drone_bridge.land(desk_mode=False))


@app.route("/api/drone/track", methods=["POST"])
def api_drone_track():
    data = request.get_json(silent=True) or {}
    tid = data.get("id")
    return jsonify(drone_bridge.track_target(state, int(tid) if tid is not None else None))


@app.route("/api/world3d", methods=["GET"])
def api_world3d():
    return jsonify(
        {
            "world_3d": state.world_model.get_snapshot(limit=16),
            "depth": depth_estimator.get_zones(),
            "osm": osm_prior.get_nearby_summary(
                state.world_model.drone_enu[0],
                state.world_model.drone_enu[1],
                state.world_model.home_lat,
                state.world_model.home_lon,
                radius_m=80.0,
            ),
        }
    )


@app.route("/api/world_map.json", methods=["GET"])
def api_world_map_json():
    """Vollständige persistente 3D-ENU-Umgebungskarte als JSON (identisch zu dataset/world_map_3d.json)."""
    return jsonify(state.world_model.export_map_dict())


@app.route("/api/live_tracks.json", methods=["GET"])
def api_live_tracks_json():
    """Live-Tracking-JSON aller bewegten & dynamischen 3D-Objekte inkl. Geschwindigkeit, Kurs, 3s-Vorhersage & Trajektorie."""
    return jsonify(state.world_model.export_live_tracks_dict())


@app.route("/api/sim/traffic/start", methods=["POST"])
def api_sim_traffic_start():
    data = request.get_json(silent=True) or {}
    scenario = str(data.get("scenario") or "intersection_live")
    pos_ow = bool(data.get("position_overwatch", True))
    res = traffic_mgr.start(scenario=scenario, position_overwatch=pos_ow, airsim_bridge=airsim_bridge)
    if res.get("ok"):
        state.world_model.clear_map()
        state.log_qwen(f"[SIM TRAFFIC] {res.get('message')}")
    return jsonify(res)


@app.route("/api/sim/traffic/stop", methods=["POST"])
def api_sim_traffic_stop():
    res = traffic_mgr.stop()
    state.log_qwen(f"[SIM TRAFFIC] {res.get('message')}")
    return jsonify(res)


@app.route("/api/sim/traffic/status", methods=["GET"])
def api_sim_traffic_status():
    return jsonify(traffic_mgr.get_status())


@app.route("/api/sim/crowd/start", methods=["POST"])
def api_sim_crowd_start():
    data = request.get_json(silent=True) or {}
    scenario = data.get("scenario")
    phase = data.get("phase")
    auto_cycle = bool(data.get("auto_cycle", True))
    pos_ow = bool(data.get("position_overwatch", True))
    if traffic_mgr.is_running:
        traffic_mgr.stop()
    crowd_analyzer.reset()
    crowd_analyzer.set_enabled(True)
    res = crowd_mgr.start(
        phase=str(phase) if phase else None,
        auto_cycle=auto_cycle,
        position_overwatch=pos_ow,
        airsim_bridge=airsim_bridge,
        scenario=str(scenario) if scenario else None,
    )
    if res.get("ok"):
        state.world_model.clear_map()
        state.log_qwen(f"[CROWD SIM] {res.get('message')}")
    return jsonify(res)


@app.route("/api/sim/crowd/stop", methods=["POST"])
def api_sim_crowd_stop():
    res = crowd_mgr.stop()
    crowd_analyzer.set_enabled(False)
    state.log_qwen(f"[CROWD SIM] {res.get('message')}")
    return jsonify(res)


@app.route("/api/sim/crowd/phase", methods=["POST"])
def api_sim_crowd_phase():
    data = request.get_json(silent=True) or {}
    phase = str(data.get("phase") or "normal_flow")
    auto_cycle = data.get("auto_cycle")
    res = crowd_mgr.set_phase(phase, auto_cycle=auto_cycle)
    if res.get("ok"):
        state.log_qwen(f"[CROWD SIM] Phase umgeschaltet -> {phase}")
    return jsonify(res)


@app.route("/api/crowd/status", methods=["GET"])
def api_crowd_status():
    """Live-JSON der anonymen 2×2 m Crowd-Safety-Analyse (identisch zu dataset/crowd_safety.json)."""
    rep = crowd_analyzer.get_report()
    rep["sim"] = crowd_mgr.get_status()
    return jsonify(rep)


@app.route("/api/crowd/eval", methods=["GET"])
def api_crowd_eval():
    """Forschungs-Evaluation: Counting MAE & Density Error gegen Simulator-Ground-Truth."""
    return jsonify(crowd_mgr.evaluate_against_report(crowd_analyzer.get_report()))


@app.route("/api/sim/backend", methods=["POST"])
def api_sim_backend():
    """Schaltet live zwischen `airsim` (AirSimNH) und `carla` (CARLA 0.9.16 UE, rein 2D-RGB) um."""
    global active_sim_backend
    data = request.get_json(silent=True) or {}
    req_b = str(data.get("backend") or "airsim").strip().lower()
    if req_b not in ("airsim", "carla"):
        return jsonify({"ok": False, "error": "backend muss 'airsim' oder 'carla' sein."}), 400
    if req_b == "carla":
        carla_bridge.start()
        drone_bridge.airsim = carla_bridge
    else:
        airsim_bridge.start()
        drone_bridge.airsim = airsim_bridge
    active_sim_backend = req_b
    state.world_model.clear_map()
    vision_tracker._pc_extractor.reset()
    state.log_qwen(f"[SIM-BACKEND] Umgestellt auf: {req_b.upper()} (rein 2D-RGB Mavic-Parität)")
    return jsonify({"ok": True, "backend": active_sim_backend, "connected": drone_bridge.airsim.is_connected()})


@app.route("/api/sim/carla/start", methods=["POST"])
def api_sim_carla_start():
    """Startet eines der realistischen CARLA 0.9.16 Stadt-/Fußgänger-Szenarien."""
    global active_sim_backend
    data = request.get_json(silent=True) or {}
    scenario = str(data.get("scenario") or "plaza_crowd_surge")
    walkers = int(data.get("walkers", 85))
    vehicles = int(data.get("vehicles", 22))
    carla_bridge.start()
    drone_bridge.airsim = carla_bridge
    active_sim_backend = "carla"
    crowd_analyzer.reset()
    crowd_analyzer.set_enabled(True)
    res = carla_mgr.start(scenario=scenario, n_walkers=walkers, n_vehicles=vehicles, carla_bridge=carla_bridge)
    if res.get("ok"):
        state.world_model.clear_map()
        vision_tracker._pc_extractor.reset()
        state.log_qwen(f"[CARLA UE] {res.get('message')}")
    return jsonify(res)


@app.route("/api/sim/carla/stop", methods=["POST"])
def api_sim_carla_stop():
    res = carla_mgr.stop()
    state.log_qwen(f"[CARLA UE] Szenario gestoppt ({res.get('removed', 0)} Akteure entfernt).")
    return jsonify(res)


@app.route("/api/sim/carla/eval", methods=["GET"])
def api_sim_carla_eval():
    """Objektive CARLA-Forschungs-Evaluation: Counting MAE, 3D-GPS-Fehler & Persistenz gegen GT."""
    gt_walkers = carla_mgr.get_ground_truth_walkers_enu(carla_bridge)
    pc = vision_tracker._last_pc_result or {}
    est_pts = pc.get("person_points", [])
    errs = []
    for ep in est_pts:
        ee, en = float(ep["enu_m"][0]), float(ep["enu_m"][1])
        if gt_walkers:
            dmin = min(math.hypot(ee - g["enu_m"][0], en - g["enu_m"][1]) for g in gt_walkers)
            if dmin < 8.0:
                errs.append(dmin)
    return jsonify(
        {
            "schema": "augustus_carla_eval_v1",
            "scenario": carla_mgr.get_status().get("scenario"),
            "gt_total_walkers": len(gt_walkers),
            "est_person_points": len(est_pts),
            "matched_count": len(errs),
            "mean_3d_pos_error_m": round(sum(errs) / max(1, len(errs)), 2) if errs else None,
            "head_yolo_active": bool(pc.get("head_yolo_active")),
            "pc_mode": pc.get("mode"),
        }
    )


@app.route("/api/situation", methods=["GET"])
def api_situation():
    """LJ3: Live-GPS-Lagekarte (1 Hz) inkl. einzelner 3D-Menschen-Punkte (`person_points`)."""
    return jsonify(situation_map.get_snapshot())


@app.route("/api/pointcloud.json", methods=["GET"])
def api_pointcloud_json():
    """Live 3D-PointCloud für jeden einzelnen Menschen (enu_m + GPS) & Fahrzeuge."""
    with state.lock:
        pc = dict(state.live_pointcloud)
    return jsonify(pc)


@app.route("/api/privacy/shadow", methods=["POST"])
def api_privacy_shadow():
    data = request.get_json(silent=True) or {}
    if "enabled" in data:
        en = bool(data["enabled"])
    else:
        en = not bool(vision_tracker.privacy_guard.enabled)
    st = vision_tracker.privacy_guard.set_enabled(en)
    return jsonify({"ok": True, **st})


@app.route("/api/vision/video_file", methods=["POST"])
def api_vision_video_file():
    data = request.get_json(silent=True) or {}
    default_vid = (
        "dataset/test_videos/christmas_market_4k.mp4"
        if Path("dataset/test_videos/christmas_market_4k.mp4").exists()
        else "dataset/test_videos/christmas_market_aerial.mp4"
    )
    path = str(data.get("path") or default_vid)
    res = vision_tracker.set_video_file(path)
    return jsonify(res), (200 if res.get("ok") else 404)


@app.route("/api/vision/heatmap", methods=["POST"])
def api_vision_heatmap():
    data = request.get_json(silent=True) or {}
    if "enabled" in data:
        vision_tracker.heatmap_overlay_enabled = bool(data["enabled"])
    else:
        vision_tracker.heatmap_overlay_enabled = not bool(vision_tracker.heatmap_overlay_enabled)
    return jsonify({"ok": True, "heatmap_enabled": bool(vision_tracker.heatmap_overlay_enabled)})


@app.route("/api/map3d_lite", methods=["GET"])
def api_map3d_lite():
    """
    Ultraleichte gemeinsame 3D-JSON-Karte (`augustus_map3d_lite_v1`) aus ECHTER Kamera-Wahrnehmung:
    - Im Live-Modus: speist Depth Anything V2 + SegFormer ADE20K + YOLO + Head-YOLO direkt ein.
    - Im Foto-Modus (`src: "photo:..."`): haelt die aus dem Foto rekonstruierte 3D-Karte stabil.
    - `?since_rev=<int>` laesst `S` bei unveraenderter Geometrie weg -> Live-Delta < 2 KB!
    """
    since_rev_raw = request.args.get("since_rev")
    since_rev = int(since_rev_raw) if (since_rev_raw and since_rev_raw.lstrip("-").isdigit()) else None
    is_download = request.args.get("download", "0") in ("1", "true")

    is_photo_locked = unified_map_3d._source_label.startswith("photo:")
    if not is_photo_locked:
        if unified_map_3d.demo_sim_enabled:
            unified_map_3d.step_demo_market()
        else:
            with state.lock:
                live_pc = dict(state.live_pointcloud) if state.live_pointcloud else None
                yolo_objs = list(state.yolo_objects) if state.yolo_objects else []
            sit_snap = situation_map.get_snapshot()
            dm, dm_age = depth_estimator.get_depth_map()
            a_map = getattr(vision_tracker, "_cached_aerial_map", None)
            pan = getattr(vision_tracker, "_panoptic", None)
            a_list = getattr(pan, "aerial_list", None) if pan is not None else None
            telem = drone_bridge.get_status() if hasattr(drone_bridge, "get_status") else {}
            if (dm is not None and dm_age < 5.0) or (live_pc and live_pc.get("person_points")):
                d_enu_m3 = tuple(state.world_model.drone_enu)
                d_pitch_m3 = float(telem.get("gimbal_pitch_deg") or -35.0)
                fov_m3 = 78.8
                if state.video_source_mode in ("sim", "video"):
                    # Feste Kamerapose (camera_pose.json / POST /api/camera_pose) bzw. Selbstschätzung als Fallback
                    pinfo = vision_tracker._pc_extractor.pose_info()
                    d_enu_m3 = (0.0, 0.0, float(pinfo["height_m"]))
                    d_pitch_m3 = float(pinfo["pitch_deg"])
                    fov_m3 = float(pinfo["fov_h_deg"])
                    # Gelände kommt aus der über Frames akkumulierten Kartierung (terrain_mapper) – NICHT mehr aus
                    # einer Einzelbild-Tiefenschätzung pro HTTP-Poll (die mischte Frames verschiedener Zeitpunkte
                    # und verschmierte die Karte).
                    t_label = f"live:{state.video_source_mode}"
                    if (
                        vision_tracker.terrain.revision != getattr(unified_map_3d, "_terrain_rev", -1)
                        or unified_map_3d._source_label != t_label
                    ):
                        g_cells, s_cells = vision_tracker.terrain.export()
                        unified_map_3d.set_terrain(
                            g_cells, s_cells, d_enu_m3, float(telem.get("heading_deg") or 0.0),
                            d_pitch_m3, fov_m3, t_label, vision_tracker.terrain.revision,
                        )
                    dm = None
                    a_map = None
                    a_list = None
                unified_map_3d.sync_from_live_stack(
                    situation_snap=sit_snap,
                    live_pc=live_pc,
                    drone_enu=d_enu_m3,
                    drone_yaw=float(telem.get("heading_deg") or 0.0),
                    drone_pitch=d_pitch_m3,
                    fov_h_deg=fov_m3,
                    depth_map=dm if (dm is not None and dm_age < 5.0) else None,
                    aerial_map=a_map,
                    aerial_list=a_list,
                    yolo_objects=yolo_objs,
                    source_label=f"live:{state.video_source_mode}",
                )

    unified_map_3d.step_ptz()
    payload = unified_map_3d.export_lite_json(client_static_rev=None if is_download else since_rev)
    raw_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    headers = {
        "X-Map3D-Raw-Bytes": str(len(raw_bytes)),
        "X-Map3D-Static-Rev": str(payload.get("rev", 1)),
        "Cache-Control": "no-store",
    }
    if is_download:
        headers["Content-Disposition"] = 'attachment; filename="augustus_map3d_lite.json"'
        return Response(raw_bytes, mimetype="application/json", headers=headers)

    if "gzip" in (request.headers.get("Accept-Encoding") or "").lower() and len(raw_bytes) > 512:
        gz = gzip.compress(raw_bytes, compresslevel=5)
        headers["Content-Encoding"] = "gzip"
        headers["X-Map3D-Wire-Bytes"] = str(len(gz))
        return Response(gz, mimetype="application/json", headers=headers)

    headers["X-Map3D-Wire-Bytes"] = str(len(raw_bytes))
    return Response(raw_bytes, mimetype="application/json", headers=headers)


@app.route("/api/map3d_lite/from_photo", methods=["POST"])
def api_map3d_lite_from_photo():
    """
    Rekonstruiert die ultraleichte 3D-JSON-Karte 100 % echt aus einem Foto
    (Depth Anything V2 + SegFormer ADE20K + YOLO + Head-YOLO auf RX 5700 XT DirectML).
    Akzeptiert Datei-Upload (`file`) oder JSON `{"path": "...", "alt_m": 22, "pitch_deg": -30}`.
    """
    import cv2
    import numpy as np

    bgr = None
    src_name = "uploaded_photo.jpg"
    alt_m = 22.0
    pitch_deg = -30.0
    yaw_deg = 0.0
    fov_h_deg = 72.0

    if "file" in request.files:
        f = request.files["file"]
        src_name = Path(f.filename or "upload.jpg").name
        buf = np.frombuffer(f.read(), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        alt_m = float(request.form.get("alt_m", 22.0))
        pitch_deg = float(request.form.get("pitch_deg", -30.0))
        fov_h_deg = float(request.form.get("fov_h_deg", 72.0))
    else:
        data = request.get_json(silent=True) or {}
        rel_path = str(data.get("path") or "").strip()
        if not rel_path:
            return jsonify({"ok": False, "error": "Weder 'file' noch 'path' angegeben"}), 400
        img_path = Path(rel_path)
        if not img_path.is_absolute():
            img_path = BASE_DIR / img_path
        if not img_path.exists():
            return jsonify({"ok": False, "error": f"Foto nicht gefunden: {img_path}"}), 404
        src_name = img_path.name
        bgr = cv2.imread(str(img_path))
        alt_m = float(data.get("alt_m", 22.0))
        pitch_deg = float(data.get("pitch_deg", -30.0))
        yaw_deg = float(data.get("yaw_deg", 0.0))
        fov_h_deg = float(data.get("fov_h_deg", 72.0))

    if bgr is None:
        return jsonify({"ok": False, "error": "Bild konnte nicht dekodiert werden"}), 400

    # 1) Metrische Tiefenkarte (Depth Anything V2 DirectML)
    depth_estimator.estimate_frame(bgr, telemetry=None)
    dm, _ = depth_estimator.get_depth_map()
    if dm is None:
        return jsonify({"ok": False, "error": "DepthEstimator nicht bereit"}), 503

    # 2) Semantische Segmentierung (SegFormer ADE20K DirectML)
    pan = getattr(vision_tracker, "_panoptic", None)
    a_map, a_list = None, None
    if pan is not None and getattr(pan, "ready", False):
        _cmask, a_map, _obs = pan.segment_frame(bgr, max_obstacles=0)
        a_list = getattr(pan, "aerial_list", None)

    # 3) Head-YOLO (480px Native-Kacheln) + M1 YOLO-Detektor direkt auf dem Foto
    h_img, w_img = bgr.shape[:2]
    head_boxes_norm = []
    try:
        pc_ext = getattr(vision_tracker, "_pc_extractor", None)
        hy = getattr(pc_ext, "head_yolo", None) if pc_ext is not None else None
        if hy is not None and getattr(hy, "available", False):
            raw_heads = hy.detect_heads(bgr)
            for item in raw_heads or []:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    ux, vy = float(item[0]), float(item[1])
                    if ux > 1.5 or vy > 1.5:
                        cxn, cyn = ux / float(max(1, w_img)), vy / float(max(1, h_img))
                    else:
                        cxn, cyn = ux, vy
                    r_w, r_h = 0.008, 0.012
                    head_boxes_norm.append((max(0.0, cxn - r_w), max(0.0, cyn - r_h), min(1.0, cxn + r_w), min(1.0, cyn + r_h)))
    except Exception:
        pass

    yolo_objs = []
    try:
        if getattr(vision_tracker, "_onnx_seg", None) is not None:
            raw_dets = vision_tracker._onnx_seg.predict(bgr, conf_thresh=0.20, iou_thresh=0.45, max_det=140)
            for idx_b, det in enumerate(raw_dets or []):
                if isinstance(det, dict) and det.get("bbox_norm"):
                    lbl = str(det.get("label", "person")).lower()
                    bn = det["bbox_norm"]
                    if lbl == "head":
                        head_boxes_norm.append((float(bn[0]), float(bn[1]), float(bn[2]), float(bn[3])))
                    yolo_objs.append({
                        "id": idx_b + 1,
                        "label": lbl,
                        "conf": float(det.get("conf", 0.5)),
                        "bbox_norm": [float(bn[0]), float(bn[1]), float(bn[2]), float(bn[3])],
                    })
        elif getattr(vision_tracker, "_model", None) is not None:
            res = vision_tracker._model.predict(bgr, conf=0.22, imgsz=960, verbose=False)[0]
            if res.boxes is not None:
                names = res.names or {}
                xyxyn = res.boxes.xyxyn.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for idx_b, (b_xy, cid) in enumerate(zip(xyxyn, clss)):
                    lbl = str(names.get(int(cid), "person")).lower()
                    if lbl == "head":
                        head_boxes_norm.append((float(b_xy[0]), float(b_xy[1]), float(b_xy[2]), float(b_xy[3])))
                    yolo_objs.append({
                        "id": idx_b + 1,
                        "label": lbl,
                        "bbox_norm": [float(b_xy[0]), float(b_xy[1]), float(b_xy[2]), float(b_xy[3])],
                    })
    except Exception:
        pass

    # 4) Echte 3D-JSON-Rekonstruktion aus diesem Foto (merge=False -> 100 % rein aus Foto!)
    # Alte Demo-Kameras entfernen, nur die Foto-Kamera zeigen
    for old_c in list(camera_hub.list_cameras()):
        camera_hub.remove_camera(old_c.cam_id)

    rec_res = unified_map_3d.reconstruct_from_frame(
        cam_id="photo_cam",
        depth_map=dm,
        aerial_map=a_map,
        aerial_list=a_list,
        camera_enu=(0.0, 0.0, alt_m),
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        fov_h_deg=fov_h_deg,
        aspect_wh=w_img / max(1.0, float(h_img)),
        yolo_objects=yolo_objs,
        head_boxes_norm=head_boxes_norm,
        merge=False,
        source_label=f"photo:{src_name}",
    )

    out_json = BASE_DIR / "dataset" / "photo_3d_map.json"
    saved_bytes = unified_map_3d.save_to_file(out_json)
    rec_res["saved_json"] = "dataset/photo_3d_map.json"
    rec_res["json_bytes"] = saved_bytes
    rec_res["head_yolo_detections"] = len(head_boxes_norm)
    rec_res["yolo_detections"] = len(yolo_objs)
    return jsonify(rec_res)


@app.route("/api/camera_pose", methods=["GET", "POST"])
def api_camera_pose():
    """
    Feste Kamerapose für Video/Mast-Kameras (Höhe über Boden, Neigung, Bildwinkel).
    GET  → aktive Pose + Quelle ('fixed' = verlässlich, 'auto' = grob geschätzt).
    POST {"height_m": 12, "pitch_deg": -5.6, "fov_h_deg": 72}  → Pose setzen (Karte wird neu aufgebaut).
    POST {"auto": true}                                        → zurück zur Selbstschätzung.
    """
    ext = vision_tracker._pc_extractor
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if data.get("auto"):
            ext.clear_fixed_pose()
        else:
            try:
                h = float(data["height_m"])
                p = float(data["pitch_deg"])
                f = float(data.get("fov_h_deg", 72.0))
            except Exception:
                return jsonify({"ok": False, "error": "height_m und pitch_deg erforderlich"}), 400
            if not (2.0 <= h <= 150.0 and -89.0 <= p <= 5.0 and 20.0 <= f <= 140.0):
                return jsonify({"ok": False, "error": "Werte außerhalb plausibler Grenzen"}), 400
            ext.set_fixed_pose(h, p, f)
        vision_tracker.terrain.reset()
    return jsonify({"ok": True, "pose": ext.pose_info(), "terrain": vision_tracker.terrain.stats()})


@app.route("/api/map3d_lite/live", methods=["POST"])
def api_map3d_lite_live():
    """Beendet Foto-Modus und baut die 3D-Karte wieder live aus Drohne/Simulator auf."""
    unified_map_3d.demo_sim_enabled = False
    unified_map_3d.clear_all("live_drone_perception")
    for old_c in list(camera_hub.list_cameras()):
        if old_c.cam_id == "photo_cam":
            camera_hub.remove_camera("photo_cam")
    return jsonify({"ok": True, "source": "live_drone_perception"})


@app.route("/api/map3d_lite/geo_mode", methods=["POST"])
def api_map3d_lite_geo_mode():
    """Schaltet zwischen orientierten schraegen 3D-Fassaden (RANSAC) und rohen 2x2m-Voxeln um."""
    data = request.get_json(silent=True) or {}
    oriented = bool(data.get("oriented", True))
    res = unified_map_3d.set_geometry_mode(oriented)
    return jsonify(res)


@app.route("/api/map3d_lite/reconstruct_ai", methods=["POST"])
def api_map3d_lite_reconstruct_ai():
    """
    2-Stufen-3D-Szenen-Rekonstruktion per DeepSeek Tool-Calling:
    1. Extrahiert gemessene schraege Fassaden-Linien (Depth Anything V2 + SegFormer + RANSAC).
    2. DeepSeek baut daraus per Tool-Calling saubere, rotierte 3D-Gebaeudekoerper, Buden & Landmarks.
    """
    from scene_reconstructor_3d import SceneReconstructor3D

    extra_ctx: Dict[str, Any] = {}
    with state.lock:
        yolo_objs = list(state.yolo_objects) if state.yolo_objects else []
        extra_ctx["video_source_mode"] = state.video_source_mode
        extra_ctx["yolo_object_count"] = len(yolo_objs)
    try:
        extra_ctx["camera_pose"] = vision_tracker._pc_extractor.pose_info()
    except Exception:
        pass

    reconstructor = SceneReconstructor3D()
    res = reconstructor.reconstruct(unified_map_3d, extra_context=extra_ctx)
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/map3d_lite/reconstruct_reset", methods=["POST"])
def api_map3d_lite_reconstruct_reset():
    """Setzt die KI-3D-Rekonstruktion zurueck auf laufende lokale RANSAC-Fassaden-Geometrie."""
    res = unified_map_3d.clear_ai_reconstruction()
    return jsonify(res)


@app.route("/api/map3d_lite/load", methods=["POST"])
def api_map3d_lite_load():
    """Laedt eine gespeicherte `augustus_map3d_lite_v1`-JSON-Karte sofort in den 3D-Viewer."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "JSON-Body erwartet"}), 400
    res = unified_map_3d.load_lite_json(data)
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/map3d_lite/demo", methods=["POST"])
def api_map3d_lite_demo():
    """Schaltet den Multi-Kamera-Weihnachtsmarkt-Demo-Puls im 3D-Tab an/aus."""
    data = request.get_json(silent=True) or {}
    enabled = bool(data.get("enabled", True))
    unified_map_3d.demo_sim_enabled = enabled
    if enabled:
        unified_map_3d.load_default_christmas_market_static()
        unified_map_3d.step_demo_market()
    return jsonify({"ok": True, "demo": unified_map_3d.demo_sim_enabled})


@app.route("/api/cameras", methods=["GET", "POST"])
def api_cameras():
    """Prio 1: Multi-Kamera-RTSP/ONVIF-Verwaltung (feste 4K-Kameras, PTZ, Drohne)."""
    if request.method == "GET":
        return jsonify(camera_hub.get_status())
    data = request.get_json(silent=True) or {}
    cid = str(data.get("cam_id") or "").strip()
    if not cid:
        return jsonify({"ok": False, "error": "cam_id fehlt"}), 400
    pose = data.get("pose_enu_m") or [0.0, 0.0, 12.0]
    cfg = CameraConfig(
        cam_id=cid,
        name=str(data.get("name") or cid),
        kind=str(data.get("kind") or "fixed_4k"),
        pose_enu_m=(float(pose[0]), float(pose[1]), float(pose[2])),
        yaw_deg=float(data.get("yaw_deg", 0.0)),
        pitch_deg=float(data.get("pitch_deg", -35.0)),
        fov_h_deg=float(data.get("fov_h_deg", 70.0)),
        max_range_m=float(data.get("max_range_m", 65.0)),
        rtsp_url=str(data.get("rtsp_url") or ""),
        onvif_host=str(data.get("onvif_host") or ""),
        zoom_x=float(data.get("zoom_x", 1.0)),
        enabled=bool(data.get("enabled", True)),
    )
    out = camera_hub.upsert_camera(cfg, start_rtsp=bool(data.get("start_rtsp", False)))
    return jsonify({"ok": True, "camera": out})


@app.route("/api/ptz/goto", methods=["POST"])
def api_ptz_goto():
    """Schwenkt die aktive PTZ-Kamera manuell auf eine 3D-Bodenkoordinate (Klick in der 3D-Karte)."""
    data = request.get_json(silent=True) or {}
    e_m = float(data.get("e_m", 0.0))
    n_m = float(data.get("n_m", 0.0))
    zoom_x = float(data["zoom_x"]) if data.get("zoom_x") is not None else None
    hold_s = float(data.get("hold_s", 12.0))
    res = ptz_scheduler.manual_goto(e_m, n_m, zoom_x=zoom_x, hold_s=hold_s)
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/ptz/auto", methods=["POST"])
def api_ptz_auto():
    """Aktiviert/deaktiviert den deterministischen Risiko*Unsicherheit*Alter PTZ-Scheduler."""
    data = request.get_json(silent=True) or {}
    return jsonify({"ok": True, "ptz": ptz_scheduler.set_auto(bool(data.get("enabled", True)))})


@app.route("/api/situation/units", methods=["POST"])
def api_situation_units():
    """Einsatzkraft manuell setzen/verschieben oder Status (free/dispatched/busy) ändern."""
    data = request.get_json(silent=True) or {}
    uid = str(data.get("id") or "").strip()
    if not uid:
        return jsonify({"ok": False, "error": "unit 'id' fehlt"}), 400
    enu_raw = data.get("enu_m")
    enu_t = (float(enu_raw[0]), float(enu_raw[1])) if isinstance(enu_raw, list) and len(enu_raw) >= 2 else None
    units = situation_map.update_unit(
        unit_id=uid,
        status=data.get("status"),
        enu_m=enu_t,
        lat=data.get("lat"),
        lon=data.get("lon"),
        role=data.get("role"),
    )
    return jsonify({"ok": True, "units": units})


@app.route("/api/decisions", methods=["GET"])
def api_decisions():
    """LJ6: Offene Leitstellen-Vorschläge, Modus & Jev-Verbindungsstatus."""
    return jsonify(decision_engine.get_dashboard_state())


@app.route("/api/decisions/mode", methods=["POST"])
def api_decisions_mode():
    data = request.get_json(silent=True) or {}
    return jsonify(decision_engine.set_mode(str(data.get("mode") or "rules_only")))


@app.route("/api/decisions/<decision_id>/confirm", methods=["POST"])
def api_decision_confirm(decision_id: str):
    """LJ6/LJ7: Mensch bestätigt Einsatzvorschlag -> Einheit auf dispatched + Audit-Log."""
    data = request.get_json(silent=True) or {}
    res = decision_engine.resolve_proposal(
        decision_id, "confirmed", operator_note=str(data.get("note") or ""), situation_map=situation_map
    )
    if res.get("ok"):
        d = res["decision"]
        state.log_qwen(f"[LEITSTELLE BESTÄTIGT] {decision_id} -> Einheit {d.get('einheit')} entsendet.")
    return jsonify(res)


@app.route("/api/decisions/<decision_id>/reject", methods=["POST"])
def api_decision_reject(decision_id: str):
    """LJ6/LJ7: Mensch verwirft Einsatzvorschlag -> Audit-Log (Fehlalarm-Auswertung)."""
    data = request.get_json(silent=True) or {}
    res = decision_engine.resolve_proposal(
        decision_id, "rejected", operator_note=str(data.get("note") or ""), situation_map=situation_map
    )
    if res.get("ok"):
        state.log_qwen(f"[LEITSTELLE VERWORFEN] {decision_id}")
    return jsonify(res)


@app.route("/api/decisions/metrics", methods=["GET"])
def api_decisions_metrics():
    """LJ7: Auswertungskennzahlen aus logs/decisions.jsonl."""
    return jsonify(decision_engine.compute_audit_metrics())


@app.route("/api/world_map/clear", methods=["POST"])
def api_world_map_clear():
    return jsonify(state.world_model.clear_map())


@app.route("/api/world/intelligence", methods=["GET"])
def api_world_intelligence():
    """Overwatch-Weltverständnis: kartierte Fläche, UGV-Befahrbarkeit, LZs, Orts-Graph & Frontiers."""
    return jsonify(state.world_model.get_world_intelligence())


@app.route("/api/world/graph", methods=["GET"])
def api_world_graph():
    """Semantischer topologischer Orts-Graph (Straßen, Kreuzungen, LZs, Gebäudeblöcke, Engstellen & Kanten)."""
    return jsonify(state.world_model.build_place_graph())


@app.route("/api/sim/eval_gt", methods=["GET"])
def api_sim_eval_gt():
    """NUR für metrics.py / scenario_runner.py zur RMS-Auswertung (wird NIEMALS in den Flug-Stack gespeist!)."""
    return jsonify(airsim_bridge.get_ground_truth_pose())


@app.route("/api/sim/realism", methods=["POST"])
def api_sim_realism():
    """Phase 1.1: Schaltet SIM_REALISM, RNG-Seed & AirSim-Wind für reproduzierbare Szenario-Läufe."""
    data = request.get_json(silent=True) or {}
    wind = data.get("wind_mps")
    wind_t = tuple(wind) if (isinstance(wind, list) and len(wind) == 3) else None
    return jsonify(
        airsim_bridge.set_realism_config(
            sim_realism=data.get("sim_realism"),
            seed=data.get("seed"),
            wind_mps=wind_t,
        )
    )


@app.route("/api/competence", methods=["GET"])
def api_competence():
    return jsonify(competence_monitor.get_status())


@app.route("/api/episodes", methods=["GET"])
def api_episodes():
    return jsonify({"episodes": episodic_memory.recent_episodes(limit=25), "summary": episodic_memory.prompt_summary()})


@app.route("/api/fleet", methods=["GET"])
def api_fleet():
    if fleet_manager is None:
        return jsonify({"enabled": False, "vehicles": [], "open_tasks": []})
    return jsonify({"enabled": True, **fleet_manager.get_status()})


@app.route("/api/fleet/allocate", methods=["POST"])
def api_fleet_allocate():
    if fleet_manager is None:
        return jsonify({"ok": False, "error": "FLEET_ENABLED=0 (Flotte deaktiviert)."}), 400
    data = request.get_json(silent=True) or {}
    fleet_manager.generate_tasks()
    res = fleet_manager.allocate(execute_live=bool(data.get("execute_live", False)))
    return jsonify({"ok": True, "assignments": res, "fleet": fleet_manager.get_status()})


@app.route("/api/fleet/priorities", methods=["POST"])
def api_fleet_priorities():
    if fleet_manager is None:
        return jsonify({"ok": False, "error": "FLEET_ENABLED=0 (Flotte deaktiviert)."}), 400
    data = request.get_json(silent=True) or {}
    return jsonify(fleet_manager.set_task_priorities(data))


@app.route("/api/skills/promote", methods=["POST"])
def api_skills_promote():
    data = request.get_json(silent=True) or {}
    return jsonify(
        skill_gatekeeper.promote_to_live(
            name=str(data.get("name", "")),
            human_approved=bool(data.get("human_approved", False)),
        )
    )


@app.route("/api/review", methods=["GET"])
def api_review_list():
    if hard_miner is None:
        return jsonify({"enabled": False, "pending": [], "total_saved": 0})
    return jsonify({"enabled": True, "pending": hard_miner.list_pending_reviews(limit=30), "total_saved": hard_miner.saved_count})


@app.route("/api/review/<stem>", methods=["POST"])
def api_review_mark(stem: str):
    if hard_miner is None:
        return jsonify({"ok": False, "error": "HARD_MINING=0"}), 400
    data = request.get_json(silent=True) or {}
    return jsonify(hard_miner.mark_review(stem, approved=bool(data.get("approved", True)), corrected_label=data.get("corrected_label")))


@app.route("/api/world/plan", methods=["POST"])
def api_world_plan():
    """Lokaler 2D/2.5D-A*-Routenplaner für Boden-UGV, Scout-Subdrohne oder Overwatch-UAV."""
    data = request.get_json(silent=True) or {}
    agent_type = str(data.get("agent_type", "ugv"))
    preset = str(data.get("preset", "best_landing_zone"))
    lm_id = data.get("target_landmark_id")
    t_enu = data.get("target_enu")
    cruise_alt = float(data.get("cruise_alt_m", 10.0))
    return jsonify(
        state.world_model.plan_route(
            agent_type=agent_type,
            target_enu=tuple(t_enu) if (isinstance(t_enu, list) and len(t_enu) >= 2) else None,
            target_landmark_id=int(lm_id) if lm_id is not None else None,
            preset=preset,
            cruise_alt_m=cruise_alt,
        )
    )


@app.route("/api/vision/sahi", methods=["POST", "GET"])
def api_vision_sahi():
    data = request.get_json(silent=True) or {}
    tile_size = int(data.get("tile_size", 640))
    overlap = float(data.get("overlap", 0.20))
    return jsonify(vision_tracker.sahi_inspect_frame(tile_size=tile_size, overlap=overlap))


@app.route("/api/notes", methods=["GET"])
def api_notes():
    return jsonify({"notes": vault.list_notes()})


@app.route("/api/note", methods=["GET"])
def api_note():
    rel_path = request.args.get("path", "")
    if not rel_path:
        return jsonify({"error": "path fehlt"}), 400
    try:
        return jsonify({"path": rel_path, "content": vault.read_note(rel_path)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


def main() -> None:
    parser = argparse.ArgumentParser(description="Mavic Companion 4-Layer Harness UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    print(
        f"Mavic Pro Overwatch Cockpit (Layer 0 + DirectML Vision + Python-Skills + {MODEL_NAME}) "
        f"läuft auf http://{args.host}:{args.port}",
        flush=True,
    )
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
