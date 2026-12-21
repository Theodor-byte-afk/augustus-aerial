"""
Schicht 6 — Schlanker Augustus v2 Leitstand-Server (`augustus/command/server.py`)
=================================================================================
Durchgehender Minimalpfad über alle 6 Schichten — komplett ohne Drohnen-Altlasten
(kein AirSimBridge, kein CARLA, kein flight_skills, kein drone_harness):
  1. Sensor (Video/RTSP/Webcam/optional Drohne) + Laser-Messpunkte
  2. Wahrnehmung (VisDrone-YOLO11s + HeadYOLO + P2PNet + M3 Pose)
  3. Raum (Laser-Eichung + metrische 3D-Punktwolke + UnifiedMap3D)
  4. Lage (Dichte Pers./m², Fluss, Helbing-Turbulenz, feste Regel-Vorschläge)
  5. Assistenz (rein beratendes Lage-Briefing, nie Alarmauslösung)
  6. Leitstand (20+ FPS Live-Heatmap-Stream, 3D-Karte JSON, Freigabe/Verwerfen, Audit-Log)
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, stream_with_context

from augustus.assistant.advisor import SituationAdvisor
from augustus.assistant.jev_triage import JevBottleneckDecisionLayer
from augustus.command.audit import AnonymousAuditLogger
from augustus.contracts import AlertProposal, LaserPoint, SituationSnapshot, SpatialFrame
from augustus.perception.pipeline import PerceptionPipeline
from augustus.sensors.camera_source import RtspCameraSensor, VideoFileSensor
from augustus.sensors.laser_sim import SimulatedWorldSensorRig, enu_to_wgs84
from augustus.situation.bottleneck import BottleneckMonitor
from augustus.situation.engine import SituationEngine
from augustus.spatial.projector import SpatialProjector
from crowd_physics import CrowdPhysicsEngine


class AugustusV2Runtime:
    """Entkoppelte 6-Schichten-Laufzeit: 20+ FPS Live-Display + asynchroner KI-Worker."""

    def __init__(
        self,
        video_path: Optional[Path] = None,
        rtsp_url: Optional[str] = None,
        enable_ai: bool = True,
        audit_path: Path = Path("logs/v2_audit.jsonl"),
    ) -> None:
        self.video_path = self._resolve_video(video_path) if not rtsp_url else None
        if rtsp_url:
            self.sensor: Any = RtspCameraSensor(rtsp_url=rtsp_url, cam_id="reolink_e1_zoom")
        elif self.video_path:
            self.sensor = VideoFileSensor(self.video_path, cam_id="cam_main", realtime=True)
        else:
            self.sensor = None
        self.perception = PerceptionPipeline(enable_yolo=enable_ai, enable_heads=enable_ai, enable_pose=enable_ai)
        self.spatial = SpatialProjector(cell_size_m=2.0)
        self._world_rig: Optional[SimulatedWorldSensorRig] = None
        self._laser_meta: List[Dict[str, Any]] = []
        self.situation = SituationEngine(cell_size_m=2.0)
        if self.video_path is not None:
            self._apply_blender_sim_defaults(self.video_path)
        self.bottleneck = BottleneckMonitor()
        self.advisor = SituationAdvisor()
        self.audit = AnonymousAuditLogger(log_path=audit_path)
        # Cloud-Aufrufe (DeepSeek) im KI-Takt standardmäßig AUS (100 % lokal, kein 8s-Blockieren im Ernstfall!)
        self.jev_layer = JevBottleneckDecisionLayer(audit_logger=self.audit, enable_deepseek_second_opinion=False)
        self._last_bn_decision: Dict[str, Any] = self.jev_layer.last_decision
        self.dismiss_cooldown_s: float = 600.0  # 10 Min. Sperrzeit für verworfene Ereignisse
        self._dismissed_meta: Dict[str, Dict[str, float]] = {}
        self.allowed_video_dir: Path = Path("dataset/test_videos").resolve()

        self.running = False
        self.heatmap_enabled = True
        self.pointcloud_enabled = True
        self.debug_ids_enabled = True
        self.pose_check_enabled = True
        self.coupled_skeleton_only = False
        self._sensor_epoch = 0
        self._fast_pose: Any = None
        self._fast_pose_loaded = False
        self._wide_pose: Any = None
        self._wide_pose_loaded = False
        self._live_pose_next_id = 1
        self._live_pose_tracks: Dict[int, Dict[str, Any]] = {}
        self._reolink_cred: Optional[Tuple[str, str, str]] = None
        self._lock = threading.Lock()
        self._cap_cond = threading.Condition(self._lock)
        self._frame_cond = threading.Condition(self._lock)

        self._latest_sf: Any = None
        self._latest_sim_pf: Any = None
        self._latest_sim_gt: Dict[str, Any] = {}
        self._sim: Any = None
        # Standardmäßig ALLE echten Tracking-Modelle (M1 VisDrone, M2 HeadYOLO, M2b P2PNet, M3 Pose) auf die Simulation anwenden!
        self._sim_use_models: bool = True
        self._last_pf: Any = None
        self._latest_seq = 0
        self._latest_jpeg: Optional[bytes] = None
        self._jpeg_seq = 0
        self._display_fps = 0.0
        self._ai_hz = 0.0

        self._last_spatial: Optional[SpatialFrame] = None
        self._last_situation: SituationSnapshot = SituationSnapshot(ts_wall=time.time(), cam_id="cam_main")
        self._proposals: Dict[str, AlertProposal] = {}
        self._event_log: List[Dict[str, str]] = []
        self._t_disp: Optional[threading.Thread] = None
        self._t_ai: Optional[threading.Thread] = None

    def _apply_blender_sim_defaults(self, vp: Path) -> None:
        """Lädt Kamera-Pose, GPS, 3 LRF-Laserpunkte, 3D-Strukturen & SiteConfig aus `sites/<stem>.json` oder `traj_*.json`."""
        site_json = Path(f"sites/{vp.stem}.json")
        if site_json.exists():
            cfg_path = site_json
        elif vp.stem.startswith("sim_blender_"):
            sc = vp.stem.replace("sim_blender_", "")
            cfg_path = Path(f"dataset/sim_blender/traj_{sc}.json")
        else:
            self._world_rig = None
            self._laser_meta = []
            return
        rig = SimulatedWorldSensorRig.from_blender_traj(cfg_path, width_px=1280, height_px=720)
        self._world_rig = rig
        if rig is None:
            return
        if site_json.exists():
            from augustus.spatial.site_config import SiteConfig
            self.situation.site = SiteConfig.load(site_json)
            # Bei realen/unkartierten Videos KEINE statischen JSON-Blöcke vorgeben:
            # Gebäude, Buden & Bäume werden live aus Video-Tiefe + Laser + Panoptic rekonstruiert!
            self.spatial.reset_scene_reconstruction()
        elif rig.static_blocks:
            self.spatial.map3d.apply_ai_reconstructed_blocks(rig.static_blocks, meta={"source": f"ref:{vp.stem}"})
        if self.sensor is not None:
            self.sensor.set_pose(rig.pose)
            lpts, meta = rig.sample_laser_points(noise_m=0.02)
            self.sensor.set_laser_points(lpts)
            self._laser_meta = meta

    def _log_ui_event(self, kind: str, text: str) -> None:
        rec = {"time": time.strftime("%H:%M:%S"), "kind": kind, "text": text}
        self._event_log.insert(0, rec)
        if len(self._event_log) > 30:
            self._event_log = self._event_log[:30]

    def _merge_proposal_locked(self, prop: AlertProposal) -> None:
        """
        Bündelt Vorschläge pro Ereignis-Key mit harten Sicherheitsgarantien:
          - Verworfene Ereignisse kehren nach Sperrzeit (`dismiss_cooldown_s`) ODER bei
            Eskalation (höhere Stufe / +30% Kennzahl) wieder als `pending` zurück.
          - Offene (`pending`) Vorschläge werden NIEMALS automatisch gelöscht!
        """
        key = prop.event_key or prop.proposal_id
        existing = self._proposals.get(key)
        now_ts = float(prop.ts_wall or time.time())
        if existing is not None:
            if existing.status == "dismissed":
                meta = self._dismissed_meta.get(key, {})
                elapsed = now_ts - float(meta.get("ts", existing.ts_wall))
                sev_rank = {"info": 0, "warn": 1, "critical": 2}
                escalated_sev = sev_rank.get(prop.severity, 0) > sev_rank.get(existing.severity, 0)
                old_dens = float(meta.get("density", 0.0))
                new_dens = float((prop.metrics or {}).get("max_density_pm2", 0.0))
                old_pers = float(meta.get("persons", 0.0))
                new_pers = float((prop.metrics or {}).get("near_persons", (prop.metrics or {}).get("hotspot_persons", 0.0)))
                escalated_val = (old_dens > 0.1 and new_dens >= old_dens * 1.30) or (old_pers >= 2.0 and new_pers >= old_pers * 1.30)

                if elapsed < self.dismiss_cooldown_s and not escalated_sev and not escalated_val:
                    return
                # Wieder vorschlagen (Sperrzeit abgelaufen oder Eskalation!)
                existing.status = "pending"
                existing.severity = prop.severity
                existing.title = prop.title
                existing.reason = prop.reason
                existing.metrics = dict(prop.metrics)
                existing.enu_m = prop.enu_m
                existing.ts_wall = now_ts
                existing.updated_count += 1
                why = "Sperrzeit abgelaufen" if elapsed >= self.dismiss_cooldown_s else "Eskalation"
                self._log_ui_event("WIEDERVORLAGE", f"{prop.title} ({why})")
                return

            existing.reason = prop.reason
            existing.metrics = dict(prop.metrics)
            existing.enu_m = prop.enu_m
            existing.ts_wall = now_ts
            existing.updated_count += 1
            if existing.severity != prop.severity and prop.severity == "critical":
                existing.severity = prop.severity
                existing.title = prop.title
                self._log_ui_event("ESKALATION", f"{prop.title} — Stufe auf KRITISCH geaendert")
            return

        prop.proposal_id = key
        prop.event_key = key
        self._proposals[key] = prop
        self._log_ui_event("VORSCHLAG", f"{prop.title}: {prop.reason}")

        # Aufräumen über 20 Einträge: NIEMALS offene (`pending`) Vorschläge löschen!
        while len(self._proposals) > 20:
            victim = next((k for k, p in self._proposals.items() if p.status == "dismissed"), None)
            if victim is None:
                victim = next((k for k, p in self._proposals.items() if p.status == "approved"), None)
            if victim is None:
                break  # Alle Einträge sind `pending` -> nichts löschen!
            self._proposals.pop(victim, None)

    def start_simulation(self, scenario: str = "engpass_stau", use_models: bool = True) -> Dict[str, Any]:
        from augustus.sim.crowd_sim import CrowdSim3D

        sim = CrowdSim3D(scenario=scenario)
        with self._lock:
            self._sim = sim
            self._sim_use_models = bool(use_models)
            self._latest_sim_pf = None
            self._latest_sim_gt = {}
            self._proposals.clear()
        self.spatial.laser_calibrator.reset()
        self.spatial._tracks.clear()
        self.spatial._track_skeletons.clear()
        self.spatial._veh_tracks.clear()
        self.spatial.map3d.clear_all(source_label=f"sim:{sim.scenario}")
        self.spatial.map3d.apply_ai_reconstructed_blocks(sim.static_blocks, meta={"source": f"jupedsim:{sim.scenario}"})
        self.situation.physics.reset()
        return {"ok": True, "scenario": sim.scenario, "use_models": self._sim_use_models, "home_gps": [sim.home_lat, sim.home_lon]}

    def stop_simulation(self) -> Dict[str, Any]:
        with self._lock:
            self._sim = None
            self._latest_sim_pf = None
            self._latest_sim_gt = {}
            self._proposals.clear()
        self.spatial.laser_calibrator.reset()
        self.spatial._tracks.clear()
        self.spatial._track_skeletons.clear()
        self.spatial._veh_tracks.clear()
        self.spatial.map3d.clear_all(source_label="live_video")
        self.situation.physics.reset()
        return {"ok": True, "mode": "video"}

    def select_video(self, video_path: Path, static_blocks: Optional[List[List[Any]]] = None) -> Dict[str, Any]:
        """Schaltet den laufenden Video-Sensor nahtlos auf ein Blender-3D-Szenario oder Real-Video um."""
        vp = Path(video_path)
        if not vp.exists():
            return {"ok": False, "error": f"Video nicht gefunden: {vp}"}
        old_sensor = self.sensor
        new_sensor = VideoFileSensor(vp, cam_id=vp.stem[:20], realtime=True)
        with self._lock:
            self._sim = None
            self._latest_sim_pf = None
            self._latest_sim_gt = {}
            self._proposals.clear()
            self.sensor = new_sensor
            self.video_path = vp
        if old_sensor is not None:
            try:
                old_sensor.close()
            except Exception:
                pass
        self.spatial.laser_calibrator.reset()
        self.spatial._tracks.clear()
        self.spatial._track_skeletons.clear()
        self.spatial._veh_tracks.clear()
        self.spatial.map3d.clear_all(source_label=f"video:{vp.stem}")
        self.spatial.reset_scene_reconstruction()
        if static_blocks:
            self.spatial.map3d.apply_ai_reconstructed_blocks(static_blocks, meta={"source": f"blender:{vp.stem}"})
        self._apply_blender_sim_defaults(vp)
        self.situation.physics.reset()
        return {"ok": True, "video": str(vp), "name": vp.stem}

    def connect_rtsp(
        self,
        rtsp_url: str,
        cam_id: str = "reolink_e1_zoom",
        ptz_cred: Optional[Tuple[str, str, str]] = None,
    ) -> Dict[str, Any]:
        """Schaltet den Live-Sensor epoch-sicher auf eine echte RTSP-Kamera (z. B. Reolink E1 Zoom) um."""
        url = str(rtsp_url).strip()
        if not url.lower().startswith("rtsp://"):
            return {"ok": False, "error": "Ungueltige RTSP-URL (muss mit rtsp:// beginnen)"}
        old_sensor = self.sensor
        new_sensor = RtspCameraSensor(rtsp_url=url, cam_id=cam_id)
        from augustus.spatial.site_config import SiteConfig

        with self._lock:
            self._sensor_epoch += 1
            self._sim = None
            self._latest_sf = None
            self._latest_sim_pf = None
            self._latest_sim_gt = {}
            self._proposals.clear()
            self._dismissed_meta.clear()
            self._world_rig = None
            self._laser_meta = []
            self._reolink_cred = ptz_cred
            self.pose_check_enabled = True
            self.debug_ids_enabled = True
            self._live_pose_tracks.clear()
            self._live_pose_next_id = 1
            self.sensor = new_sensor
            self.video_path = None
            self.spatial.laser_calibrator.reset()
            self.spatial._tracks.clear()
            self.spatial._track_skeletons.clear()
            self.spatial._veh_tracks.clear()
            self.spatial.map3d.clear_all(source_label=f"rtsp:{cam_id}")
            self.spatial.reset_scene_reconstruction()
            self.situation.site = SiteConfig(site_id=f"live_{cam_id}", name="Live-Kamera (unkalibriert)")
            self.situation.physics.reset()
            self._last_spatial = None
            self._last_situation = SituationSnapshot(ts_wall=time.time(), cam_id=cam_id, depth_calib_source="default", is_calibrated=False)
        if old_sensor is not None:
            try:
                old_sensor.close()
            except Exception:
                pass
        self._log_ui_event("KAMERA", f"Live-RTSP verbunden ({cam_id}, unkalibriert)")
        return {"ok": True, "cam_id": cam_id}

    def _get_active_pose_model(self) -> Tuple[Any, float]:
        """
        Wählt automatisch das beste Pose-Modell nach Kamera-Typ:
          - Reolink Live (Nahbereich): `yolo11n_pose_480.onnx` (6,7 ms -> 24 Hz Arme/Hände!)
          - Weitwinkel / Marktplatz-Video: `augustus_m3_pose_960.onnx` (960 px -> 20–25 Skelette + liegende Personen!)
        """
        is_live_cam = isinstance(self.sensor, RtspCameraSensor)
        if is_live_cam:
            if not self._fast_pose_loaded:
                self._fast_pose_loaded = True
                fast_p = Path("local_llm/models/augustus_pose/yolo11n_pose_480.onnx")
                if fast_p.exists():
                    try:
                        from situational_pose import SituationalPoseAnalyzer

                        fp = SituationalPoseAnalyzer(conf_thresh=0.22, model_path=fast_p)
                        if fp.available:
                            self._fast_pose = fp
                    except Exception:
                        self._fast_pose = None
            return self._fast_pose, 0.22
        if not self._wide_pose_loaded:
            self._wide_pose_loaded = True
            try:
                from situational_pose import SituationalPoseAnalyzer

                wp = SituationalPoseAnalyzer(conf_thresh=0.16)
                if wp.available:
                    self._wide_pose = wp
            except Exception:
                self._wide_pose = None
        return self._wide_pose, 0.16

    def ptz_command(self, op: str, speed: int = 24, duration_s: float = 0.35) -> Dict[str, Any]:
        """Sendet einen PTZ-Steuerbefehl (Left/Right/Up/Down/ZoomInc/ZoomDec/Stop) über Reolink HTTP-API (Port 80)."""
        if self._reolink_cred is None:
            return {"ok": False, "error": "Keine Reolink-Zugangsdaten aktiv (erst verbinden)"}
        ip, user, pw = self._reolink_cred
        allowed = {"Left", "Right", "Up", "Down", "ZoomInc", "ZoomDec", "Stop"}
        if op not in allowed:
            return {"ok": False, "error": f"Unbekannter PTZ-Befehl: {op}"}
        import json as _json
        import urllib.request as _req
        from urllib.parse import quote as _quote

        def _send(cmd_op: str) -> None:
            url = f"http://{ip}/cgi-bin/api.cgi?cmd=PtzCtrl&user={_quote(user)}&password={_quote(pw)}"
            body = _json.dumps([{"cmd": "PtzCtrl", "action": 0, "param": {"channel": 0, "op": cmd_op, "speed": int(speed)}}]).encode("utf-8")
            r = _req.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with _req.urlopen(r, timeout=2.0) as resp:
                resp.read()

        try:
            _send(op)
            if op != "Stop":
                def _auto_stop() -> None:
                    time.sleep(max(0.1, min(1.5, float(duration_s))))
                    try:
                        _send("Stop")
                    except Exception:
                        pass
                threading.Thread(target=_auto_stop, daemon=True).start()
            return {"ok": True, "op": op}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def get_sim_metrics(self) -> Dict[str, Any]:
        with self._lock:
            gt = dict(self._latest_sim_gt)
            sp = self._last_spatial
            sit = self._last_situation
            pf = self._last_pf
            active = self._sim is not None
            use_m = self._sim_use_models
        if not active or not gt:
            return {"active": False}
        est_p = sit.person_count
        gt_p = int(gt.get("gt_visible_heads", gt.get("gt_persons", 0)))
        true_s = float(gt.get("true_depth_scale", 1.75))
        est_s = float(sp.depth_scale) if sp is not None else 1.0
        m1_cnt = len(pf.detections) if pf is not None else 0
        hy_cnt = sum(1 for h in (pf.head_points if pf is not None else []) if h.source != "p2pnet" and h.source != "jupedsim_gt")
        p2p_cnt = sum(1 for h in (pf.head_points if pf is not None else []) if h.source == "p2pnet")
        m3_cnt = int((pf.pose_result or {}).get("count", 0)) if pf is not None else 0
        recall_pct = round(min(100.0, 100.0 * est_p / max(1, gt_p)), 1)
        return {
            "active": True,
            "tracking_mode": "models" if use_m else "gt",
            **gt,
            "est_persons": est_p,
            "count_abs_err": abs(est_p - gt_p),
            "recall_pct": recall_pct,
            "model_counts": {"m1_visdrone": m1_cnt, "m2_head_yolo": hy_cnt, "m2b_p2pnet": p2p_cnt, "m3_pose": m3_cnt},
            "est_max_density_pm2": sit.max_density_pm2,
            "est_depth_scale": round(est_s, 3),
            "depth_scale_err": round(abs(est_s - true_s), 3),
            "depth_calib_source": sit.depth_calib_source,
            "risk_level": sit.risk_level,
        }

    @staticmethod
    def _resolve_video(video_path: Optional[Path]) -> Optional[Path]:
        if video_path is not None and Path(video_path).exists():
            return Path(video_path)
        for cand in (
            Path("dataset/test_videos/christmas_market_aerial.mp4"),
            Path("dataset/test_videos/christmas_market_4k.mp4"),
        ):
            if cand.exists():
                return cand
        return None

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self._t_disp = threading.Thread(target=self._display_loop, daemon=True)
        self._t_ai = threading.Thread(target=self._ai_loop, daemon=True)
        self._t_disp.start()
        self._t_ai.start()

    def stop(self) -> None:
        self.running = False
        with self._cap_cond:
            self._cap_cond.notify_all()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self.sensor is not None:
            self.sensor.close()

    def _render_overlay(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        disp = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA) if w > 1280 else bgr.copy()
        dh, dw = disp.shape[:2]
        with self._lock:
            sp = self._last_spatial
            sit = self._last_situation
            pf = self._last_pf
            hm_on = self.heatmap_enabled
            pc_on = self.pointcloud_enabled
            dbg_ids = self.debug_ids_enabled
            props_snap = list(self._proposals.values())

        # 1) Kräftige Dichte-Heatmap + kleine Farblegende für den Sicherheitsdienst
        if hm_on and sp is not None and sp.persons:
            pts_hm = [{"u_norm": p.u_norm, "v_norm": p.v_norm} for p in sp.persons if p.hits >= 2]
            if pts_hm:
                CrowdPhysicsEngine.draw_density_heatmap(disp, pts_hm, alpha=0.48)
            # Farblegende unten links
            cv2.rectangle(disp, (10, dh - 30), (355, dh - 8), (11, 15, 20), -1)
            cv2.rectangle(disp, (16, dh - 24), (28, dh - 14), (80, 220, 100), -1)
            cv2.putText(disp, "<2", (32, dh - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (210, 220, 230), 1, cv2.LINE_AA)
            cv2.rectangle(disp, (56, dh - 24), (68, dh - 14), (40, 210, 245), -1)
            cv2.putText(disp, "2-4", (72, dh - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (210, 220, 230), 1, cv2.LINE_AA)
            cv2.rectangle(disp, (104, dh - 24), (116, dh - 14), (60, 75, 245), -1)
            cv2.putText(disp, ">4 P/m2  (2x2m Raster)", (120, dh - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (210, 220, 230), 1, cv2.LINE_AA)

        # 2) Markierte Warnzonen (Hotspot-Zelle + Fahrzeug-Warnzone)
        if sit.hotspot_uv and sit.hotspot_persons >= 4:
            hx = int(round(sit.hotspot_uv[0] * dw))
            hy = int(round(sit.hotspot_uv[1] * dh))
            h_col = (70, 90, 245) if sit.max_density_pm2 >= 4.0 else ((40, 175, 245) if sit.max_density_pm2 >= 2.5 else (63, 213, 232))
            cv2.circle(disp, (hx, hy), 38, h_col, 2, cv2.LINE_AA)
            h_lbl = (
                f"HOTSPOT {sit.max_density_pm2:.1f}/m2 ({sit.hotspot_persons}P)"
                if sit.is_calibrated
                else f"HOTSPOT ~{sit.hotspot_persons}P/Zelle (UNKALIBRIERT)"
            )
            cv2.rectangle(disp, (max(4, hx - 95), max(54, hy - 56)), (min(dw - 4, hx + 165), max(72, hy - 38)), (11, 15, 20), -1)
            cv2.putText(disp, h_lbl, (max(8, hx - 90), max(67, hy - 43)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, h_col, 1, cv2.LINE_AA)

        # 3) Stabil getrackte Fahrzeug-/Objekt-Boxen (mit rotem Warnrahmen falls in Fußgängerzone!)
        veh_alert_ids = {
            a.get("what", "") for a in (sit.active_alerts or []) if a.get("rule_id") == "R_VEHICLE_IN_PEDESTRIAN_ZONE"
        }
        if sp is not None and sp.vehicles:
            for v in sp.vehicles:
                bn = v.get("bbox_norm")
                if not bn or len(bn) < 4:
                    continue
                x1, y1 = int(float(bn[0]) * dw), int(float(bn[1]) * dh)
                x2, y2 = int(float(bn[2]) * dw), int(float(bn[3]) * dh)
                vid_s = str(v.get("track_id", "V"))
                in_alert = any(f"#{vid_s}" in w_txt for w_txt in veh_alert_ids)
                col_v = (70, 80, 248) if in_alert else ((45, 165, 220) if v.get("state") == "coasting" else (50, 200, 255))
                cv2.rectangle(disp, (x1, y1), (x2, y2), col_v, 3 if in_alert else 2)
                lbl_v = f"WARNUNG #{vid_s} {str(v.get('cls', 'OBJ')).upper()}" if in_alert else f"#{vid_s} {str(v.get('cls', 'OBJ')).upper()} {int(round(float(v.get('conf', 0.0)) * 100))}%"
                ty = max(58, y1 - 6)
                cv2.rectangle(disp, (x1, ty - 15), (min(dw - 2, x1 + len(lbl_v) * 7 + 10), ty + 3), (11, 15, 20), -1)
                cv2.putText(disp, lbl_v, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col_v, 1, cv2.LINE_AA)

        # 4) 24-Hz Live-Skelett im Display-Loop NUR beim 6.7-ms-480px-Modell (Live-Reolink)!
        #    Bei Weitwinkel-Videos (960px Pose) kommen die Skelette asynchron aus dem KI-Thread -> Video bleibt bei 24 FPS!
        _SKELETON_EDGES = (
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16),
            (0, 5), (0, 6), (0, 1), (0, 2), (1, 3), (2, 4),
        )
        show_skels = bool(self.pose_check_enabled)
        coupled_only = bool(self.coupled_skeleton_only)
        now_lp = time.monotonic()
        is_live_cam = isinstance(self.sensor, RtspCameraSensor)
        live_skels: List[Dict[str, Any]] = []
        if show_skels:
            if is_live_cam:
                fp, p_conf = self._get_active_pose_model()
                if fp is not None:
                    try:
                        res_fp = fp.analyze_roi(disp, roi_norm=(0.0, 0.0, 1.0, 1.0), conf_thresh=p_conf)
                        live_skels = res_fp.get("skeletons") or []
                    except Exception:
                        live_skels = []
            elif pf is not None and pf.pose_result:
                live_skels = pf.pose_result.get("skeletons") or []

        # Stabiler 24-Hz-Hungarian-ID-Tracker für (Kopf-Punkt #k + Skelett #k) -> feste Nummer bleibt auf derselben Person!
        if show_skels:
            from augustus.spatial.projector import _fast_optimal_assign

            obs_lp = []
            for sk in live_skels:
                kpts = sk.get("kpts_norm") or []
                if len(kpts) < 17:
                    continue
                su, sv = SpatialProjector._extract_skeleton_head_uv(sk)
                obs_lp.append((su, sv, kpts, str(sk.get("posture") or "normal")))

            ltids = list(self._live_pose_tracks.keys())
            m_t, m_o = set(), set()
            if ltids and obs_lp:
                cost_lp = np.full((len(ltids), len(obs_lp)), 1e6, dtype=np.float64)
                for ri, tid in enumerate(ltids):
                    tr = self._live_pose_tracks[tid]
                    for ci, (su, sv, _, _) in enumerate(obs_lp):
                        d_uv = ((su - tr["u"]) ** 2 + (sv - tr["v"]) ** 2) ** 0.5
                        if d_uv <= 0.14:
                            cost_lp[ri, ci] = d_uv / 0.14
                for ri, ci in _fast_optimal_assign(cost_lp, max_cost=1.0):
                    tid = ltids[ri]
                    su, sv, kpts, post = obs_lp[ci]
                    tr = self._live_pose_tracks[tid]
                    tr["u"] = 0.25 * tr["u"] + 0.75 * su
                    tr["v"] = 0.25 * tr["v"] + 0.75 * sv
                    tr["kpts"] = kpts
                    tr["posture"] = post
                    tr["ts"] = now_lp
                    tr["hits"] += 1
                    m_t.add(tid)
                    m_o.add(ci)

            # Abgelaufene 24-Hz-Tracks nach 1.0s ohne Skelett entfernen
            for tid in list(self._live_pose_tracks.keys()):
                if tid not in m_t and (now_lp - float(self._live_pose_tracks[tid]["ts"])) > 1.0:
                    del self._live_pose_tracks[tid]

            # Neue 24-Hz-Tracks anlegen
            for ci, (su, sv, kpts, post) in enumerate(obs_lp):
                if ci in m_o:
                    continue
                tid_new = self._live_pose_next_id
                self._live_pose_next_id += 1
                self._live_pose_tracks[tid_new] = {
                    "u": su,
                    "v": sv,
                    "kpts": kpts,
                    "posture": post,
                    "ts": now_lp,
                    "hits": 1,
                }

            # Zeichne jedes 1:1 gekoppelte Paar: Skelett #k + Kopf-Punkt #k + feste Nummer #k!
            for tid, tr in self._live_pose_tracks.items():
                if (now_lp - float(tr["ts"])) > 0.45:
                    continue
                kpts = tr["kpts"]
                is_med = tr["posture"] in ("lying", "slumped", "helper_circle")
                sk_col = (68, 68, 239) if tr["posture"] == "lying" else ((36, 158, 245) if is_med else (218, 198, 72))
                for a_i, b_i in _SKELETON_EDGES:
                    if float(kpts[a_i][2]) >= 0.25 and float(kpts[b_i][2]) >= 0.25:
                        p1 = (int(round(float(kpts[a_i][0]) * dw)), int(round(float(kpts[a_i][1]) * dh)))
                        p2 = (int(round(float(kpts[b_i][0]) * dw)), int(round(float(kpts[b_i][1]) * dh)))
                        cv2.line(disp, p1, p2, sk_col, 3 if is_med else 1, cv2.LINE_AA)
                for kp in kpts:
                    if float(kp[2]) >= 0.25:
                        cv2.circle(disp, (int(round(float(kp[0]) * dw)), int(round(float(kp[1]) * dh))), 2 if not is_med else 3, sk_col, -1, cv2.LINE_AA)
                hx_px, hy_px = int(round(float(tr["u"]) * dw)), int(round(float(tr["v"]) * dh))
                cv2.circle(disp, (hx_px, hy_px), 4 if not is_med else 5, sk_col if is_med else (232, 213, 63), -1, cv2.LINE_AA)
                if dbg_ids or is_med:
                    tag_m = " LIEGEND" if tr["posture"] == "lying" else (" NOTFALL" if is_med else "")
                    lbl_s = f"#{tid}{tag_m}"
                    lx, ly = min(dw - 120, hx_px + 8), max(28, hy_px - 6)
                    if is_med:
                        (tw, th), _ = cv2.getTextSize(lbl_s, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                        cv2.rectangle(disp, (lx - 4, ly - th - 4), (lx + tw + 5, ly + 4), (24, 24, 145) if tr["posture"] == "lying" else (24, 95, 165), -1)
                        cv2.putText(disp, lbl_s, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 247, 250), 1, cv2.LINE_AA)
                    else:
                        cv2.putText(disp, lbl_s, (lx + 1, ly + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (8, 10, 14), 2, cv2.LINE_AA)
                        cv2.putText(disp, lbl_s, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (232, 213, 63), 1, cv2.LINE_AA)

        # Weitere reine Kopfpunkte mit 24-FPS-Zwischenbild-Extrapolation (gleiten flüssig zwischen KI-Ticks!)
        if pc_on and (not coupled_only) and sp is not None:
            dt_ext = max(0.0, min(0.30, time.time() - float(sp.ts_wall)))
            placed_lbls: List[Tuple[int, int]] = []
            for p in sp.persons:
                if p.hits < 2 or (p.state == "coasting" and (p.hits < 3 or p.missed_s > 1.4)):
                    continue
                tr_raw = self.spatial._tracks.get(p.track_id)
                u_draw = p.u_norm + (float(tr_raw.get("vu", 0.0)) * dt_ext if tr_raw else 0.0)
                v_draw = p.v_norm + (float(tr_raw.get("vv", 0.0)) * dt_ext if tr_raw else 0.0)
                px = int(round(max(0.0, min(1.0, u_draw)) * dw))
                py = int(round(max(0.0, min(1.0, v_draw)) * dh))
                spd = (p.vx_ms ** 2 + p.vy_ms ** 2) ** 0.5
                col = (70, 80, 248) if p.posture == "lying" else ((145, 175, 110) if p.state == "coasting" else ((80, 255, 130) if spd >= 0.40 else (232, 213, 63)))
                cv2.circle(disp, (px, py), 2, col, -1, cv2.LINE_AA)
                if dbg_ids and all(abs(px - lx0) > 28 or abs(py - ly0) > 13 for lx0, ly0 in placed_lbls):
                    placed_lbls.append((px, py))
                    id_txt = f"#{p.track_id}"
                    lx, ly = min(dw - 30, px + 4), max(56, py - 3)
                    cv2.putText(disp, id_txt, (lx + 1, ly + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (8, 10, 14), 1, cv2.LINE_AA)
                    cv2.putText(disp, id_txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)

        # 5b) Abstandslaser-Messpunkte (LRF) dezent im Live-Bild markieren
        if self._laser_meta:
            for lm in self._laser_meta:
                lx = int(round(float(lm["u_norm"]) * dw))
                ly = int(round(float(lm["v_norm"]) * dh))
                c_lrf = (120, 245, 160)
                cv2.line(disp, (lx - 7, ly), (lx + 7, ly), c_lrf, 1, cv2.LINE_AA)
                cv2.line(disp, (lx, ly - 7), (lx, ly + 7), c_lrf, 1, cv2.LINE_AA)
                cv2.circle(disp, (lx, ly), 3, c_lrf, 1, cv2.LINE_AA)
                cv2.putText(disp, f"LRF {lm['distance_m']:.1f}m", (lx + 6, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, c_lrf, 1, cv2.LINE_AA)

        # 6) Sauberes Videobild ohne eingebrannte OpenCV-Kopfzeilen (HUD & Alarmbanner rendert das HTML-Leitstand-UI scharf!)
        return disp

    def _display_loop(self) -> None:
        frames = 0
        t0 = time.monotonic()
        target_dt = 1.0 / 24.0
        while self.running:
            lt0 = time.monotonic()
            with self._lock:
                active_sim = self._sim
            if active_sim is not None:
                sf, sim_pf, sim_gt = active_sim.step(substeps=2)
                with self._cap_cond:
                    self._latest_sf = sf
                    self._latest_sim_pf = sim_pf
                    self._latest_sim_gt = sim_gt
                    self._latest_seq += 1
                    self._cap_cond.notify_all()
            else:
                if self.sensor is None:
                    time.sleep(0.1)
                    continue
                sf = self.sensor.read_frame()
                if sf is None:
                    time.sleep(0.05)
                    continue
                with self._cap_cond:
                    self._latest_sf = sf
                    self._latest_sim_pf = None
                    self._latest_seq += 1
                    self._cap_cond.notify_all()

            disp = self._render_overlay(sf.frame_bgr)
            ok, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if ok:
                with self._frame_cond:
                    self._latest_jpeg = buf.tobytes()
                    self._jpeg_seq += 1
                    self._frame_cond.notify_all()

            frames += 1
            now = time.monotonic()
            if now - t0 >= 1.0:
                self._display_fps = frames / (now - t0)
                frames = 0
                t0 = now
            rem = target_dt - (time.monotonic() - lt0)
            if rem > 0.002:
                time.sleep(rem)

    def _ai_loop(self) -> None:
        last_seq = 0
        ticks = 0
        t0 = time.monotonic()
        while self.running:
            with self._cap_cond:
                while self.running and self._latest_seq == last_seq:
                    self._cap_cond.wait(timeout=0.25)
                if not self.running or self._latest_sf is None:
                    continue
                sf = self._latest_sf
                sim_pf = self._latest_sim_pf
                last_seq = self._latest_seq

            with self._lock:
                epoch_start = self._sensor_epoch
                use_models = self._sim_use_models
                prev_density = float(self._last_situation.max_density_pm2)
                # Bei Weitwinkel-Videos läuft 960px-Pose asynchron im KI-Thread (kein Bremsen des 24-FPS-Displays!);
                # bei Live-Reolink übernimmt 480px-Pose (6.7ms) direkt im 24-FPS-Display!
                pose_trig = bool(self.pose_check_enabled and not isinstance(self.sensor, RtspCameraSensor))
            if sim_pf is not None and not use_models:
                pf = sim_pf
            else:
                # 100 % echt: keine Blender-Geometrie-Tiefenkarte!
                # Schicht 2 berechnet Depth Anything V2 direkt auf dem RGB-Bild, Schicht 3 eicht nur per 3 LRF-Laserpunkten!
                rel_dm = sim_pf.depth_map_rel if sim_pf is not None else None
                if self._world_rig is not None and sf.laser_points:
                    lpts, meta = self._world_rig.sample_laser_points(noise_m=0.02)
                    sf.laser_points = lpts
                    self._laser_meta = meta
                pf = self.perception.process(
                    sf,
                    depth_map_rel=rel_dm,
                    density_hint_pm2=prev_density,
                    pose_trigger=pose_trig,
                    adaptive_schedule=True,
                )
            sp = self.spatial.project(pf)
            work = cv2.resize(sf.frame_bgr, (640, 360), interpolation=cv2.INTER_AREA)
            sit = self.situation.evaluate(sp, work_bgr=work, pose_counts=pf.pose_result.get("counts"))
            bn_metrics = self.bottleneck.measure(sp)
            # Kein synchroner Cloud-Call im KI-Takt (100 % lokal, kein Einfrieren im Ernstfall!)
            bn_dec, bn_prop = self.jev_layer.evaluate(bn_metrics, allow_deepseek=False)

            with self._lock:
                if epoch_start != self._sensor_epoch:
                    continue  # Quelle wurde gewechselt -> veralteten KI-Tick sauber verwerfen!
                self._last_pf = pf
                self._last_spatial = sp
                self._last_situation = sit
                self._last_bn_decision = bn_dec
                if bn_prop is not None:
                    bn_prop.event_key = "jev_engpass_aktiv"
                    bn_prop.proposal_id = "jev_engpass_aktiv"
                    self._merge_proposal_locked(bn_prop)
                for prop in sit.proposals:
                    self._merge_proposal_locked(prop)

            ticks += 1
            now = time.monotonic()
            if now - t0 >= 1.0:
                self._ai_hz = ticks / (now - t0)
                ticks = 0
                t0 = now

    def decide_proposal(self, proposal_id: str, decision: str, operator: str = "Leitstand-Operator") -> Optional[Dict[str, Any]]:
        if decision not in ("approved", "dismissed"):
            return None
        with self._lock:
            prop = self._proposals.get(proposal_id)
            if prop is None:
                return None
            prop.status = decision
            prop.decided_by = operator
            prop.decided_at = time.strftime("%H:%M:%S")
            prop.dispatched_to = "Einsatzleitung / Sektor-Team" if decision == "approved" else "Verworfen (kein Alarm)"
            out = prop.to_dict()
            if decision == "approved":
                self._log_ui_event("FREIGEGEBEN", f"{prop.title} — {prop.decided_by} -> {prop.dispatched_to}")
            else:
                self._dismissed_meta[proposal_id] = {
                    "ts": float(prop.ts_wall or time.time()),
                    "density": float((prop.metrics or {}).get("max_density_pm2", 0.0)),
                    "persons": float((prop.metrics or {}).get("near_persons", (prop.metrics or {}).get("hotspot_persons", 0.0))),
                }
                self._log_ui_event("VERWORFEN", f"{prop.title} — {prop.decided_by}")
        self.audit.log_event("proposal_decision", {"proposal": out, "decision": decision})
        return out


V2_DASHBOARD_HTML = """<!doctype html>
<html lang="de"><head><meta charset="utf-8"/>
<title>Augustus Aerial v2 — Leitstand</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root {
    --bg-0: #080c12;
    --bg-1: #0e141d;
    --bg-2: #141c27;
    --bg-3: #1b2534;
    --border: #202c3d;
    --border-hi: #2d3e56;
    --text-1: #eef2f7;
    --text-2: #94a3b8;
    --text-3: #64748b;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --crit: #ef4444;
    --mono: ui-monospace, 'Cascadia Code', 'Consolas', monospace;
  }
  * { box-sizing:border-box; }
  html, body { margin:0; padding:0; width:100%; height:100vh; overflow:hidden; background:var(--bg-0); color:var(--text-1); font-family:'Inter','Segoe UI',system-ui,-apple-system,sans-serif; font-size:13px; -webkit-font-smoothing:antialiased; }
  body { display:grid; grid-template-columns:minmax(0, 1fr) 388px; }
  .main { display:flex; flex-direction:column; border-right:1px solid var(--border); min-width:0; min-height:0; height:100vh; }
  .bar { height:52px; padding:0 16px; background:var(--bg-1); border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; gap:12px; flex-shrink:0; }
  .brand { display:flex; align-items:center; gap:9px; font-weight:700; font-size:13.5px; letter-spacing:0.06em; color:var(--text-1); }
  .live-dot { width:8px; height:8px; border-radius:50%; background:var(--ok); box-shadow:0 0 8px var(--ok); }
  .brand small { font-weight:500; font-size:11px; color:var(--text-3); letter-spacing:0.02em; }
  .seg { display:inline-flex; background:var(--bg-0); border:1px solid var(--border); border-radius:7px; padding:3px; gap:2px; }
  .seg .btn { border:none; background:transparent; color:var(--text-2); padding:5px 12px; border-radius:5px; font-family:inherit; font-size:12px; font-weight:600; letter-spacing:0.01em; }
  .seg .btn:hover { color:var(--text-1); background:rgba(255,255,255,0.04); }
  .seg .btn.active { background:var(--bg-3); color:var(--text-1); box-shadow:0 1px 2px rgba(0,0,0,0.35); }
  .bar-right { display:flex; align-items:center; gap:10px; }
  .status-pill { display:inline-flex; align-items:center; gap:8px; padding:5px 11px; border-radius:999px; font-size:11.5px; font-weight:600; font-family:var(--mono); border:1px solid var(--border-hi); background:var(--bg-2); color:var(--text-1); }
  .status-pill.normal { border-color:rgba(34,197,94,0.45); background:rgba(34,197,94,0.10); color:#86efac; }
  .status-pill.erhoeht { border-color:rgba(245,158,11,0.55); background:rgba(245,158,11,0.12); color:#fcd34d; }
  .status-pill.kritisch { border-color:rgba(239,68,68,0.65); background:rgba(239,68,68,0.16); color:#fca5a5; }
  .menu-wrap { position:relative; }
  .menu-pop { display:none; position:absolute; top:38px; right:0; width:235px; background:var(--bg-2); border:1px solid var(--border-hi); border-radius:8px; padding:8px; box-shadow:0 14px 32px rgba(0,0,0,0.55); z-index:900; flex-direction:column; gap:5px; }
  .menu-pop.open { display:flex; }
  .menu-pop .btn { width:100%; text-align:left; justify-content:space-between; display:flex; padding:7px 10px; font-size:12px; }
  .view { flex:1; min-height:0; display:none; align-items:center; justify-content:center; background:#05080c; overflow:hidden; position:relative; }
  .view.active { display:flex; }
  .view img { width:100%; height:100%; object-fit:contain; display:block; }
  .live-banner { position:absolute; top:12px; left:14px; right:14px; z-index:400; display:none; align-items:center; justify-content:space-between; gap:12px; padding:9px 14px; border-radius:8px; backdrop-filter:blur(10px); font-size:12.5px; font-weight:600; box-shadow:0 8px 24px rgba(0,0,0,0.45); }
  .live-banner.show { display:flex; }
  .live-banner.warn { background:rgba(30,22,10,0.88); border:1px solid rgba(245,158,11,0.65); color:#fde68a; }
  .live-banner.crit { background:rgba(42,12,16,0.90); border:1px solid rgba(239,68,68,0.75); color:#fecaca; }
  .live-meta { position:absolute; bottom:12px; right:14px; z-index:400; padding:5px 10px; border-radius:6px; background:rgba(8,12,18,0.78); backdrop-filter:blur(6px); border:1px solid rgba(255,255,255,0.08); font-family:var(--mono); font-size:11px; color:var(--text-2); }
  #map3dCanvas { width:100%; height:100%; display:block; cursor:grab; }
  #gpsMap { width:100%; height:100%; background:var(--bg-0); z-index:1; }
  #gpsFallbackCanvas { width:100%; height:100%; display:none; background:var(--bg-0); }
  .leaflet-tile-pane { filter: invert(92%) hue-rotate(180deg) brightness(88%) contrast(92%) saturate(75%); }
  .hud3d { position:absolute; top:12px; left:14px; z-index:500; font-family:var(--mono); font-size:11.5px; background:rgba(8,12,18,0.86); backdrop-filter:blur(8px); border:1px solid var(--border-hi); padding:6px 11px; border-radius:6px; color:var(--accent); }
  .gps-ctrl { position:absolute; top:12px; right:14px; z-index:500; display:flex; gap:5px; flex-wrap:wrap; background:rgba(8,12,18,0.86); backdrop-filter:blur(8px); border:1px solid var(--border-hi); padding:5px 7px; border-radius:7px; }
  .gps-legend { position:absolute; bottom:12px; left:14px; z-index:500; display:flex; gap:12px; align-items:center; font-family:var(--mono); font-size:11px; background:rgba(8,12,18,0.88); backdrop-filter:blur(8px); border:1px solid var(--border-hi); padding:6px 11px; border-radius:6px; color:var(--text-2); }
  .dot-lg { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; vertical-align:middle; }
  @keyframes gpsPulse { 0% { transform:scale(0.9); opacity:0.95; } 50% { transform:scale(1.45); opacity:0.45; } 100% { transform:scale(0.9); opacity:0.95; } }
  .gps-help-pin { width:18px; height:18px; border-radius:50%; background:rgba(239,68,68,0.92); border:2px solid #fff; box-shadow:0 0 12px #ef4444; animation:gpsPulse 1.2s infinite; }
  .gps-warn-pin { width:15px; height:15px; border-radius:50%; background:rgba(245,158,11,0.92); border:2px solid #fff; box-shadow:0 0 10px #f59e0b; animation:gpsPulse 1.4s infinite; }
  .side { padding:14px; height:100vh; overflow-y:auto; overflow-x:hidden; background:var(--bg-1); display:flex; flex-direction:column; gap:12px; }
  .side::-webkit-scrollbar, .prop-list::-webkit-scrollbar, .evlog::-webkit-scrollbar { width:6px; }
  .side::-webkit-scrollbar-thumb, .prop-list::-webkit-scrollbar-thumb, .evlog::-webkit-scrollbar-thumb { background:#243245; border-radius:3px; }
  .card { background:var(--bg-2); border:1px solid var(--border); border-radius:9px; padding:12px 13px; flex-shrink:0; }
  .card-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:9px; }
  .card h3 { margin:0; font-size:11px; font-weight:700; letter-spacing:0.08em; color:var(--text-2); text-transform:uppercase; }
  .count-pill { font-family:var(--mono); font-size:10.5px; font-weight:700; padding:2px 7px; border-radius:999px; background:var(--bg-3); color:var(--text-2); }
  .count-pill.has-open { background:rgba(245,158,11,0.18); color:#fcd34d; }
  .kpi-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  .kpi { background:var(--bg-1); border:1px solid var(--border); border-radius:7px; padding:9px 10px; }
  .kpi-lbl { font-size:10.5px; color:var(--text-3); text-transform:uppercase; letter-spacing:0.06em; margin-bottom:3px; }
  .kpi-val { font-family:var(--mono); font-size:17px; font-weight:700; color:var(--text-1); font-variant-numeric:tabular-nums; }
  .kpi-sub { font-size:11px; color:var(--text-2); margin-top:2px; font-family:var(--mono); }
  .kv { font-size:12.5px; line-height:1.55; color:var(--text-2); word-break:break-word; }
  .kv strong { color:var(--text-1); font-weight:600; }
  .btn { background:var(--bg-3); color:var(--text-1); border:1px solid var(--border-hi); padding:5px 10px; border-radius:6px; cursor:pointer; font-family:inherit; font-size:11.5px; font-weight:600; transition:all 0.12s ease; }
  .btn:hover { border-color:var(--accent); color:#fff; background:#223044; }
  .btn.active { border-color:var(--accent); color:var(--accent); background:rgba(56,189,248,0.12); }
  .btn-approve { background:rgba(34,197,94,0.16); border-color:rgba(34,197,94,0.55); color:#86efac; }
  .btn-approve:hover { background:rgba(34,197,94,0.28); border-color:#4ade80; color:#fff; }
  .btn-dismiss { background:transparent; border-color:var(--border-hi); color:var(--text-2); }
  .btn-dismiss:hover { background:rgba(148,163,184,0.12); color:var(--text-1); }
  .row { display:flex; gap:6px; flex-wrap:wrap; margin-top:8px; }
  .prop-list { max-height:330px; overflow-y:auto; display:flex; flex-direction:column; gap:8px; padding-right:2px; }
  .prop { border-left:3px solid var(--warn); padding:9px 10px; background:var(--bg-1); border-top:1px solid var(--border); border-right:1px solid var(--border); border-bottom:1px solid var(--border); border-radius:6px; }
  .prop.sev-critical { border-left-color:var(--crit); }
  .prop.approved { border-left-color:var(--ok); background:rgba(34,197,94,0.06); }
  .prop.dismissed { border-left-color:#475569; opacity:0.55; }
  .prop-title { font-size:12.5px; font-weight:700; color:var(--text-1); margin:4px 0 3px 0; }
  .prop-reason { font-size:11.5px; line-height:1.45; color:var(--text-2); }
  .badge { display:inline-block; padding:2px 6px; border-radius:4px; font-size:10px; font-weight:700; letter-spacing:0.05em; font-family:var(--mono); }
  .b-pend { background:rgba(245,158,11,0.18); color:#fcd34d; }
  .b-crit { background:rgba(239,68,68,0.20); color:#fca5a5; }
  .b-appr { background:rgba(34,197,94,0.18); color:#86efac; }
  .b-dism { background:rgba(100,116,139,0.20); color:#94a3b8; }
  .evlog { height:136px; flex-shrink:0; background:var(--bg-1); border-top:1px solid var(--border); padding:8px 16px; overflow-y:auto; }
  .evlog h4 { margin:0 0 6px 0; font-size:10.5px; font-weight:700; letter-spacing:0.08em; color:var(--text-3); text-transform:uppercase; }
  .evrow { display:grid; grid-template-columns:64px 92px minmax(0,1fr); gap:8px; align-items:baseline; padding:3px 0; border-bottom:1px solid rgba(255,255,255,0.04); font-size:11.5px; color:var(--text-2); }
  .ev-t { font-family:var(--mono); font-size:11px; color:var(--text-3); }
  .ev-k { font-family:var(--mono); font-size:10px; font-weight:700; padding:1px 5px; border-radius:3px; text-align:center; background:var(--bg-3); color:var(--text-2); }
  .ev-k.k-v { background:rgba(245,158,11,0.16); color:#fcd34d; }
  .ev-k.k-f { background:rgba(34,197,94,0.16); color:#86efac; }
  .sidetabs { display:grid; grid-template-columns:1fr 1fr; background:var(--bg-0); border:1px solid var(--border); border-radius:7px; padding:3px; gap:3px; flex-shrink:0; }
  .sidetabs .btn { border:none; background:transparent; color:var(--text-2); padding:6px; font-weight:600; border-radius:5px; }
  .sidetabs .btn.active { background:var(--bg-3); color:var(--text-1); }
  .sidepane { display:none; flex-direction:column; gap:12px; }
  .sidepane.active { display:flex; }
</style></head><body>
  <div class="main">
    <div class="bar">
      <div style="display:flex;align-items:center;gap:14px;">
        <div class="brand"><span class="live-dot"></span>AUGUSTUS <small>LEITSTAND v2</small></div>
        <div class="seg">
          <button class="btn active" id="tabLive" onclick="setView('live')">Live-Lage</button>
          <button class="btn" id="tab3d" onclick="setView('map3d')">3D-Karte</button>
          <button class="btn" id="tabGps" onclick="setView('gps')">GPS-Karte</button>
        </div>
      </div>
      <div class="bar-right">
        <span class="status-pill normal" id="topStatus">INITIALISIERE...</span>
        <div class="menu-wrap">
          <button class="btn" id="btnViewMenu" onclick="toggleViewMenu()">Ansicht ▾</button>
          <div class="menu-pop" id="viewMenu">
            <button class="btn active" id="btnPc" onclick="toggleOpt('pointcloud')">Pointcloud: AN</button>
            <button class="btn active" id="btnDbgIds" onclick="toggleOpt('debug_ids')">Track-IDs: AN</button>
            <button class="btn active" id="btnPose" onclick="toggleOpt('pose_check')">Skelette 24Hz: AN</button>
            <button class="btn" id="btnCoup" onclick="toggleOpt('coupled_only')">1:1 Skelett-Pflicht: AUS</button>
          </div>
        </div>
      </div>
    </div>
    <div class="view active" id="viewLive">
      <img id="liveImg" src="/api/v2/stream" alt="Live-Lagebild" onerror="setTimeout(()=>{this.src='/api/v2/stream?t='+Date.now();}, 800);"/>
      <div class="live-banner" id="liveBanner"><span id="liveBannerTxt"></span><span id="liveBannerMeta" style="font-family:var(--mono);font-size:11px;opacity:0.85;"></span></div>
      <div class="live-meta" id="liveMeta">LIVE · LÄDT...</div>
    </div>
    <div class="view" id="view3d">
      <canvas id="map3dCanvas"></canvas>
      <div class="hud3d" id="hud3d">3D-KARTE LAEDT...</div>
    </div>
    <div class="view" id="viewGps">
      <div id="gpsMap"></div>
      <canvas id="gpsFallbackCanvas"></canvas>
      <div class="hud3d" id="hudGps">GPS-KARTE LAEDT...</div>
      <div class="gps-ctrl">
        <button class="btn active" id="gpsBtnHeat" onclick="toggleGpsLayer('heat')">HEATMAP: AN</button>
        <button class="btn active" id="gpsBtnPers" onclick="toggleGpsLayer('persons')">PERSONEN: AN</button>
        <button class="btn active" id="gpsBtnHelp" onclick="toggleGpsLayer('help')">HILFE/NOTFÄLLE: AN</button>
        <button class="btn active" id="gpsBtnZones" onclick="toggleGpsLayer('zones')">ZONEN &amp; KAMERA: AN</button>
        <button class="btn" onclick="centerGpsMap()">ZENTRIEREN</button>
      </div>
      <div class="gps-legend">
        <span><i class="dot-lg" style="background:#22c55e"></i>&lt;2 P/m²</span>
        <span><i class="dot-lg" style="background:#f59e0b"></i>2–4 P/m²</span>
        <span><i class="dot-lg" style="background:#ef4444"></i>&gt;4 P/m²</span>
        <span><i class="dot-lg" style="background:#3fd5e8"></i>Person (anonym)</span>
        <span><i class="dot-lg" style="background:#f87171; border:1px solid #fff"></i>Hilfe / Notfall</span>
      </div>
    </div>
    <div class="evlog">
      <h4>Ereignis- &amp; Freigabeprotokoll (anonym, lokal)</h4>
      <div id="evLogBox">System gestartet — warte auf Ereignisse...</div>
    </div>
  </div>
  <div class="side">
    <div class="sidetabs">
      <button class="btn active" id="sideTabOps" onclick="setSideTab('ops')">LEITSTAND</button>
      <button class="btn" id="sideTabDev" onclick="setSideTab('dev')">DEMO / DEV</button>
    </div>
    <div class="sidepane active" id="paneOps">
      <div class="card">
        <div class="card-head">
          <h3>Lage-Übersicht</h3>
          <span class="count-pill" id="calibPill">—</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi"><div class="kpi-lbl">Personen</div><div class="kpi-val" id="kpiPers">--</div><div class="kpi-sub" id="kpiMov">-- bewegt</div></div>
          <div class="kpi"><div class="kpi-lbl">Max. Dichte</div><div class="kpi-val" id="kpiDens">--</div><div class="kpi-sub" id="kpiCell">2×2m Raster</div></div>
          <div class="kpi"><div class="kpi-lbl">Bewegungsfluss</div><div class="kpi-val" id="kpiFlow" style="font-size:14px;">--</div><div class="kpi-sub" id="kpiGpsSub">GPS aktiv</div></div>
          <div class="kpi"><div class="kpi-lbl">Aktiver Fokus</div><div class="kpi-val" id="kpiAlerts" style="font-size:14px;">RUHIG</div><div class="kpi-sub" id="kpiZoneSub">Keine Warnung</div></div>
        </div>
      </div>
      <div class="card">
        <div class="card-head">
          <h3>Regel-Vorschläge (Mensch entscheidet)</h3>
          <span class="count-pill" id="propCountPill">0 OFFEN</span>
        </div>
        <div id="proposalsBox" class="prop-list"><span style="color:var(--text-3)">Keine offenen Vorschläge.</span></div>
      </div>
      <div class="card">
        <div class="card-head"><h3>Engpass-Monitor &amp; Triage</h3></div>
        <div class="kv" id="bnBox">Lädt...</div>
      </div>
      <div class="card">
        <div class="card-head"><h3>Assistenz-Briefing (nur beratend)</h3></div>
        <div id="briefingBox" class="kv" style="margin-bottom:8px;">—</div>
        <button class="btn" onclick="loadBriefing()">Briefing erstellen</button>
      </div>
    </div>
    <div class="sidepane" id="paneDev">
      <div class="card">
        <h3>Reolink E1 Zoom (Live RTSP)</h3>
        <div class="kv" id="reolinkBox">Status: nicht verbunden</div>
        <div class="row">
          <input id="reoIp" placeholder="Kamera-IP (z.B. 192.168.178.50)" style="flex:1;min-width:130px;background:#0b0f14;color:#e8edf2;border:1px solid #2b3847;padding:4px 6px;border-radius:4px;font-family:monospace;font-size:11px;"/>
          <input id="reoPw" type="password" placeholder="Passwort (leer=Standard)" style="width:120px;background:#0b0f14;color:#e8edf2;border:1px solid #2b3847;padding:4px 6px;border-radius:4px;font-family:monospace;font-size:11px;"/>
        </div>
        <div class="row">
          <button class="btn" onclick="discoverReolink()">IM WLAN SUCHEN</button>
          <button class="btn active" onclick="connectReolink('main')">VERBINDEN (MAIN)</button>
          <button class="btn" onclick="connectReolink('sub')">SUB-STREAM</button>
        </div>
        <div class="row">
          <button class="btn" onclick="ptzMove('Left')">PTZ LINKS</button>
          <button class="btn" onclick="ptzMove('Right')">PTZ RECHTS</button>
          <button class="btn" onclick="ptzMove('Up')">HOCH</button>
          <button class="btn" onclick="ptzMove('Down')">RUNTER</button>
          <button class="btn" onclick="ptzMove('ZoomInc')">ZOOM +</button>
          <button class="btn" onclick="ptzMove('ZoomDec')">ZOOM -</button>
        </div>
      </div>
      <div class="card">
        <h3>Blender 3D-Videos (alle 4 KI-Modelle)</h3>
        <div class="kv" id="vidBox">Aktiv: Live-Video</div>
        <div class="row">
          <button class="btn active" onclick="loadVideo('dataset/test_videos/weihnachtsmarkt_real_ref.mp4')">REAL-REF MARKTPLATZ</button>
          <button class="btn" onclick="loadVideo('dataset/test_videos/sim_blender_weihnachtsmarkt_vollbetrieb.mp4')">3D WEIHNACHTSMARKT VOLL</button>
          <button class="btn" onclick="loadVideo('dataset/test_videos/sim_blender_engpass_stau.mp4')">3D ENGPASS</button>
          <button class="btn" onclick="loadVideo('dataset/test_videos/sim_blender_panik_flucht.mp4')">3D PANIK</button>
          <button class="btn" onclick="loadVideo('dataset/test_videos/sim_blender_fahrzeug_zufahrt.mp4')">3D FAHRZEUG</button>
          <button class="btn" onclick="loadVideo('dataset/test_videos/christmas_market_aerial.mp4')">STRIEZELMARKT</button>
        </div>
      </div>
      <div class="card">
        <h3>3D-Simulation (JuPedSim + GPS + Laser)</h3>
        <div class="kv" id="simBox">Modus: Live-Video</div>
        <div class="row">
          <button class="btn" onclick="startSim('engpass_stau')">ENGPASS-STAU</button>
          <button class="btn" onclick="startSim('gegenstrom')">GEGENSTROM</button>
          <button class="btn" onclick="startSim('panik_flucht')">PANIK-FLUCHT</button>
          <button class="btn" onclick="startSim('normallage')">NORMALLAGE</button>
          <button class="btn" onclick="stopSim()">LIVE-VIDEO</button>
        </div>
      </div>
      <div class="card">
        <h3>Sensorik &amp; Laser-Eichung (Schicht 1 &amp; 3)</h3>
        <div class="kv" id="calibBox">Quelle: Bodenebene / Standard</div>
        <div class="row">
          <button class="btn" onclick="injectLaser()">LASER-EICHUNG (22m)</button>
          <button class="btn" onclick="clearLaser()">LASER RESET</button>
        </div>
      </div>
      <div class="card">
        <h3>Debug-Rohwerte (Physik)</h3>
        <div class="kv" id="debugPhysBox">—</div>
      </div>
    </div>
  </div>
<script>
let activeView = 'live';
const m3 = { yaw:-0.55, pitch:0.72, zoom:8.5, panE:0, panN:16, drag:false, lx:0, ly:0, data:null };

function setView(v){
  activeView = v;
  document.getElementById('viewLive').classList.toggle('active', v === 'live');
  document.getElementById('view3d').classList.toggle('active', v === 'map3d');
  document.getElementById('viewGps').classList.toggle('active', v === 'gps');
  document.getElementById('tabLive').classList.toggle('active', v === 'live');
  document.getElementById('tab3d').classList.toggle('active', v === 'map3d');
  document.getElementById('tabGps').classList.toggle('active', v === 'gps');
  if(v === 'map3d'){ resize3d(); poll3d(); }
  if(v === 'gps'){ initGpsMap(); pollGpsMap(); }
}

function resize3d(){
  const c = document.getElementById('map3dCanvas');
  if(!c) return;
  const r = c.parentElement.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  c.width = Math.max(300, Math.floor(r.width * dpr));
  c.height = Math.max(240, Math.floor(r.height * dpr));
  render3d();
}
window.addEventListener('resize', () => { if(activeView === 'map3d') resize3d(); });

const cv = document.getElementById('map3dCanvas');
cv.addEventListener('mousedown', e => { m3.drag = true; m3.lx = e.clientX; m3.ly = e.clientY; });
window.addEventListener('mouseup', () => { m3.drag = false; });
window.addEventListener('mousemove', e => {
  if(!m3.drag || activeView !== 'map3d') return;
  m3.yaw += (e.clientX - m3.lx) * 0.008;
  m3.pitch = Math.max(0.25, Math.min(1.52, m3.pitch + (e.clientY - m3.ly) * 0.006));
  m3.lx = e.clientX; m3.ly = e.clientY;
  render3d();
});
cv.addEventListener('wheel', e => {
  e.preventDefault();
  m3.zoom = Math.max(3.0, Math.min(28.0, m3.zoom * (e.deltaY > 0 ? 0.9 : 1.1)));
  render3d();
}, { passive:false });

function proj(e, n, z, cx, cy, sc){
  const rx = e - m3.panE, ry = n - m3.panN;
  const cY = Math.cos(m3.yaw), sY = Math.sin(m3.yaw);
  const x1 = rx*cY - ry*sY, y1 = rx*sY + ry*cY;
  const cP = Math.cos(m3.pitch), sP = Math.sin(m3.pitch);
  return { x: cx + x1*sc, y: cy - (y1*sP + z*cP)*sc, d: -y1*cP + z*sP };
}

function drawBox(ctx, e, n, z0, w, l, h, topC, sideC, strokeC, cx, cy, sc, yawDeg=0){
  const hw = w/2, hl = l/2, rad = (yawDeg||0)*Math.PI/180, cR = Math.cos(rad), sR = Math.sin(rad);
  const rot = (lx, ly) => [e + lx*cR - ly*sR, n + lx*sR + ly*cR];
  const pts2 = [rot(-hw,-hl), rot(hw,-hl), rot(hw,hl), rot(-hw,hl)];
  const b = pts2.map(p => proj(p[0], p[1], z0, cx, cy, sc));
  const t = pts2.map(p => proj(p[0], p[1], z0+h, cx, cy, sc));
  const faces = [
    {pts:[b[0],b[1],t[1],t[0]], col:sideC}, {pts:[b[1],b[2],t[2],t[1]], col:sideC},
    {pts:[b[2],b[3],t[3],t[2]], col:sideC}, {pts:[b[3],b[0],t[0],t[3]], col:sideC},
    {pts:[t[0],t[1],t[2],t[3]], col:topC},
  ];
  for(const f of faces){
    ctx.beginPath(); ctx.moveTo(f.pts[0].x, f.pts[0].y);
    for(let i=1;i<4;i++) ctx.lineTo(f.pts[i].x, f.pts[i].y);
    ctx.closePath(); ctx.fillStyle = f.col; ctx.fill();
    if(strokeC){ ctx.strokeStyle = strokeC; ctx.lineWidth = 1; ctx.stroke(); }
  }
}

function render3d(){
  const c = document.getElementById('map3dCanvas');
  if(!c || !m3.data) return;
  const ctx = c.getContext('2d'), W = c.width, H = c.height;
  const cx = W/2, cy = H*0.58, sc = m3.zoom * (Math.min(W, H)/520);
  ctx.fillStyle = '#0b0f14'; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = 'rgba(63,213,232,0.08)'; ctx.lineWidth = 1;
  for(let g=-30; g<=60; g+=5){
    let a = proj(g,-10,0,cx,cy,sc), b = proj(g,60,0,cx,cy,sc);
    ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
    a = proj(-30,g,0,cx,cy,sc); b = proj(30,g,0,cx,cy,sc);
    ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
  }
  const cs = m3.data.cs || 2.0;
  for(const b of (m3.data.S?.b || [])){
    const [_id, kind, e, n, z0, w, l, h, yaw] = b;
    let tc = '#283546', sc2 = '#19222f', st = 'rgba(138,151,166,0.36)';
    if(kind === 'stall'){ tc = '#523d2d'; sc2 = '#36271c'; st = 'rgba(251,191,36,0.45)'; }
    else if(kind === 'tree'){ tc = '#1d4d34'; sc2 = '#133322'; st = 'rgba(52,211,153,0.45)'; }
    drawBox(ctx, e, n, z0, w, l, h, tc, sc2, st, cx, cy, sc, yaw || 0);
  }
  for(const row of (m3.data.D?.c || [])){
    const [ix, iy, dens] = row;
    const col = dens >= 4.0 ? 'rgba(248,113,113,0.82)' : dens >= 2.5 ? 'rgba(251,191,36,0.78)' : 'rgba(63,213,232,0.65)';
    drawBox(ctx, (ix+0.5)*cs, (iy+0.5)*cs, 0.05, cs*0.86, cs*0.86, Math.min(4.8, 0.25+dens*0.7), col, col, 'rgba(11,15,20,0.4)', cx, cy, sc);
  }
  for(const pt of (m3.data.D?.p || [])){
    const p = proj(pt[2], pt[3], pt[4], cx, cy, sc);
    ctx.fillStyle = '#3fd5e8'; ctx.beginPath(); ctx.arc(p.x, p.y, 2.5, 0, Math.PI*2); ctx.fill();
  }
}

async function poll3d(){
  if(activeView !== 'map3d') return;
  try{
    const r = await fetch('/api/v2/map3d');
    m3.data = await r.json();
    const st = m3.data.stats || {};
    const nb = (m3.data.S?.b || []).length;
    const src = (m3.data.S?.src || 'video').toUpperCase();
    document.getElementById('hud3d').textContent = `3D-KARTE · ${nb} STRUKTUREN (${src}) · ${st.cells||0} ZELLEN · ${st.points||0} PUNKTE · MAX ${st.max_density_pm2||0}/m2`;
    render3d();
  }catch(e){}
}

function toggleViewMenu(){
  const m = document.getElementById('viewMenu');
  if(m) m.classList.toggle('open');
}
document.addEventListener('click', (e) => {
  const m = document.getElementById('viewMenu');
  const b = document.getElementById('btnViewMenu');
  if(m && m.classList.contains('open') && !m.contains(e.target) && e.target !== b){
    m.classList.remove('open');
  }
});

async function poll(){
  try{
    const r = await fetch('/api/v2/situation');
    const s = await r.json();
    const rk = String(s.risk_level || 'NORMAL').toUpperCase();
    const topEl = document.getElementById('topStatus');
    topEl.className = 'status-pill ' + (rk === 'KRITISCH' ? 'kritisch' : (rk === 'ERHOEHT' ? 'erhoeht' : 'normal'));
    topEl.textContent = `LAGE: ${rk} · ${s.person_count} P · ${s.is_calibrated ? (s.max_density_pm2 + ' P/m²') : 'UNKALIBRIERT'}`;

    // KPI-Grid aktualisieren
    document.getElementById('kpiPers').textContent = String(s.person_count ?? 0);
    document.getElementById('kpiMov').textContent = `${s.moving_count ?? 0} in Bewegung`;
    document.getElementById('kpiDens').textContent = s.is_calibrated ? `${s.max_density_pm2} /m²` : `~${s.hotspot_persons||0} P`;
    document.getElementById('kpiCell').textContent = s.is_calibrated ? `${s.hotspot_persons||0} Pers. in 2×2m` : 'Unkalibriert';
    const flowEl = document.getElementById('kpiFlow');
    if(s.helbing_pressure >= 0.45 && s.max_density_pm2 >= 2.5){ flowEl.textContent = 'TURBULENT'; flowEl.style.color = '#f87171'; }
    else if(s.max_density_pm2 >= 2.5){ flowEl.textContent = 'STOCKEND'; flowEl.style.color = '#fbbf24'; }
    else { flowEl.textContent = 'NORMAL'; flowEl.style.color = '#4ade80'; }
    const gps = s.gps;
    document.getElementById('kpiGpsSub').textContent = gps ? `${gps.hotspot_gps[0].toFixed(4)}°N, ${gps.hotspot_gps[1].toFixed(4)}°E` : 'Kein GPS';
    const actAlerts = s.active_alerts || [];
    const kpiAl = document.getElementById('kpiAlerts');
    kpiAl.textContent = actAlerts.length ? `${actAlerts.length} AKTIV` : 'RUHIG';
    kpiAl.style.color = actAlerts.length ? '#f87171' : '#94a3b8';
    document.getElementById('kpiZoneSub').textContent = actAlerts.length ? (actAlerts[0].where || '').split('(')[0].trim() : 'Keine Warnung';
    const calPill = document.getElementById('calibPill');
    calPill.textContent = s.is_calibrated ? `CALIB: ${String(s.depth_calib_source).toUpperCase()}` : 'UNKALIBRIERT';
    calPill.style.color = s.is_calibrated ? '#86efac' : '#fcd34d';

    // Schwebendes Live-Banner & Telemetrie-Badge im Videobild
    const bEl = document.getElementById('liveBanner');
    const apprList = (s.proposals || []).filter(p => p.status === 'approved');
    const pendList = (s.proposals || []).filter(p => p.status === 'pending');
    if(apprList.length){
      const ap = apprList[apprList.length - 1];
      bEl.className = 'live-banner show crit';
      document.getElementById('liveBannerTxt').textContent = `BESTÄTIGTER ALARM: ${ap.title}`;
      document.getElementById('liveBannerMeta').textContent = `${ap.decided_by} (${ap.decided_at}) → ${ap.dispatched_to}`;
    } else if(actAlerts.length || pendList.length){
      bEl.className = 'live-banner show warn';
      if(actAlerts.length){
        document.getElementById('liveBannerTxt').textContent = `VORSCHLAG: ${actAlerts[0].what} · ${actAlerts[0].where}`;
        document.getElementById('liveBannerMeta').textContent = `seit ${Math.round(actAlerts[0].since_s||0)}s · wartet auf Freigabe`;
      } else {
        document.getElementById('liveBannerTxt').textContent = `VORSCHLAG: ${pendList[pendList.length - 1].title}`;
        document.getElementById('liveBannerMeta').textContent = 'wartet auf Freigabe';
      }
    } else {
      bEl.className = 'live-banner';
    }
    const metaEl = document.getElementById('liveMeta');
    if(metaEl) metaEl.textContent = `LIVE · ${s.person_count} PERS · ${s.is_calibrated ? (s.max_density_pm2 + ' P/m²') : 'UNKALIBRIERT'} · ${String(s.depth_calib_source||'').toUpperCase()}`;

    const dbgBox = document.getElementById('debugPhysBox');
    if(dbgBox) dbgBox.innerHTML = `Helbing-Druck: ${s.helbing_pressure} (Schwelle 0.45)<br>Divergenz: ${s.divergence} (Schwelle 1.20)<br>Gegenstrom: ${s.counterflow_ratio}`;
    const lrfInfo = gps && s.is_calibrated ? ` · ${gps.laser_points_used} LRF-Strahlen · Skala ${gps.depth_scale}` : '';
    const cb = document.getElementById('calibBox');
    if(cb) cb.textContent = s.is_calibrated
      ? `Tiefen-Eichung: ${String(s.depth_calib_source).toUpperCase()} (METRISCH${lrfInfo})`
      : `Tiefen-Eichung: UNKALIBRIERT (bitte Laser/LiDAR aktivieren)`;

    const pcPill = document.getElementById('propCountPill');
    if(pcPill){
      pcPill.textContent = `${pendList.length} OFFEN`;
      pcPill.classList.toggle('has-open', pendList.length > 0);
    }

    const pb = document.getElementById('proposalsBox');
    if(!s.proposals || !s.proposals.length){ pb.innerHTML = '<span style="color:var(--text-3)">Keine offenen Vorschläge.</span>'; }
    else {
      pb.innerHTML = s.proposals.map(p => {
        const isAppr = p.status === 'approved';
        const isDism = p.status === 'dismissed';
        const isCrit = p.severity === 'critical';
        const badge = isAppr
          ? '<span class="badge b-appr">FREIGEGEBEN</span>'
          : (isDism ? '<span class="badge b-dism">VERWORFEN</span>' : (isCrit ? '<span class="badge b-crit">KRITISCH · WARTET</span>' : '<span class="badge b-pend">WARNUNG · WARTET</span>'));
        const meta = isAppr
          ? `<div style="color:#86efac;font-size:11px;margin-top:5px;">✓ ${p.decided_by} (${p.decided_at}) → ${p.dispatched_to}</div>`
          : (isDism ? `<div style="color:#64748b;font-size:11px;margin-top:5px;">Verworfen: ${p.decided_by} (${p.decided_at})</div>` : '');
        const btns = isAppr ? '' : `<div class="row">
            <button class="btn btn-approve" onclick="decide('${encodeURIComponent(p.id)}','approved')">Freigeben</button>
            <button class="btn btn-dismiss" onclick="decide('${encodeURIComponent(p.id)}','dismissed')">Verwerfen</button>
          </div>`;
        return `<div class="prop ${p.status} ${isCrit && !isAppr && !isDism ? 'sev-critical' : ''}">
          <div style="display:flex;justify-content:space-between;align-items:center;">${badge}<span style="color:var(--text-3);font-family:var(--mono);font-size:10px;">${p.updated_count||1}×</span></div>
          <div class="prop-title">${p.title}</div>
          <div class="prop-reason">${p.reason}</div>${meta}${btns}
        </div>`;
      }).join('');
    }
    const evb = document.getElementById('evLogBox');
    if(evb && s.event_log && s.event_log.length){
      evb.innerHTML = s.event_log.map(e => {
        const kc = e.kind === 'FREIGEGEBEN' ? 'k-f' : (e.kind === 'VORSCHLAG' ? 'k-v' : '');
        return `<div class="evrow"><span class="ev-t">${e.time}</span><span class="ev-k ${kc}">${e.kind}</span><span>${e.text}</span></div>`;
      }).join('');
    }
  }catch(e){}
}
function setSideTab(t){
  document.getElementById('paneOps').classList.toggle('active', t==='ops');
  document.getElementById('paneDev').classList.toggle('active', t==='dev');
  document.getElementById('sideTabOps').classList.toggle('active', t==='ops');
  document.getElementById('sideTabDev').classList.toggle('active', t==='dev');
}
async function toggleOpt(key){
  const r = await fetch('/api/v2/ui/toggles', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({toggle:key})});
  const d = await r.json();
  const bPc = document.getElementById('btnPc');
  const bId = document.getElementById('btnDbgIds');
  const bPo = document.getElementById('btnPose');
  const bCo = document.getElementById('btnCoup');
  if(bPc){ bPc.textContent = 'POINTCLOUD: ' + (d.pointcloud ? 'AN' : 'AUS'); bPc.classList.toggle('active', !!d.pointcloud); }
  if(bId){ bId.textContent = 'TRACK-IDS: ' + (d.debug_ids ? 'AN' : 'AUS'); bId.classList.toggle('active', !!d.debug_ids); }
  if(bPo){ bPo.textContent = 'SKELETTE 24HZ: ' + (d.pose_check ? 'AN' : 'AUS'); bPo.classList.toggle('active', !!d.pose_check); }
  if(bCo){ bCo.textContent = '1:1 SKELETT-PFLICHT: ' + (d.coupled_only ? 'AN' : 'AUS'); bCo.classList.toggle('active', !!d.coupled_only); }
}
async function injectLaser(){
  await fetch('/api/v2/laser', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({points:[{u_norm:0.5,v_norm:0.65,distance_m:22.0,quality:1.0}]})});
  poll();
}
async function clearLaser(){
  await fetch('/api/v2/laser', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({points:[]})});
  poll();
}
async function decide(id, d){
  await fetch('/api/v2/proposals/'+id+'/decide', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({decision:d})});
  poll();
}
async function loadBriefing(){
  const r = await fetch('/api/v2/briefing', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({allow_cloud:false})});
  const b = await r.json();
  document.getElementById('briefingBox').textContent = b.summary_de;
}
async function loadVideo(vp){
  const r = await fetch('/api/v2/video/select', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({video_path:vp})});
  const d = await r.json();
  const vb = document.getElementById('vidBox');
  if(vb) vb.textContent = d.ok ? ('Aktiv: ' + d.name) : ('Fehler: ' + (d.error||''));
  poll(); poll3d(); pollSim();
}
async function discoverReolink(){
  const b = document.getElementById('reolinkBox');
  if(b) b.textContent = 'Suche Reolink-Kamera im WLAN (Ports 554/9000)...';
  const r = await fetch('/api/v2/camera/discover');
  const d = await r.json();
  if(d.found && d.found.length){
    document.getElementById('reoIp').value = d.found[0].ip;
    b.textContent = 'Gefunden: ' + d.found.map(x => `${x.ip} (Ports ${x.ports.join(',')})`).join(' | ');
  } else {
    b.textContent = 'Keine Reolink im Subnetz ' + (d.subnet||'') + ' gefunden. Bitte erst in der Reolink-App ins WLAN bringen!';
  }
}
async function connectReolink(stream){
  const ip = (document.getElementById('reoIp').value || '').trim();
  const pw = document.getElementById('reoPw').value || '';
  const b = document.getElementById('reolinkBox');
  const r = await fetch('/api/v2/camera/rtsp', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ip:ip, user:'admin', password:pw, stream:stream})});
  const d = await r.json();
  if(b) b.textContent = d.ok ? ('Verbunden: ' + d.cam_id + ' (' + stream + ') · 24-Hz Skelette AN') : ('Fehler: ' + (d.error||''));
  if(d.ok){
    const img = document.getElementById('liveImg');
    if(img) img.src = '/api/v2/stream?t=' + Date.now();
    const bPo = document.getElementById('btnPose');
    if(bPo){ bPo.textContent = 'SKELETTE ANZEIGEN: AN'; bPo.classList.add('active'); }
  }
}
async function ptzMove(op){
  const r = await fetch('/api/v2/camera/ptz', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({op:op})});
  const d = await r.json();
  if(!d.ok){ const b = document.getElementById('reolinkBox'); if(b) b.textContent = 'PTZ: ' + (d.error||'Fehler'); }
}
async function startSim(sc){
  await fetch('/api/v2/sim/start', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({scenario:sc})});
  poll(); poll3d();
}
async function stopSim(){
  await fetch('/api/v2/sim/stop', {method:'POST'});
  poll(); poll3d();
}
async function pollSim(){
  try{
    const r = await fetch('/api/v2/sim/metrics');
    const g = await r.json();
    const box = document.getElementById('simBox');
    if(!box) return;
    if(!g.active){ box.textContent = 'Modus: Live-Video'; return; }
    const mc = g.model_counts || {};
    box.innerHTML =
      `Szenario: ${String(g.scenario||'').toUpperCase()} (${g.sim_time_s}s · ${String(g.tracking_mode||'models').toUpperCase()})<br>`+
      `GT: ${g.gt_visible_heads||g.gt_persons} P · KI-Tracks: ${g.est_persons} P (Recall ${g.recall_pct||0}%)<br>`+
      `M1:${mc.m1_visdrone||0} · Head:${mc.m2_head_yolo||0} · P2P:${mc.m2b_p2pnet||0} · Pose:${mc.m3_pose||0}<br>`+
      `Dichte GT: ${g.gt_max_density_pm2} vs. ${g.est_max_density_pm2}/m²<br>`+
      `Laser-Skala: ${g.est_depth_scale} (Soll ${g.true_depth_scale})<br>`+
      `GPS Hotspot: ${g.gt_hotspot_gps?.[0]}, ${g.gt_hotspot_gps?.[1]}`;
  }catch(e){}
}
async function pollBottleneck(){
  try{
    const r = await fetch('/api/v2/bottleneck');
    const d = await r.json();
    const box = document.getElementById('bnBox');
    if(!box) return;
    const bn = d.bottleneck || {};
    const u = d.recommended_unit;
    const uTxt = u ? `${u.id} (${u.walking_dist_m}m / ETA ${u.eta_s}s)` : '—';
    const stCol = d.status === 'ENGPASS_BLOCKIERT' ? '#f87171' : (d.status === 'ENGPASS_ERHOEHT' ? '#fbbf24' : '#34d399');
    box.innerHTML =
      `<strong style="color:${stCol}">${d.status || 'INIT'}</strong> · ${String(d.jev_mode||'offline').toUpperCase()}<br>`+
      `Personen im Engpass: ${bn.persons_in_bottleneck ?? 0} (${bn.density_pm2 ?? 0}/m²)<br>`+
      `Freie Breite: ${bn.free_corridor_width_m ?? '--'} m (Soll ${bn.required_rescue_width_m ?? 3.5} m)<br>`+
      `Zufluss/Abfluss: ${bn.inflow_mps ?? 0} / ${bn.outflow_mps ?? 0} m/s · Dauer ${bn.blocked_duration_s ?? 0}s<br>`+
      `Jev-Alarm: <strong>${d.alarm || 'nein'}</strong> (Score ${d.risk_score ?? 0})<br>`+
      `Einheit: ${uTxt}` + (d.second_opinion ? `<br><span style="color:#8a97a6">DeepSeek: ${d.second_opinion}</span>` : '');
  }catch(e){}
}
const gpsState = {
  map: null,
  centered: false,
  data: null,
  layers: { heat: true, persons: true, help: true, zones: true },
  grpHeat: null, grpPers: null, grpHelp: null, grpZones: null,
};

function toggleGpsLayer(key){
  gpsState.layers[key] = !gpsState.layers[key];
  const mapBtn = { heat:'gpsBtnHeat', persons:'gpsBtnPers', help:'gpsBtnHelp', zones:'gpsBtnZones' };
  const mapLbl = { heat:'HEATMAP', persons:'PERSONEN', help:'HILFE/NOTFÄLLE', zones:'ZONEN & KAMERA' };
  const b = document.getElementById(mapBtn[key]);
  if(b){
    b.classList.toggle('active', gpsState.layers[key]);
    b.textContent = mapLbl[key] + ': ' + (gpsState.layers[key] ? 'AN' : 'AUS');
  }
  renderGpsMap();
}

function centerGpsMap(){
  gpsState.centered = false;
  renderGpsMap();
}

function copyGpsCoord(lat, lon){
  const txt = `${lat.toFixed(6)}, ${lon.toFixed(6)}`;
  if(navigator.clipboard) navigator.clipboard.writeText(txt).catch(()=>{});
}

function initGpsMap(){
  if(typeof L === 'undefined'){
    document.getElementById('gpsMap').style.display = 'none';
    const cv = document.getElementById('gpsFallbackCanvas');
    cv.style.display = 'block';
    const r = cv.parentElement.getBoundingClientRect();
    cv.width = Math.max(300, Math.floor(r.width));
    cv.height = Math.max(240, Math.floor(r.height));
    return;
  }
  if(!gpsState.map){
    gpsState.map = L.map('gpsMap', { zoomControl: true, attributionControl: false }).setView([51.48295, 11.97010], 19);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 21, maxNativeZoom: 19 }).addTo(gpsState.map);
    gpsState.grpZones = L.layerGroup().addTo(gpsState.map);
    gpsState.grpHeat = L.layerGroup().addTo(gpsState.map);
    gpsState.grpPers = L.layerGroup().addTo(gpsState.map);
    gpsState.grpHelp = L.layerGroup().addTo(gpsState.map);
  }
  setTimeout(() => { if(gpsState.map) gpsState.map.invalidateSize(); }, 80);
}

function renderGpsFallbackCanvas(){
  const c = document.getElementById('gpsFallbackCanvas');
  const d = gpsState.data;
  if(!c || !d) return;
  const ctx = c.getContext('2d'), W = c.width, H = c.height;
  ctx.fillStyle = '#0b0f14'; ctx.fillRect(0, 0, W, H);
  const [hlat, hlon] = d.home_gps || [51.4828, 11.9701];
  const mPerLat = 111320.0, mPerLon = 111320.0 * Math.cos(hlat * Math.PI / 180.0);
  const toXY = (lat, lon) => {
    const e = (lon - hlon) * mPerLon, n = (lat - hlat) * mPerLat;
    const sc = Math.min(W, H) / 72.0;
    return [W * 0.5 + e * sc, H * 0.84 - n * sc];
  };
  ctx.strokeStyle = 'rgba(63,213,232,0.12)'; ctx.lineWidth = 1;
  for(let g=-30; g<=60; g+=10){
    const p1 = toXY(hlat + g/mPerLat, hlon - 30/mPerLon), p2 = toXY(hlat + g/mPerLat, hlon + 30/mPerLon);
    ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
  }
  if(gpsState.layers.heat){
    for(const h of (d.heatmap || [])){
      const [x, y] = toXY(h.lat, h.lon);
      ctx.fillStyle = h.density_pm2 >= 4.0 ? 'rgba(239,68,68,0.55)' : h.density_pm2 >= 2.0 ? 'rgba(245,158,11,0.50)' : 'rgba(34,197,94,0.38)';
      ctx.beginPath(); ctx.arc(x, y, 14, 0, Math.PI*2); ctx.fill();
    }
  }
  if(gpsState.layers.persons){
    for(const p of (d.persons || [])){
      const [x, y] = toXY(p.lat, p.lon);
      ctx.fillStyle = p.needs_help ? '#f87171' : '#3fd5e8';
      ctx.beginPath(); ctx.arc(x, y, p.needs_help ? 6 : 3, 0, Math.PI*2); ctx.fill();
    }
  }
}

function renderGpsMap(){
  const d = gpsState.data;
  if(!d) return;
  const helpCnt = (d.persons || []).filter(p => p.needs_help).length;
  const alertCnt = (d.alerts || []).length;
  const calTxt = d.is_calibrated ? `CALIB:${String(d.calib_source||'laser').toUpperCase()}` : 'UNKALIBRIERT';
  document.getElementById('hudGps').textContent =
    `GPS-KARTE · ${(d.persons||[]).length} PERS · ${helpCnt} HILFE · ${alertCnt} ALARME · MAX ${d.max_density_pm2||0} P/m² · ${calTxt}`;

  if(!gpsState.map){ renderGpsFallbackCanvas(); return; }
  if(!gpsState.centered && d.focus_gps){
    gpsState.map.setView(d.focus_gps, 19);
    gpsState.centered = true;
  }
  gpsState.grpZones.clearLayers();
  gpsState.grpHeat.clearLayers();
  gpsState.grpPers.clearLayers();
  gpsState.grpHelp.clearLayers();

  if(gpsState.layers.zones){
    for(const z of (d.zones || [])){
      if((z.polygon_gps || []).length >= 3){
        L.polygon(z.polygon_gps, { color:'#38bdf8', weight:1.5, dashArray:'5,5', fillColor:'#38bdf8', fillOpacity:0.06 })
          .bindTooltip(z.name || 'Zone').addTo(gpsState.grpZones);
      }
    }
    if((d.fov_poly || []).length >= 3){
      L.polygon(d.fov_poly, { color:'#3fd5e8', weight:1, fillColor:'#3fd5e8', fillOpacity:0.07 }).addTo(gpsState.grpZones);
    }
    if(d.cam_gps){
      L.circleMarker(d.cam_gps, { radius:6, color:'#ffffff', fillColor:'#3fd5e8', fillOpacity:1, weight:2 })
        .bindPopup(`<b>Kamera ${d.cam_id||''}</b><br>GPS: ${d.cam_gps[0].toFixed(6)}, ${d.cam_gps[1].toFixed(6)}`).addTo(gpsState.grpZones);
    }
  }

  if(gpsState.layers.heat){
    for(const h of (d.heatmap || [])){
      const col = h.density_pm2 >= 4.0 ? '#ef4444' : h.density_pm2 >= 2.0 ? '#f59e0b' : '#22c55e';
      const op = h.density_pm2 >= 4.0 ? 0.56 : h.density_pm2 >= 2.0 ? 0.44 : 0.28;
      if(h.bounds_gps){
        L.rectangle(h.bounds_gps, { color:col, weight:0.6, fillColor:col, fillOpacity:op })
          .bindTooltip(`${h.density_pm2.toFixed(1)} P/m² (${h.count} Pers.)`).addTo(gpsState.grpHeat);
      }else{
        L.circle([h.lat, h.lon], { radius:1.4, color:col, weight:0.6, fillColor:col, fillOpacity:op }).addTo(gpsState.grpHeat);
      }
    }
  }

  if(gpsState.layers.persons){
    for(const p of (d.persons || [])){
      if(p.needs_help) continue;
      L.circleMarker([p.lat, p.lon], {
        radius: 3.5, color: '#0b0f14', weight: 0.8,
        fillColor: p.speed_ms >= 2.0 ? '#fbbf24' : '#3fd5e8', fillOpacity: 0.92
      }).bindTooltip(`#${p.track_id} · ${p.speed_ms.toFixed(1)} m/s · ${p.lat.toFixed(6)}, ${p.lon.toFixed(6)}`).addTo(gpsState.grpPers);
    }
  }

  if(gpsState.layers.help){
    for(const p of (d.persons || [])){
      if(!p.needs_help) continue;
      const cls = p.posture === 'lying' ? 'gps-help-pin' : 'gps-warn-pin';
      const lbl = p.posture === 'lying' ? 'LIEGENDE PERSON (NOTFALL)' : 'HILFE / HELFERKREIS';
      const icon = L.divIcon({ className:'', html:`<div class="${cls}"></div>`, iconSize:[18,18], iconAnchor:[9,9] });
      L.marker([p.lat, p.lon], { icon })
        .bindPopup(
          `<b>${lbl} (#${p.track_id})</b><br>`+
          `GPS: <code>${p.lat.toFixed(6)}, ${p.lon.toFixed(6)}</code><br>`+
          `<button class="btn" style="margin-top:4px" onclick="copyGpsCoord(${p.lat},${p.lon})">GPS KOPIEREN</button>`
        ).addTo(gpsState.grpHelp);
    }
    for(const a of (d.alerts || [])){
      if(!a.gps) continue;
      const cls = a.severity === 'critical' ? 'gps-help-pin' : 'gps-warn-pin';
      const icon = L.divIcon({ className:'', html:`<div class="${cls}"></div>`, iconSize:[18,18], iconAnchor:[9,9] });
      L.marker(a.gps, { icon })
        .bindPopup(
          `<b>${a.what || a.rule_id}</b><br>${a.where || ''}<br>`+
          `GPS: <code>${a.gps[0].toFixed(6)}, ${a.gps[1].toFixed(6)}</code><br>`+
          `Seit: ${a.since_s || 0}s<br>`+
          `<button class="btn" style="margin-top:4px" onclick="copyGpsCoord(${a.gps[0]},${a.gps[1]})">GPS FÜR STREIFE KOPIEREN</button>`
        ).addTo(gpsState.grpHelp);
    }
    for(const v of (d.vehicles || [])){
      L.circleMarker([v.lat, v.lon], { radius:7, color:'#fff', weight:2, fillColor: v.is_moving ? '#ef4444' : '#f59e0b', fillOpacity:0.95 })
        .bindPopup(`<b>Fahrzeug ${v.track_id} (${v.cls})</b><br>${v.is_moving ? 'FÄHRT' : 'STEHT'} (${v.speed_kmh} km/h)<br>GPS: ${v.lat.toFixed(6)}, ${v.lon.toFixed(6)}`)
        .addTo(gpsState.grpHelp);
    }
  }
}

async function pollGpsMap(){
  if(activeView !== 'gps') return;
  try{
    const r = await fetch('/api/v2/gps_map');
    gpsState.data = await r.json();
    renderGpsMap();
  }catch(e){}
}

setInterval(() => { poll(); poll3d(); pollGpsMap(); pollSim(); pollBottleneck(); }, 750); poll(); pollSim(); pollBottleneck();
</script></body></html>"""


def create_v2_app(runtime: Optional[AugustusV2Runtime] = None) -> Flask:
    app = Flask(__name__)
    rt = runtime if runtime is not None else AugustusV2Runtime()

    @app.route("/")
    def index():
        return Response(V2_DASHBOARD_HTML, mimetype="text/html")

    @app.route("/api/v2/health", methods=["GET"])
    def health():
        return jsonify({
            "ok": True,
            "version": "2.0.0-alpha",
            "display_fps": round(rt._display_fps, 1),
            "ai_hz": round(rt._ai_hz, 2),
            "perception": rt.perception.status(),
        })

    @app.route("/api/v2/situation", methods=["GET"])
    def api_situation():
        with rt._lock:
            snap = rt._last_situation.to_dict()
            snap["proposals"] = [p.to_dict() for p in rt._proposals.values()][-10:]
            snap["event_log"] = list(rt._event_log[:15])
            sp = rt._last_spatial
            rig = rt._world_rig
            lmeta = list(rt._laser_meta)
        if rig is not None:
            hs_e, hs_n = snap.get("hotspot_enu", [0.0, 0.0])
            hs_lat, hs_lon = enu_to_wgs84(hs_e, hs_n, rig.home_lat, rig.home_lon)
            snap["gps"] = {
                **rig.gps_summary(),
                "hotspot_gps": [hs_lat, hs_lon],
                "depth_scale": round(float(sp.depth_scale), 3) if sp is not None else 1.0,
                "laser_points_used": int(sp.laser_points_used) if sp is not None else 0,
                "laser_beams": lmeta,
            }
        else:
            snap["gps"] = None
        return jsonify(snap)

    @app.route("/api/v2/bottleneck", methods=["GET"])
    def api_bottleneck():
        with rt._lock:
            dec = dict(rt._last_bn_decision)
        return jsonify(dec)

    @app.route("/api/v2/map3d", methods=["GET"])
    def api_map3d():
        return jsonify(rt.spatial.map3d.export_lite_json())

    @app.route("/api/v2/gps_map", methods=["GET"])
    def api_gps_map():
        """Anonyme Live-GPS-Kartierung (Personen-Standorte, Hilfebedürftige, Heatmap-Zellen, Alarme, Zonen)."""
        with rt._lock:
            sp = rt._last_spatial
            sit = rt._last_situation
            rig = rt._world_rig
            sensor = rt.sensor

        home_lat, home_lon = 51.482800, 11.970100
        if rig is not None and getattr(rig, "home_gps", None):
            home_lat, home_lon = float(rig.home_gps[0]), float(rig.home_gps[1])
        elif getattr(rt.situation, "site", None) is not None and getattr(rt.situation.site, "home_gps", None):
            hg = rt.situation.site.home_gps
            home_lat, home_lon = float(hg[0]), float(hg[1])

        def _gps(e_m: float, n_m: float) -> List[float]:
            lat, lon = enu_to_wgs84(float(e_m), float(n_m), home_lat, home_lon)
            return [round(lat, 6), round(lon, 6)]

        pose = (
            getattr(sensor, "pose", None)
            or getattr(sensor, "_pose", None)
            or (rig.pose if rig is not None else None)
        )
        cam_e, cam_n = (float(pose.enu_m[0]), float(pose.enu_m[1])) if pose is not None else (0.0, 0.0)
        cam_gps = _gps(cam_e, cam_n)
        focus_gps = _gps(cam_e, cam_n + 20.0)

        # Sichtkegel-Dreieck (FOV) der Kamera auf der GPS-Karte
        fov_poly: List[List[float]] = []
        if pose is not None:
            half_fov = math.radians(max(20.0, float(pose.fov_h_deg)) * 0.5)
            yaw_rad = math.radians(float(pose.yaw_deg))
            rng = 48.0
            left_e = cam_e + rng * math.sin(yaw_rad - half_fov)
            left_n = cam_n + rng * math.cos(yaw_rad - half_fov)
            right_e = cam_e + rng * math.sin(yaw_rad + half_fov)
            right_n = cam_n + rng * math.cos(yaw_rad + half_fov)
            fov_poly = [cam_gps, _gps(left_e, left_n), _gps(right_e, right_n)]

        persons_gps: List[Dict[str, Any]] = []
        cell_counts: Dict[Tuple[int, int], int] = {}
        cs = float(rt.spatial.map3d.cell_size_m or 2.0)
        if sp is not None:
            for p in sp.persons:
                lat, lon = enu_to_wgs84(float(p.e_m), float(p.n_m), home_lat, home_lon)
                posture = str(getattr(p, "posture", "unknown") or "unknown")
                needs_help = posture in ("lying", "slumped", "helper_circle")
                spd = round(math.hypot(float(p.vx_ms), float(p.vy_ms)), 2)
                persons_gps.append({
                    "track_id": int(p.track_id),
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "posture": posture,
                    "needs_help": needs_help,
                    "speed_ms": spd,
                })
                cxy = (int(math.floor(float(p.e_m) / cs)), int(math.floor(float(p.n_m) / cs)))
                cell_counts[cxy] = cell_counts.get(cxy, 0) + 1

        # 2x2m-Heatmap-Zellen als GPS-Rechtecke
        heatmap_gps: List[Dict[str, Any]] = []
        area_m2 = cs * cs
        for (ix, iy), cnt in cell_counts.items():
            e0, n0 = ix * cs, iy * cs
            e1, n1 = e0 + cs, n0 + cs
            clat, clon = enu_to_wgs84(e0 + 0.5 * cs, n0 + 0.5 * cs, home_lat, home_lon)
            heatmap_gps.append({
                "lat": round(clat, 6),
                "lon": round(clon, 6),
                "bounds_gps": [_gps(e0, n0), _gps(e1, n1)],
                "count": int(cnt),
                "density_pm2": round(float(cnt) / area_m2, 2),
            })

        # Aktive Alarme / Notfälle mit GPS-Pin
        alerts_gps: List[Dict[str, Any]] = []
        if sit is not None:
            for a in (sit.active_alerts or []):
                enu = a.get("enu_m")
                gps_pt = _gps(enu[0], enu[1]) if (isinstance(enu, (list, tuple)) and len(enu) >= 2) else None
                alerts_gps.append({
                    "rule_id": a.get("rule_id"),
                    "severity": a.get("severity", "warn"),
                    "what": a.get("what", ""),
                    "where": a.get("where", ""),
                    "since_s": a.get("since_s", 0),
                    "gps": gps_pt,
                })

        # Fahrzeuge mit GPS
        vehicles_gps: List[Dict[str, Any]] = []
        if sp is not None:
            for v in (sp.vehicles or []):
                venu = v.get("enu_m") or [0.0, 0.0]
                vlat, vlon = enu_to_wgs84(float(venu[0]), float(venu[1]), home_lat, home_lon)
                vehicles_gps.append({
                    "track_id": v.get("track_id", "V?"),
                    "cls": v.get("cls", "vehicle"),
                    "lat": round(vlat, 6),
                    "lon": round(vlon, 6),
                    "is_moving": bool(v.get("is_moving", False)),
                    "speed_kmh": round(float(v.get("speed_ms", 0.0)) * 3.6, 1),
                })

        # Konfigurierte Fußgänger-/Sperrzonen als GPS-Polygone
        zones_gps: List[Dict[str, Any]] = []
        site_obj = getattr(rt.situation, "site", None)
        if site_obj is not None:
            for z in (getattr(site_obj, "pedestrian_zones", None) or []):
                poly_enu = getattr(z, "polygon_enu", None) or (z.get("polygon_enu") if isinstance(z, dict) else [])
                zname = getattr(z, "name", None) or (z.get("name") if isinstance(z, dict) else "Zone")
                if poly_enu:
                    zones_gps.append({
                        "name": zname,
                        "polygon_gps": [_gps(pt[0], pt[1]) for pt in poly_enu],
                    })

        return jsonify({
            "cam_id": pose.cam_id if pose is not None else "cam_main",
            "home_gps": [round(home_lat, 6), round(home_lon, 6)],
            "cam_gps": cam_gps,
            "focus_gps": focus_gps,
            "fov_poly": fov_poly,
            "is_calibrated": bool(sp is not None and sp.depth_calib_source in ("laser", "ground_plane")),
            "calib_source": sp.depth_calib_source if sp is not None else "default",
            "max_density_pm2": round(float(sit.max_density_pm2), 2) if sit is not None else 0.0,
            "persons": persons_gps,
            "heatmap": heatmap_gps,
            "alerts": alerts_gps,
            "vehicles": vehicles_gps,
            "zones": zones_gps,
        })

    @app.route("/api/v2/laser", methods=["POST"])
    def api_laser():
        data = request.get_json(silent=True) or {}
        raw_pts = data.get("points") or []
        lpts: List[LaserPoint] = []
        for p in raw_pts:
            lpts.append(
                LaserPoint(
                    u_norm=float(p.get("u_norm", 0.5)),
                    v_norm=float(p.get("v_norm", 0.5)),
                    distance_m=float(p.get("distance_m", 10.0)),
                    quality=float(p.get("quality", 1.0)),
                    sensor_id=str(p.get("sensor_id", "laser_0")),
                )
            )
        with rt._lock:
            if rt.sensor is not None:
                rt.sensor.set_laser_points(lpts)
            if not lpts:
                rt.spatial.laser_calibrator.reset()
                rt._laser_meta = []
        return jsonify({"ok": True, "laser_points": len(lpts)})

    @app.route("/api/v2/proposals/<proposal_id>/decide", methods=["POST"])
    def api_decide(proposal_id: str):
        data = request.get_json(silent=True) or {}
        res = rt.decide_proposal(proposal_id, str(data.get("decision") or ""))
        if res is None:
            return jsonify({"ok": False, "error": "Ungueltiger Vorschlag oder Entscheidung"}), 400
        return jsonify({"ok": True, "proposal": res})

    @app.route("/api/v2/briefing", methods=["POST"])
    def api_briefing():
        data = request.get_json(silent=True) or {}
        allow_cloud = bool(data.get("allow_cloud", False))
        with rt._lock:
            snap = rt._last_situation
        brief = rt.advisor.brief(snap, allow_cloud=allow_cloud)
        return jsonify(brief.to_dict())

    @app.route("/api/v2/sim/start", methods=["POST"])
    def api_sim_start():
        data = request.get_json(silent=True) or {}
        scenario = str(data.get("scenario") or "engpass_stau")
        use_models = bool(data.get("use_models", True))
        return jsonify(rt.start_simulation(scenario=scenario, use_models=use_models))

    @app.route("/api/v2/sim/stop", methods=["POST"])
    def api_sim_stop():
        return jsonify(rt.stop_simulation())

    @app.route("/api/v2/sim/metrics", methods=["GET"])
    def api_sim_metrics():
        return jsonify(rt.get_sim_metrics())

    @app.route("/api/v2/ui/toggles", methods=["POST"])
    def api_ui_toggles():
        data = request.get_json(silent=True) or {}
        t = str(data.get("toggle") or "")
        with rt._lock:
            if t == "pointcloud":
                rt.pointcloud_enabled = not rt.pointcloud_enabled
            elif t == "debug_ids":
                rt.debug_ids_enabled = not rt.debug_ids_enabled
            elif t == "pose_check":
                rt.pose_check_enabled = not rt.pose_check_enabled
            elif t == "coupled_only":
                rt.coupled_skeleton_only = not rt.coupled_skeleton_only
            elif t == "heatmap":
                rt.heatmap_enabled = not rt.heatmap_enabled
            out = {
                "pointcloud": rt.pointcloud_enabled,
                "debug_ids": rt.debug_ids_enabled,
                "pose_check": rt.pose_check_enabled,
                "coupled_only": rt.coupled_skeleton_only,
                "heatmap": rt.heatmap_enabled,
            }
        return jsonify(out)

    @app.route("/api/v2/camera/discover", methods=["GET"])
    def api_camera_discover():
        import concurrent.futures
        import socket

        # Lokale WLAN-IP ermitteln
        local_ip = "192.168.178.1"
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
        except Exception:
            pass
        prefix = ".".join(local_ip.split(".")[:3])

        def _probe(i: int):
            ip = f"{prefix}.{i}"
            hits = []
            for port in (554, 9000, 8000):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(0.22)
                try:
                    if sock.connect_ex((ip, port)) == 0:
                        hits.append(port)
                except Exception:
                    pass
                finally:
                    sock.close()
            return {"ip": ip, "ports": hits} if hits else None

        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
            found = [r for r in ex.map(_probe, range(2, 255)) if r]
        return jsonify({"ok": True, "subnet": f"{prefix}.0/24", "found": found})

    @app.route("/api/v2/camera/rtsp", methods=["POST"])
    def api_camera_rtsp():
        import os
        from urllib.parse import quote

        data = request.get_json(silent=True) or {}
        raw_url = str(data.get("rtsp_url") or "").strip()
        ptz_cred = None
        if not raw_url:
            ip = str(data.get("ip") or "").strip()
            if not ip:
                raw_url = os.getenv("AUGUSTUS_RTSP_URL", "").strip()
            else:
                u_plain = str(data.get("user") or "admin")
                p_plain = str(data.get("password") or "")
                ptz_cred = (ip, u_plain, p_plain)
                user = quote(u_plain, safe="")
                pw = quote(p_plain, safe="")
                stream = "h264Preview_01_sub" if str(data.get("stream") or "main") == "sub" else "h264Preview_01_main"
                auth = f"{user}:{pw}@" if pw else f"{user}:@"
                raw_url = f"rtsp://{auth}{ip}:554/{stream}"
        if not raw_url:
            return jsonify({"ok": False, "error": "Bitte Kamera-IP angeben oder AUGUSTUS_RTSP_URL in .env setzen"}), 400
        res = rt.connect_rtsp(raw_url, cam_id="reolink_e1_zoom", ptz_cred=ptz_cred)
        return jsonify(res), (200 if res.get("ok") else 400)

    @app.route("/api/v2/camera/ptz", methods=["POST"])
    def api_camera_ptz():
        data = request.get_json(silent=True) or {}
        res = rt.ptz_command(str(data.get("op") or "Stop"), speed=int(data.get("speed", 24)), duration_s=float(data.get("duration_s", 0.35)))
        return jsonify(res), (200 if res.get("ok") else 400)

    @app.route("/api/v2/video/select", methods=["POST"])
    def api_video_select():
        data = request.get_json(silent=True) or {}
        raw_vp = str(data.get("video_path") or "").strip()
        if not raw_vp:
            return jsonify({"ok": False, "error": "Kein Videopfad angegeben"}), 400
        try:
            vp = Path(raw_vp).resolve()
            allowed_root = rt.allowed_video_dir.resolve()
            vp.relative_to(allowed_root)
        except Exception:
            return jsonify({"ok": False, "error": "Zugriff verweigert: nur Videos aus dem freigegebenen Ordner erlaubt"}), 403
        if vp.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
            return jsonify({"ok": False, "error": "Ungueltiges Videoformat"}), 400
        static_blocks = None
        if vp.stem.startswith("sim_blender_"):
            sc = vp.stem.replace("sim_blender_", "")
            tj = Path(f"dataset/sim_blender/traj_{sc}.json")
            if tj.exists():
                try:
                    import json as _json
                    static_blocks = _json.loads(tj.read_text(encoding="utf-8")).get("static_blocks")
                except Exception:
                    pass
        res = rt.select_video(vp, static_blocks=static_blocks)
        return jsonify(res), (200 if res.get("ok") else 400)

    @app.route("/api/v2/stream", methods=["GET"])
    def api_stream():
        def gen():
            last_s = -1
            while rt.running:
                with rt._frame_cond:
                    while rt.running and rt._jpeg_seq == last_s:
                        rt._frame_cond.wait(timeout=0.5)
                    jpg = rt._latest_jpeg
                    last_s = rt._jpeg_seq
                if jpg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"

        return Response(stream_with_context(gen()), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app
