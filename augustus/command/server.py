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

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, stream_with_context

from augustus.assistant.advisor import SituationAdvisor
from augustus.command.audit import AnonymousAuditLogger
from augustus.contracts import AlertProposal, LaserPoint, SituationSnapshot, SpatialFrame
from augustus.perception.pipeline import PerceptionPipeline
from augustus.sensors.camera_source import VideoFileSensor
from augustus.situation.engine import SituationEngine
from augustus.spatial.projector import SpatialProjector
from crowd_physics import CrowdPhysicsEngine


class AugustusV2Runtime:
    """Entkoppelte 6-Schichten-Laufzeit: 20+ FPS Live-Display + asynchroner KI-Worker."""

    def __init__(
        self,
        video_path: Optional[Path] = None,
        enable_ai: bool = True,
        audit_path: Path = Path("logs/v2_audit.jsonl"),
    ) -> None:
        self.video_path = self._resolve_video(video_path)
        self.sensor = VideoFileSensor(self.video_path, cam_id="cam_main", realtime=True) if self.video_path else None
        self.perception = PerceptionPipeline(enable_yolo=enable_ai, enable_heads=enable_ai, enable_pose=enable_ai)
        self.spatial = SpatialProjector(cell_size_m=2.0)
        self.situation = SituationEngine(cell_size_m=2.0)
        self.advisor = SituationAdvisor()
        self.audit = AnonymousAuditLogger(log_path=audit_path)

        self.running = False
        self.heatmap_enabled = True
        self._lock = threading.Lock()
        self._cap_cond = threading.Condition(self._lock)
        self._frame_cond = threading.Condition(self._lock)

        self._latest_sf: Any = None
        self._latest_seq = 0
        self._latest_jpeg: Optional[bytes] = None
        self._jpeg_seq = 0
        self._display_fps = 0.0
        self._ai_hz = 0.0

        self._last_spatial: Optional[SpatialFrame] = None
        self._last_situation: SituationSnapshot = SituationSnapshot(ts_wall=time.time(), cam_id="cam_main")
        self._proposals: Dict[str, AlertProposal] = {}
        self._t_disp: Optional[threading.Thread] = None
        self._t_ai: Optional[threading.Thread] = None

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
            hm_on = self.heatmap_enabled

        if hm_on and sp is not None and sp.persons:
            pts_hm = [{"u_norm": p.u_norm, "v_norm": p.v_norm} for p in sp.persons if p.hits >= 2]
            if pts_hm:
                CrowdPhysicsEngine.draw_density_heatmap(disp, pts_hm, alpha=0.28)

        if sp is not None:
            for p in sp.persons:
                if p.hits < 2 or (p.state == "coasting" and p.missed_s > 1.2):
                    continue
                px = int(round(p.u_norm * dw))
                py = int(round(p.v_norm * dh))
                spd = (p.vx_ms ** 2 + p.vy_ms ** 2) ** 0.5
                col = (80, 255, 130) if spd >= 0.45 else (232, 213, 63)
                cv2.circle(disp, (px, py), 2, col, -1, cv2.LINE_AA)

        hud = (
            f"AUGUSTUS v2 | VID {self._display_fps:.0f} FPS · KI {self._ai_hz:.1f} Hz | "
            f"PERS:{sit.person_count} · DICHTE:{sit.max_density_pm2:.1f}/m2 · "
            f"CALIB:{sit.depth_calib_source.upper()} · LAGE:{sit.risk_level}"
        )
        cv2.rectangle(disp, (0, 0), (dw, 24), (11, 15, 20), -1)
        cv2.putText(disp, hud, (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (232, 237, 242), 1, cv2.LINE_AA)
        return disp

    def _display_loop(self) -> None:
        frames = 0
        t0 = time.monotonic()
        target_dt = 1.0 / 25.0
        while self.running:
            lt0 = time.monotonic()
            if self.sensor is None:
                time.sleep(0.1)
                continue
            sf = self.sensor.read_frame()
            if sf is None:
                time.sleep(0.05)
                continue
            with self._cap_cond:
                self._latest_sf = sf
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
                last_seq = self._latest_seq

            pf = self.perception.process(sf)
            sp = self.spatial.project(pf)
            work = cv2.resize(sf.frame_bgr, (640, 360), interpolation=cv2.INTER_AREA)
            sit = self.situation.evaluate(sp, work_bgr=work, pose_counts=pf.pose_result.get("counts"))

            with self._lock:
                self._last_spatial = sp
                self._last_situation = sit
                for prop in sit.proposals:
                    self._proposals[prop.proposal_id] = prop
                    if len(self._proposals) > 30:
                        oldest = next(iter(self._proposals))
                        self._proposals.pop(oldest, None)

            ticks += 1
            now = time.monotonic()
            if now - t0 >= 1.0:
                self._ai_hz = ticks / (now - t0)
                ticks = 0
                t0 = now

    def decide_proposal(self, proposal_id: str, decision: str) -> Optional[Dict[str, Any]]:
        if decision not in ("approved", "dismissed"):
            return None
        with self._lock:
            prop = self._proposals.get(proposal_id)
            if prop is None:
                return None
            prop.status = decision
            out = prop.to_dict()
        self.audit.log_event("proposal_decision", {"proposal": out, "decision": decision})
        return out


V2_DASHBOARD_HTML = """<!doctype html>
<html lang="de"><head><meta charset="utf-8"/>
<title>Augustus Aerial v2 — Leitstand</title>
<style>
  body { margin:0; background:#0b0f14; color:#e8edf2; font-family:system-ui,sans-serif; display:grid; grid-template-columns:1fr 360px; height:100vh; }
  .main { display:flex; flex-direction:column; border-right:1px solid #1a222c; }
  .bar { padding:10px 16px; background:#111720; border-bottom:1px solid #1a222c; display:flex; justify-content:space-between; align-items:center; font-family:monospace; font-size:13px; }
  .cyan { color:#3fd5e8; }
  .video-wrap { flex:1; display:flex; align-items:center; justify-content:center; background:#070a0e; overflow:hidden; }
  .video-wrap img { max-width:100%; max-height:100%; object-fit:contain; }
  .side { padding:14px; overflow-y:auto; background:#0f141c; display:flex; flex-direction:column; gap:12px; }
  .card { background:#151c26; border:1px solid #222d3a; border-radius:6px; padding:12px; }
  .card h3 { margin:0 0 8px 0; font-size:12px; letter-spacing:0.08em; color:#8a97a6; text-transform:uppercase; }
  .kv { font-family:monospace; font-size:13px; line-height:1.6; }
  .btn { background:#1a222c; color:#e8edf2; border:1px solid #2b3847; padding:6px 10px; border-radius:4px; cursor:pointer; font-family:monospace; font-size:12px; }
  .btn:hover { border-color:#3fd5e8; color:#3fd5e8; }
  .prop { border-left:3px solid #f59e0b; padding-left:8px; margin-bottom:8px; }
  .prop.critical { border-left-color:#f87171; }
</style></head><body>
  <div class="main">
    <div class="bar">
      <span><strong class="cyan">AUGUSTUS AERIAL v2</strong> · EDGE-LAGEBILD</span>
      <span id="topStatus">INITIALISIERE...</span>
    </div>
    <div class="video-wrap"><img src="/api/v2/stream" alt="Live-Lagebild"/></div>
  </div>
  <div class="side">
    <div class="card">
      <h3>Lage-Kennzahlen (Schicht 4)</h3>
      <div class="kv" id="metricsBox">Lädt...</div>
    </div>
    <div class="card">
      <h3>Regel-Vorschläge (Mensch entscheidet)</h3>
      <div id="proposalsBox" class="kv">Keine offenen Vorschläge.</div>
    </div>
    <div class="card">
      <h3>Assistenz-Briefing (Schicht 5, nur beratend)</h3>
      <div id="briefingBox" class="kv" style="margin-bottom:8px;">—</div>
      <button class="btn" onclick="loadBriefing()">BRIEFING ERSTELLEN</button>
    </div>
  </div>
<script>
async function poll(){
  try{
    const r = await fetch('/api/v2/situation');
    const s = await r.json();
    document.getElementById('topStatus').textContent = `LAGE: ${s.risk_level} · ${s.person_count} P · ${s.max_density_pm2}/m2`;
    document.getElementById('metricsBox').innerHTML =
      `Personen: ${s.person_count} (${s.moving_count} bewegt)<br>`+
      `Max. Dichte: ${s.max_density_pm2} Pers./m²<br>`+
      `Helbing-Druck: ${s.helbing_pressure}<br>`+
      `Divergenz: ${s.divergence}<br>`+
      `Tiefen-Eichung: ${s.depth_calib_source}`;
    const pb = document.getElementById('proposalsBox');
    if(!s.proposals || !s.proposals.length){ pb.textContent = 'Keine offenen Vorschläge.'; }
    else {
      pb.innerHTML = s.proposals.map(p => `
        <div class="prop ${p.severity}">
          <strong>${p.title}</strong> (${p.status})<br>${p.reason}<br>
          <button class="btn" onclick="decide('${p.id}','approved')">Freigeben</button>
          <button class="btn" onclick="decide('${p.id}','dismissed')">Verwerfen</button>
        </div>`).join('');
    }
  }catch(e){}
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
setInterval(poll, 1000); poll();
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
        return jsonify(snap)

    @app.route("/api/v2/map3d", methods=["GET"])
    def api_map3d():
        return jsonify(rt.spatial.map3d.export_lite_json())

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
        if rt.sensor is not None:
            rt.sensor.set_laser_points(lpts)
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
