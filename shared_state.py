#!/usr/bin/env python3
"""
Zentrales Blackboard (SharedState) für das autonome Drohnen-System:
- Layer 0:   RosettaDrone / AirSim Controller & SafetyGate (20 Hz)
- Layer 0.5: DirectML YOLO-seg + SegFormer + DepthAnything + Visual Odometry + WorldModel3D
- Layer 1:   Deterministische Python-Skills & 10-Hz Reflex-/Kompetenz-Engine
- Layer 2:   DeepSeek-V4.1-Flash Commander (Tool-Harness, ereignisgesteuert)
"""

import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional

from temporal_memory import TemporalMemory
from visual_odometry import VisualOdometry
from world_model_3d import WorldModel3D


class SharedState:
    """Thread-sicheres Blackboard für alle Schichten."""

    def __init__(
        self,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        desk_mode: bool = True,
        video_source_mode: str = "drone",
    ) -> None:
        self.lock = threading.Lock()
        self.user_event = threading.Event()
        self.frame_cond = threading.Condition()
        self.raw_frame_cond = threading.Condition()
        self.running = True
        self.on_event = on_event

        # Betriebsmodus & Videoquelle
        self.desk_mode: bool = desk_mode
        self.video_source_mode: str = video_source_mode  # "drone" | "webcam" | "sim"
        self.loop_enabled: bool = True
        self.active_skill: Optional[str] = None
        self.last_skill_result: Optional[Dict[str, Any]] = None
        self.harness_state: str = "IDLE"
        self.thinking_override: str = "auto"  # "auto" | "none" | "low" | "high"
        self.last_thinking_tier: str = "none"
        self.last_thinking_reason: str = ""
        self.pending_scene_event: Optional[Dict[str, Any]] = None
        # FIX-1: Autonomie-Sperre nach manueller Landung / Stopp. Nur ein neuer Pilot-Auftrag hebt sie auf.
        self.autonomy_hold: bool = False
        self.autonomy_hold_reason: str = ""
        # FIX-1: Wurde der laufende Commander-Zyklus vom Piloten (Chat) ausgelöst?
        self.cycle_user_initiated: bool = False
        self.temporal = TemporalMemory()
        self.world_model = WorldModel3D()
        self.vo = VisualOdometry()
        self.competence: Dict[str, Any] = {"overall": 1.0, "summary_line": "Kompetenz 1.00 (initial)"}
        self.site_id: str = "default"
        self.reflex_engine: Any = None
        self.episodic_memory: Any = None
        # Token- & Aufruf-Zähler für metrics.py
        self.llm_calls_total: int = 0
        self.llm_prompt_tokens: int = 0
        self.llm_completion_tokens: int = 0

        # Live-Daten aus Layer 0.5 (YOLO + SegFormer + Tracker)
        self.raw_frame: Any = None
        self.raw_frame_seq: int = 0
        self.annotated_frame: Any = None
        self.annotated_jpeg: Optional[bytes] = None
        self.annotated_seq: int = 0
        self.mjpeg_viewers: int = 0  # W6: Overlay/JPEG-Encoding nur wenn mindestens 1 Zuschauer aktiv!
        self.yolo_objects: List[Dict[str, Any]] = []
        self.live_pointcloud: Dict[str, Any] = {
            "schema": "augustus_live_pointcloud_v1",
            "person_count": 0,
            "cloud_point_count": 0,
            "person_points": [],
            "cloud_points": [],
        }
        self.active_track_id: Optional[int] = None
        # AP3: Aktives Landeziel (wird vom 8-Sektoren-Seitenradar gezielt ausgenommen, alle anderen Hindernisse bremsen weiter!)
        self.landing_target_id: Optional[int] = None
        self.vision_fps: float = 0.0
        self.vision_status: str = "Initialisiere DirectML Vision..."

        # Commander-Blackboard
        self.pending_user_msg: Optional[str] = None
        self.pending_user_image_b64: Optional[str] = None
        self.supervisor_busy: bool = False
        self.mission_contract: Dict[str, Any] = {
            "plan_version": 0,
            "status": "IDLE",
            "goal": "Warte auf Nutzerauftrag.",
            "current_step": "Bereit.",
            "supervisor_hint": "",
            # FIX: Die alten festen 'constraints' (8 m / 3 m) wurden nirgends durchgesetzt und haben den
            # Commander irregeführt. Gültige Grenzen stehen im Flugprofil (SafetyGate.get_profile_info()).
            "done_condition": "",
        }
        self.qwen_logs: Deque[str] = deque(maxlen=20)
        self.last_supervisor_decision: str = "IDLE"
        self.last_supervisor_ts: Optional[str] = None

    def emit(self, event: Dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                pass

    def log_qwen(self, text: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"{ts} | {text}"
        with self.lock:
            self.qwen_logs.append(line)
        self.emit({"type": "qwen_log", "line": line})

    def submit_user_message(self, message: str, image_b64: Optional[str] = None) -> None:
        """Sofort-Unterbrechung: weckt DeepSeek sofort auf."""
        with self.lock:
            self.pending_user_msg = message
            self.pending_user_image_b64 = image_b64
            self.last_skill_result = None
            self.supervisor_busy = True
            # FIX-1: Ein neuer Pilot-Auftrag hebt die Autonomie-Sperre auf.
            self.autonomy_hold = False
            self.autonomy_hold_reason = ""
        self.user_event.set()

    def set_landing_target_id(self, target_id: Optional[int]) -> None:
        """AP3: Setzt oder löscht die Landeziel-ID synchron auf SharedState & WorldModel3D."""
        tid = int(target_id) if target_id is not None else None
        with self.lock:
            self.landing_target_id = tid
        if self.world_model is not None and hasattr(self.world_model, "set_landing_target_id"):
            self.world_model.set_landing_target_id(tid)

    def set_autonomy_hold(self, reason: str) -> None:
        """FIX-1: Sperrt jede selbstständige Flugaktion (Szenen-Events, Skill-Folgeschritte) bis zum nächsten Pilot-Auftrag."""
        with self.lock:
            self.autonomy_hold = True
            self.autonomy_hold_reason = str(reason)
            self.pending_scene_event = None
            self.last_skill_result = None

    def submit_skill_result(self, result: Dict[str, Any]) -> None:
        """AN1-Fix: Ehrlich & direkt — jedes reguläre Skill-Ende weckt DeepSeek genau einmal."""
        with self.lock:
            self.active_skill = None
            if self.autonomy_hold:
                # FIX-1: Ergebnis eines per Landung/Stopp abgebrochenen Skills löst keinen Folgeschritt aus.
                return
            self.last_skill_result = dict(result)
        self.user_event.set()

    def _forward_event_to_harness(self, event: Dict[str, Any]) -> None:
        with self.lock:
            if self.supervisor_busy or self.active_skill is not None or self.pending_user_msg:
                return
            if self.autonomy_hold:
                # FIX-1: Nach Landung/Stopp weckt kein Kamera-Ereignis den Commander mehr auf.
                return
            self.pending_scene_event = dict(event)
        self.emit({"type": "scene_event", "event": event})
        self.user_event.set()

    def submit_scene_event(self, event: Dict[str, Any]) -> None:
        """WN1-Fix: Nicht-blockierend an die Reflex-Queue übergeben (Vision-Thread blockiert nie!)."""
        if self.reflex_engine is not None:
            self.reflex_engine.enqueue_event(event)
            return
        self._forward_event_to_harness(event)

    def set_mission_contract(
        self,
        contract: Dict[str, Any],
        decision: str = "ADJUST_PLAN",
    ) -> Dict[str, Any]:
        with self.lock:
            new_c = dict(self.mission_contract)
            new_c.update(contract)
            new_c["plan_version"] = int(self.mission_contract.get("plan_version", 0)) + 1
            if decision == "COMPLETE":
                new_c["status"] = "IDLE"
                self.active_track_id = None
            self.mission_contract = new_c
            self.last_supervisor_decision = decision
            self.last_supervisor_ts = time.strftime("%H:%M:%S")
            snap = dict(new_c)
        self.emit({"type": "mission_update", "decision": decision, "mission_contract": snap})
        return snap

    def wait_for_annotated_jpeg(self, last_seq: int, timeout: float = 1.0) -> tuple[int, Optional[bytes]]:
        with self.frame_cond:
            if self.annotated_seq == last_seq:
                self.frame_cond.wait(timeout=timeout)
        with self.lock:
            return self.annotated_seq, self.annotated_jpeg

    def get_snapshot(self) -> Dict[str, Any]:
        """S4-Fix: Liest nur atomare Felder unter self.lock; schwere Submodule laufen AUSSERHALB des globalen Locks!"""
        with self.lock:
            snap = {
                "desk_mode": self.desk_mode,
                "video_source_mode": self.video_source_mode,
                "loop_enabled": self.loop_enabled,
                "active_skill": self.active_skill,
                "autonomy_hold": self.autonomy_hold,
                "autonomy_hold_reason": self.autonomy_hold_reason,
                "harness_state": self.harness_state,
                "thinking_override": self.thinking_override,
                "last_thinking_tier": self.last_thinking_tier,
                "last_thinking_reason": self.last_thinking_reason,
                "competence": dict(self.competence),
                "site_id": self.site_id,
                "llm_calls_total": self.llm_calls_total,
                "llm_prompt_tokens": self.llm_prompt_tokens,
                "llm_completion_tokens": self.llm_completion_tokens,
                "active_track_id": self.active_track_id,
                "yolo_objects": list(self.yolo_objects),
                "vision_fps": round(self.vision_fps, 1),
                "vision_status": self.vision_status,
                "mission_contract": dict(self.mission_contract),
                "qwen_logs": list(self.qwen_logs)[-10:],
                "last_supervisor_decision": self.last_supervisor_decision,
                "last_supervisor_ts": self.last_supervisor_ts,
            }
        snap["contact_sheet_enabled"] = self.temporal.contact_sheet_enabled
        snap["watch_enabled"] = self.temporal.watch_enabled
        snap["watch_labels"] = sorted(self.temporal.watch_labels)
        snap["scene_graph"] = self.temporal.get_scene_graph(include_vanished=True, limit=6)
        snap["world_3d"] = self.world_model.get_snapshot(limit=8)
        snap["visual_odometry"] = self.vo.get_status()
        return snap
