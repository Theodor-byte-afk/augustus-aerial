#!/usr/bin/env python3
"""
Produktiver Tool-gesteuerter Drohnen-Harness (`drone_harness.py`) für DeepSeek V4.1 Flash.

Architektur-Garantien:
1. Native DeepSeek `/beta` Function Calling mit `strict: True` (Pydantic-validiert).
2. Adaptives Thinking (`EffortRouter`: none / low / high) inkl. `reasoning_content`-Weitergabe
   im Multi-Turn-Loop, harten `max_tokens`-Caps pro Tier und Auto-Eskalation bei Fehlern.
3. KV-Cache-schonende, strikt append-only `messages[]`-Historie (Text + Tool-Calls); das aktuelle
   Kamerabild + Live-Telemetrie wird NUR ephemer an die allerletzte User-Nachricht angehängt.
4. Strikte TURN-BARRIERE: Lese-Tools laufen parallel, aber pro Turn wird maximal EINE physische
   Aktion oder EIN Python-Skill ausgeführt – danach erzwingt der Harness ein frisches Kamerabild!
5. Deterministische State Machine (`IDLE`, `THINKING`, `EXECUTING_TOOLS`, `RUNNING_SKILL`) mit
   sofortiger Preemption bei Stopp/Not-Landung und Circuit-Breaker bei SafetyGate-Blockaden.
"""

import base64
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
from openai import OpenAI

from effort_router import EffortProfile, EffortRouter
from harness_tools import ToolRegistry

logger = logging.getLogger(__name__)


def encode_frame_b64(frame: Any, max_width: int = 480, quality: int = 72) -> Optional[str]:
    """Kompakte Base64-JPEG-Kodierung (entkoppelt drone_harness vollständig von agents_4layer.py)."""
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


HARNESS_SYSTEM_PROMPT = """Du bist der autonome Flug-Kommandant (Drone Agent Harness) einer DJI Mavic Pro / AirSimNH-Drohne.
Kommuniziere kurz, präzise und wie ein echter Co-Pilot über Funk (1–2 Sätze auf Deutsch, kein Chatbot-Gelaber).

Du steuerst die Drohne AUSSCHLIESSLICH über die bereitgestellten strikten Werkzeuge:
1. **Mehrstufige Missionen -> IMMER deterministische Python-Skills nutzen (`run_*`):**
   - `run_approach_and_photo`: Ziel finden/zentrieren/annähern/Foto (nutzt YOLO11n + Live-Tiefe `front_dist_m`).
   - `run_panorama_scan`: Exakter Rundumblick in N Drehschritten mit Objektzählung & Fotos.
   - `run_search_grid`: Mathematisches Mäander-Suchraster mit Energie-Check & `<50ms` `on_detect`-Reflex (`hover_and_ask`, `photo_and_continue`, `mark_and_continue`).
   - `run_land_on_target`: **Präzisionslandung auf einem Objekt** (z.B. Auto, Landepad, konkretes Dach) per geschlossenem 20-Hz Nadir-Visual-Servoing (Gimbal `-90°`, laufende X/Y-Zentrierung beim Sinken, bricht bei `moving` oder Personen `< 5 m` ab). **WICHTIG:** Bei „lande auf dem Auto / Objekt X / Pad“ SOFORT `run_land_on_target(track_id=..., target_label=...)` aufrufen!
   - `run_fly_over_and_land`: Steigt auf Dach-Übersichtshöhe (~15 m im Wohngebiet / ~28 m bei Hochhäusern), macht bei Bedarf selbstständig einen **360°-Rundumblick**, richtet sich auf das beste bestätigte 3D-Hausdach (`roof_landing_enu`) aus, prüft das Dach physisch per Barometer+Ultraschall und setzt sanft auf (`land: true`). **WICHTIG:** Wenn der Pilot allgemein eine Dachlandung befiehlt, rufe SOFORT `run_fly_over_and_land(over_alt_m=15.0, turn_deg=0, forward_m=0, land=True)` auf!
   - `run_patrol_corridor`: Hindernisfreie Straßen-Patrouille mit Energie-Check & Fotos.
   - `run_explore_unknown`: Aktive Overwatch-Kartierung – fliegt selbstständig blinde Flecken (`frontiers`) per 2.5D-A* an, schließt die 2.5D-Karte per Multi-View-Raycasting und meldet Landeplätze, Engstellen & Orts-Graph für Sub-Drohnen & UGV!
   - `query_3d_world_map` / `get_3d_world_radar` / `get_world_intelligence` / `plan_route_on_map` / `sahi_inspect_scene` / `get_osm_map_context`: Persistente 2.5D/3D-Umgebungskarte (`VOR_UNS`, `HINTER_UNS`, `LINKS`, `RECHTS`, `UNTER_UNS`), 360°-Radar, UGV-Befahrbarkeits-Costmap, sichere Lande-/Rendezvous-Zonen, blinde Flecken (`frontiers`) & lokaler 2D/2.5D-A*-Routenplaner für Sub-Drohnen (`uav_scout`) & Boden-UGVs (`ugv`)!
   - `create_custom_skill` / `list_custom_skills` / `run_custom_skill` / `rollback_custom_skill`: Wenn der Nutzer einen neuen wiederverwendbaren Flug-Skill wünscht (z.B. Quadratflug, Objekt umkreisen), schreibe sauberen Python-Code mit `def run(ctx, params):`, der automatisch per AST + MockDrone-Dry-Run geprüft wird!
2. **Direkte Einzelbefehle -> Flug-Primitive (`takeoff`, `set_altitude`, `turn`, `move`, `set_gimbal`, `take_photo`, `land`, `hover`, `sim_reset`).**
   - `move` fliegt bis zu 20 m in einem Aufruf (intern sichere Einzelschritte). Für "fliege X Meter" KEINEN Custom-Skill schreiben – `move` nutzen und `flown_m` im Ergebnis prüfen.
   - **Autonomie-Sperre:** Steht im Lagebild `autonomy_hold: true`, hat der Pilot gelandet/gestoppt. Dann KEINE Flugaktionen (auch kein Takeoff/Steigen) – nur melden und auf einen neuen Pilot-Auftrag warten. Eine Landung des Piloten ist NIE ein "ungewollter Sinkflug".
   - Grenzen stehen in `flight_limits` (Profil). Nenne keine anderen Höhen-/Abstandsgrenzen.
   - Falls die Drohne im **AirSim-Simulator** physisch in einem Baum oder Gebäude feststeckt (`airsim_collided: true` oder `downward_ultrasonic_m < 0.4` in großer Höhe) und selbst nicht freikommt, nutze `sim_reset` (nur im Simulator verfügbar!).
3. **Turn-Barriere beachten:**
   - Lese-Tools (`get_flight_state`, `get_detected_objects`, `read_obsidian_note`, `log_to_tagebuch`) darfst du frei bündeln.
   - Setze pro Turn **höchstens EIN physisches Flug-Tool oder EINEN `run_*`-Skill** ab! Nach jeder physischen Aktion erhältst du automatisch ein frisches Kamerabild und neue Telemetrie.
4. **Zeit- & Raumverständnis (2×2 Zeitstreifen + 3D Scene Graph):**
   - Das angehängte Bild ist ein **2×2-Zeitstreifen (Contact Sheet)** der letzten ~3 Sekunden: oben links `T-3s` → oben rechts `T-2s` → unten links `T-1s` → unten rechts **`JETZT`** (grün markiert). Nutze ihn, um Bewegung, Richtung und Veränderungen sofort zu erkennen!
   - Im Lagebild steht zusätzlich `scene_graph`: ein rollendes 35-Sekunden-Raumgedächtnis inkl. `motion` (`nähert_sich`, `bewegt_links`, `stationär`) und `turn_hint_deg` (genauer Drehwinkel, auch für kurz aus dem Bild verschwundene Objekte!).
   - Wenn der Nutzer Live-Überwachung wünscht (*„beobachte live und melde wenn ein Auto kommt“*), aktiviere `set_live_watcher(enabled=True, ...)`.
5. **Wenn ein `skill_ergebnis` oder `Live-Szenen-Event` gemeldet wird:**
   - Beurteile das Ergebnis kurz (ggf. `log_to_tagebuch` bei wichtigen Funden/Abschlüssen) und gib dem Piloten eine knappe Funk-Rückmeldung!
6. **Sicherheit:** Im `desk_mode: true` sind Motoren & Flug-Skills gesperrt – nutze dann nur Kamera/Gimbal/Tracking/Lesen."""


class DroneHarness:
    """Thread-sicherer Tool-Calling-Agent-Harness mit State Machine & KV-Cache-Schutz."""

    MAX_TOOL_ROUNDS = 6
    MAX_HISTORY_TURNS = 10  # Erst nach 10 abgeschlossenen Aufträgen am Stück ältesten Block kürzen (KV-Cache!)

    def __init__(
        self,
        state: Any,
        drone: Any,
        vault: Any,
        skill_runner: Any,
        gatekeeper: Any = None,
        vision_tracker: Any = None,
        osm_prior: Any = None,
        reflex_engine: Any = None,
        fleet_manager: Any = None,
        model: str = "deepseek-flash",
        on_system2_result: Optional[Callable[[str, str, bool, float], None]] = None,
    ) -> None:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY fehlt in .env!")
        # A2-Fix: Hartes 30-s-Timeout gegen hängende Cloud-Requests!
        self.client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com/beta", timeout=30.0)
        self.state = state
        self.drone = drone
        self.vault = vault
        self.skill_runner = skill_runner
        self.gatekeeper = gatekeeper
        self.vision_tracker = vision_tracker
        self.osm_prior = osm_prior
        self.reflex_engine = reflex_engine
        self.fleet_manager = fleet_manager
        self.model = model
        self.on_system2_result = on_system2_result

        self.router = EffortRouter()
        self.registry = ToolRegistry(
            state=state,
            drone=drone,
            vault=vault,
            skill_runner=skill_runner,
            gatekeeper=gatekeeper,
            vision_tracker=vision_tracker,
            osm_prior=osm_prior,
            reflex_engine=reflex_engine,
            fleet_manager=fleet_manager,
        )

        self._thread: Optional[threading.Thread] = None
        self._history: List[Dict[str, Any]] = []  # Strikt append-only (Text + Tool-Calls, KEINE Bilder!)
        self._completed_user_turns: int = 0
        self._preempt_ev = threading.Event()
        self.harness_state: str = "IDLE"  # IDLE | THINKING | EXECUTING_TOOLS | RUNNING_SKILL
        self._last_radio_text: str = ""
        self._last_radio_ts: float = 0.0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def preempt(self) -> None:
        """Unterbricht laufende Tool-Runden sofort (z.B. bei Stopp / Not-Landung / neuem Befehl)."""
        self._preempt_ev.set()

    def set_thinking_override(self, mode: str) -> str:
        chosen = self.router.set_override(mode)
        with self.state.lock:
            self.state.thinking_override = chosen
        return chosen

    def _set_harness_state(self, new_state: str, tier: Optional[str] = None, tier_reason: str = "") -> None:
        self.harness_state = new_state
        with self.state.lock:
            self.state.harness_state = new_state
            if tier is not None:
                self.state.last_thinking_tier = tier
                self.state.last_thinking_reason = tier_reason

    def _compact_context_block(self, desk_mode: bool) -> str:
        t = self.drone.get_status()
        with self.state.lock:
            raw_objs = list(self.state.yolo_objects)
            track_id = self.state.active_track_id
            active_skill = self.state.active_skill
        # AP7: Vor dem Kürzen auf 8 Objekte nach Relevanz sortieren -> aktive Track-ID zuerst, dann nächste Distanz!
        raw_objs.sort(
            key=lambda o: (
                0 if (track_id is not None and int(o.get("id", -1)) == int(track_id)) else 1,
                0 if o.get("source") == "yolo" else 1,
                float(o.get("d_front_m") or o.get("d_center_m") or 999.0),
            )
        )
        objs = raw_objs[:8]
        scene_graph = self.state.temporal.get_scene_graph(include_vanished=True, limit=6)
        world_3d = self.state.world_model.get_snapshot(limit=8) if hasattr(self.state, "world_model") else None
        snap = {
            "desk_mode": desk_mode,
            "telemetry": {
                "mode": t.get("flight_mode"),
                "armed": t.get("armed"),
                "alt_m": t.get("rel_alt_m"),
                "hdg_deg": t.get("heading_deg"),
                "gimbal_deg": t.get("gimbal_pitch_deg"),
                "front_dist_m": t.get("front_dist_m"),
                "front_stereo_m": t.get("front_stereo_m"),
                "downward_ultrasonic_m": t.get("downward_ultrasonic_m"),
                "battery_pct": t.get("battery_pct"),
                "airsim_collided": bool(t.get("airsim_collided", False)),
                "airsim_collision_object": t.get("airsim_collision_object"),
                "sim_level": t.get("sim_level"),
                "vo_speed_mps": self.state.vo.get_status().get("vo_speed_mps", 0.0) if hasattr(self.state, "vo") else 0.0,
                "vo_drift_alert": self.state.vo.get_status().get("drift_alert", False) if hasattr(self.state, "vo") else False,
            },
            "active_track_id": track_id,
            "active_skill": active_skill,
            # FIX: echte, durchgesetzte Grenzen statt der früheren toten 'constraints' + Autonomie-Sperre
            "flight_limits": {
                **self.drone.safety.get_profile_info(),
                "max_altitude_now_m": self.drone.safety.max_altitude_for(t),
            },
            "autonomy_hold": bool(getattr(self.state, "autonomy_hold", False)),
            "autonomy_hold_reason": getattr(self.state, "autonomy_hold_reason", ""),
            "competence": (getattr(self.state, "competence", {}) or {}).get("summary_line", "Kompetenz 1.00"),
            "skill_experience": (
                self.state.episodic_memory.prompt_summary()
                if getattr(self.state, "episodic_memory", None) is not None
                else ""
            ),
            "yolo_objects": objs,
            "scene_graph_35s": scene_graph,
            "world_3d_map": {
                "landmark_count": world_3d.get("landmark_count", 0) if world_3d else 0,
                "grid_cells_total": world_3d.get("grid_cells_total", 0) if world_3d else 0,
                "mapped_area_m2": world_3d.get("mapped_area_m2", 0.0) if world_3d else 0.0,
                "ugv_traversable_m2": world_3d.get("ugv_traversable_m2", 0.0) if world_3d else 0.0,
                "best_roof_target": world_3d.get("best_roof_target") if world_3d else None,
                "landing_zones": world_3d.get("landing_zones", []) if world_3d else [],
                "top_frontiers": world_3d.get("top_frontiers", []) if world_3d else [],
                "ego_zones": world_3d.get("ego_zones", {}) if world_3d else {},
                "radar_8": world_3d.get("radar_8", []) if world_3d else [],
                "relations": world_3d.get("relations", {}) if world_3d else {},
            },
        }
        return json.dumps(snap, ensure_ascii=False)

    def _build_api_messages(
        self,
        ephemeral_user_text: str,
        ephemeral_img_b64: Optional[str],
        thinking_enabled: bool,
    ) -> List[Dict[str, Any]]:
        """
        Baut das ausgehende `messages[]`-Array:
        - System + unveränderte append-only `_history` (100% KV-Cache-Präfix!)
        - Aktuelles Kamerabild + Live-Snapshot NUR ephemer in der allerletzten User-Nachricht!
        - Sichert `reasoning_content`-Kompatibilität bei Tier-Wechseln (`none` <-> `low`/`high`).
        """
        msgs: List[Dict[str, Any]] = [{"role": "system", "content": HARNESS_SYSTEM_PROMPT}]
        for m in self._history:
            entry = dict(m)
            if entry.get("role") == "assistant" and thinking_enabled and "reasoning_content" not in entry:
                entry["reasoning_content"] = ""
            elif entry.get("role") == "assistant" and not thinking_enabled and "reasoning_content" in entry:
                entry.pop("reasoning_content", None)
            msgs.append(entry)

        # Letzte ephemere User-Nachricht inkl. frischem Bild (wird NICHT mit Bild in `_history` gespeichert!)
        if ephemeral_img_b64:
            msgs.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ephemeral_user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ephemeral_img_b64}"}},
                    ],
                }
            )
        else:
            msgs.append({"role": "user", "content": ephemeral_user_text})
        return msgs

    def _prune_history_if_needed(self) -> None:
        """Kürzt die append-only Historie erst nach MAX_HISTORY_TURNS am Stück an einer sauberen User-Grenze."""
        if self._completed_user_turns < self.MAX_HISTORY_TURNS:
            return
        # Älteste ~5 User-Turns am Stück entfernen -> neuer stabiler KV-Cache-Block!
        user_indices = [i for i, m in enumerate(self._history) if m.get("role") == "user"]
        if len(user_indices) > 5:
            cut = user_indices[len(user_indices) - 5]
            self._history = self._history[cut:]
            self._completed_user_turns = 5

    def _call_deepseek(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        profile: EffortProfile,
    ) -> Any:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": profile.max_tokens,
            "extra_body": profile.extra_body,
        }
        if profile.reasoning_effort is not None:
            kwargs["reasoning_effort"] = profile.reasoning_effort
        if profile.tier == "none":
            kwargs["temperature"] = 0.1
        return self.client.chat.completions.create(**kwargs)

    def _run_mission_cycle(
        self,
        user_msg: Optional[str],
        user_img_b64: Optional[str],
        skill_res: Optional[Dict[str, Any]],
        scene_event: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._preempt_ev.clear()
        with self.state.lock:
            desk_mode = bool(self.state.desk_mode)
            self.state.supervisor_busy = True
            # FIX-1: Merkt sich, ob dieser Zyklus vom Piloten kam (Tools prüfen das vor Flugaktionen).
            self.state.cycle_user_initiated = bool(user_msg)
            hold_now = bool(self.state.autonomy_hold)
        is_jev_escalation = bool(scene_event and scene_event.get("event_type") == "JEV_SYSTEM2_ESCALATION")
        jev_decision_id = str(scene_event.get("decision_id") or "") if is_jev_escalation and scene_event else ""
        if hold_now and not user_msg and not is_jev_escalation:
            # FIX-1: Nach Landung/Stopp keine selbstständigen Folgeschritte – erst ein neuer Pilot-Auftrag.
            with self.state.lock:
                self.state.supervisor_busy = False
            return
        if user_msg:
            # FIX-1: Neues Ziel sofort setzen, damit ein abgebrochener alter Auftrag nicht wieder auflebt.
            self.state.set_mission_contract(
                {"status": "ACTIVE", "goal": user_msg[:80], "current_step": "Commander plant...", "supervisor_hint": ""},
                decision="ADJUST_PLAN",
            )

        # Bei neuem Pilot-Auftrag einen ggf. noch laufenden alten Skill sauber abbrechen
        if user_msg and self.skill_runner.is_running():
            self.skill_runner.stop()
            with self.state.lock:
                self.state.active_skill = None

        tools = self.registry.get_openai_tools(desk_mode=desk_mode)
        error_streak = 0
        gate_block_streak = 0
        launched_skill_name: Optional[str] = None
        did_land = False
        all_action_notes: List[str] = []

        # Initialer Prompt-Text für diesen Zyklus (rein Text für append-only `_history`)
        if user_msg:
            cycle_text = f"Pilot-Auftrag: {user_msg}"
        elif skill_res is not None:
            cycle_text = f"Skill-Ergebnis ({skill_res.get('skill', '?')}): {json.dumps(skill_res, ensure_ascii=False)}"
        elif scene_event is not None:
            if is_jev_escalation:
                cycle_text = (
                    "SYSTEM-2-ESKALATION durch Jev/Triage (Routing by Confidence): "
                    "Bewerte den kompakten 3D-Szenengraph, die Rettungsgassenbreite und die OSM-Ausweichwege. "
                    "Fliege NICHT über Menschenmengen und entsende Kräfte NICHT automatisch (Mensch bestätigt). "
                    "Gib in 1-2 knappen Sätzen auf Deutsch deine Lage-Zweitmeinung inkl. Entlastungsroute und Einheiten-Empfehlung ab: "
                    f"{json.dumps(scene_event, ensure_ascii=False)}"
                )
            else:
                cycle_text = f"Live-Szenen-Event ({scene_event.get('event_type', '?')}): {json.dumps(scene_event, ensure_ascii=False)}"
        else:
            with self.state.lock:
                self.state.supervisor_busy = False
            return

        # Bei Live-Monitor-Puls: nur melden wenn es etwas Neues gibt (kein Chat-Spam!)
        is_live_pulse = bool(scene_event and scene_event.get("event_type") == "LIVE_PULSE")

        # Erste User-Nachricht persistent (ohne Bild!) vorbereiten
        initial_context = self._compact_context_block(desk_mode)
        persistent_user_text = f"{cycle_text}\n[Live-Lagebild]: {initial_context}"

        try:
            for round_idx in range(self.MAX_TOOL_ROUNDS):
                if not self.state.running or self._preempt_ev.is_set():
                    break

                telem = self.drone.get_status()
                profile = self.router.select(
                    user_msg=user_msg if round_idx == 0 else None,
                    is_skill_debrief=(skill_res is not None and round_idx == 0),
                    error_streak=error_streak,
                    is_airborne=bool(telem.get("armed") and float(telem.get("rel_alt_m") or 0.0) >= 0.8),
                    turn_idx=round_idx,
                )
                self._set_harness_state("THINKING", tier=profile.tier, tier_reason=profile.reason)
                self.state.emit(
                    {
                        "type": "supervisor_thinking",
                        "woken_by_user": bool(user_msg),
                        "thinking_tier": profile.tier,
                        "thinking_label": profile.label,
                        "thinking_reason": profile.reason,
                    }
                )

                # Frisches 2×2 Temporal Contact Sheet (oder Einzelbild) NUR ephemer anhängen!
                with self.state.lock:
                    raw_frame = None if self.state.raw_frame is None else self.state.raw_frame.copy()
                if round_idx == 0 and user_img_b64:
                    img_b64 = user_img_b64
                elif self.state.temporal.contact_sheet_enabled:
                    img_b64 = self.state.temporal.build_contact_sheet_b64(fallback_frame=raw_frame, quality=74)
                else:
                    img_b64 = encode_frame_b64(raw_frame, max_width=480, quality=72)

                if round_idx == 0:
                    ephemeral_text = persistent_user_text
                else:
                    # Nach einer physischen Turn-Barriere bekommt DeepSeek das frische Bild + neue Telemetrie!
                    ephemeral_text = (
                        f"Aktualisiertes Kamerabild & Telemetrie nach Schritt {round_idx}: "
                        f"{self._compact_context_block(desk_mode)}"
                    )

                thinking_enabled = profile.tier != "none"
                api_msgs = self._build_api_messages(
                    ephemeral_user_text=ephemeral_text,
                    ephemeral_img_b64=img_b64,
                    thinking_enabled=thinking_enabled,
                )

                t0 = time.monotonic()
                resp = self._call_deepseek(api_msgs, tools=tools, profile=profile)
                ms = int((time.monotonic() - t0) * 1000)
                usage = getattr(resp, "usage", None)
                with self.state.lock:
                    self.state.llm_calls_total += 1
                    if usage is not None:
                        self.state.llm_prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                        self.state.llm_completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

                # A1-Fix: Direkt nach API-Antwort auf Preempt prüfen (Stopp/Not-Landung während LLM-Denkzeit!)
                if not self.state.running or self._preempt_ev.is_set():
                    break

                msg = resp.choices[0].message
                rc = getattr(msg, "reasoning_content", None)
                assistant_text = (msg.content or "").strip()
                tool_calls = list(msg.tool_calls or [])

                # Jetzt User-Nachricht (ohne Bild!) + Assistant-Nachricht (inkl. reasoning_content!) append-only speichern
                self._history.append({"role": "user", "content": ephemeral_text})
                assistant_record: Dict[str, Any] = {
                    "role": "assistant",
                    "content": assistant_text or "",
                }
                if rc is not None:
                    assistant_record["reasoning_content"] = rc
                if tool_calls:
                    assistant_record["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in tool_calls
                    ]
                self._history.append(assistant_record)

                # Fall A: Keine Tool-Calls -> Auftrag abgeschlossen, Funk-Antwort senden!
                if not tool_calls:
                    norm_txt = " ".join(assistant_text.lower().split())
                    self._last_radio_text = norm_txt
                    self._last_radio_ts = time.monotonic()
                    final_contract = self.state.set_mission_contract(
                        {
                            "status": "IDLE",
                            "goal": user_msg[:80] if user_msg else self.state.mission_contract.get("goal", ""),
                            "current_step": "Live-Überwachung aktiv" if self.state.temporal.watch_enabled else ("Gelandet – Standby" if did_land else "Abgeschlossen"),
                            "supervisor_hint": "",
                        },
                        decision="COMPLETE",
                    )
                    self.state.emit(
                        {
                            "type": "supervisor_result",
                            "decision": "COMPLETE",
                            "latency_ms": ms,
                            "thinking_tier": profile.tier,
                            "thinking_label": profile.label,
                            "thinking_reason": profile.reason,
                            "chat_to_user": assistant_text or "Auftrag erledigt.",
                            "immediate_actions": all_action_notes,
                            "mission_contract": final_contract,
                            "notes": self.vault.list_notes(),
                        }
                    )
                    self._completed_user_turns += 1
                    self._prune_history_if_needed()
                    if is_jev_escalation and jev_decision_id and self.on_system2_result is not None:
                        try:
                            self.on_system2_result(
                                jev_decision_id,
                                assistant_text or "System-2-Lageprüfung abgeschlossen.",
                                True,
                                float(ms),
                            )
                        except Exception:
                            pass
                    break

                # Fall B: Tool-Calls ausführen – mit strikter TURN-BARRIERE für physische Aktionen/Skills!
                self._set_harness_state("EXECUTING_TOOLS", tier=profile.tier, tier_reason=profile.reason)
                physical_used = False
                round_had_error = False
                round_notes: List[str] = []

                for tc in tool_calls:
                    # A1-Fix: Vor JEDEM Tool-Call Preempt prüfen!
                    if not self.state.running or self._preempt_ev.is_set():
                        break
                    t_name = tc.function.name
                    kind = self.registry.get_kind(t_name)
                    try:
                        t_args = json.loads(tc.function.arguments or "{}")
                    except Exception:
                        t_args = {}

                    # TURN-BARRIERE: Maximal 1 physisches Tool (`action` oder `skill`) pro Turn!
                    if kind in ("action", "skill") and physical_used:
                        t_result = {
                            "ok": False,
                            "skipped_by_turn_barrier": True,
                            "message": (
                                "TURN-BARRIERE: Pro Turn darf nur EINE physische Aktion oder EIN Skill laufen. "
                                "Werte erst das neue Kamerabild und die Telemetrie im nächsten Turn aus!"
                            ),
                        }
                        self.state.log_qwen(f"[BARRIER] {t_name} zurückgestellt (1 physische Aktion/Turn)")
                    else:
                        if kind in ("action", "skill"):
                            physical_used = True
                        t_result = self.registry.execute(t_name, t_args)
                        t_ok = bool(t_result.get("ok", False))
                        t_msg = t_result.get("message") or t_result.get("error") or json.dumps(t_result, ensure_ascii=False)[:140]
                        self.state.log_qwen(
                            f"[HARNESS {profile.tier.upper()} {ms}ms] {t_name}({t_args}) => {t_msg}"
                        )
                        round_notes.append(f"{t_name}: {t_msg}")
                        all_action_notes.append(f"{t_name}: {t_msg}")

                        if t_ok:
                            if t_name == "land":
                                did_land = True
                            if kind == "skill" and t_result.get("skill_started"):
                                launched_skill_name = str(t_result["skill_started"])
                            gate_block_streak = 0
                        else:
                            round_had_error = True
                            if "SAFETY_GATE" in str(t_msg):
                                gate_block_streak += 1

                    self._history.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(t_result, ensure_ascii=False, default=str),
                        }
                    )

                if round_had_error:
                    error_streak += 1
                else:
                    error_streak = 0

                # Wenn ein asynchroner Python-Skill gestartet wurde -> LLM pausiert, Skill übernimmt bei 10–20 Hz!
                if launched_skill_name is not None:
                    self._set_harness_state("RUNNING_SKILL", tier=profile.tier, tier_reason=profile.reason)
                    upd_c = self.state.set_mission_contract(
                        {
                            "status": "ACTIVE",
                            "mission_mode": "ONE_SHOT",
                            "goal": user_msg[:80] if user_msg else self.state.mission_contract.get("goal", ""),
                            "current_step": f"Python-Skill aktiv: {launched_skill_name}",
                            "supervisor_hint": "",
                        },
                        decision="ADJUST_PLAN",
                    )
                    self.state.emit(
                        {
                            "type": "supervisor_result",
                            "decision": "ADJUST_PLAN",
                            "latency_ms": ms,
                            "thinking_tier": profile.tier,
                            "thinking_label": profile.label,
                            "thinking_reason": profile.reason,
                            "chat_to_user": assistant_text or f"Starte Python-Skill `{launched_skill_name}`.",
                            "immediate_actions": round_notes,
                            "mission_contract": upd_c,
                            "notes": self.vault.list_notes(),
                        }
                    )
                    break

                # Nach erfolgreicher Landung -> sauber abschließen (keine unnötige Folgerunde!)
                if did_land:
                    upd_c = self.state.set_mission_contract(
                        {
                            "status": "IDLE",
                            "current_step": "Gelandet – Standby",
                            "supervisor_hint": "",
                        },
                        decision="COMPLETE",
                    )
                    self.state.emit(
                        {
                            "type": "supervisor_result",
                            "decision": "COMPLETE",
                            "latency_ms": ms,
                            "thinking_tier": profile.tier,
                            "thinking_label": profile.label,
                            "thinking_reason": profile.reason,
                            "chat_to_user": assistant_text or "Sicher gelandet – Standby.",
                            "immediate_actions": round_notes,
                            "mission_contract": upd_c,
                            "notes": self.vault.list_notes(),
                        }
                    )
                    self._completed_user_turns += 1
                    self._prune_history_if_needed()
                    if is_jev_escalation and jev_decision_id and self.on_system2_result is not None:
                        try:
                            self.on_system2_result(
                                jev_decision_id,
                                assistant_text or "System-2-Lageprüfung abgeschlossen.",
                                True,
                                float(ms),
                            )
                        except Exception:
                            pass
                    break

                # Circuit-Breaker bei 3× SafetyGate-Blockade
                if gate_block_streak >= 3:
                    upd_c = self.state.set_mission_contract(
                        {
                            "status": "IDLE",
                            "current_step": "Pausiert (SafetyGate Circuit-Breaker)",
                            "supervisor_hint": "",
                        },
                        decision="COMPLETE",
                    )
                    self.state.emit(
                        {
                            "type": "supervisor_result",
                            "decision": "COMPLETE",
                            "latency_ms": ms,
                            "thinking_tier": profile.tier,
                            "thinking_label": profile.label,
                            "thinking_reason": profile.reason,
                            "chat_to_user": f"Mission nach 3× SafetyGate-Sperre sicher pausiert ({round_notes[-1] if round_notes else ''}).",
                            "immediate_actions": round_notes,
                            "mission_contract": upd_c,
                            "notes": self.vault.list_notes(),
                        }
                    )
                    break

                # Zwischenmeldung bei mehrstufigen Tool-Runden im Funk-Log sichtbar machen
                if round_notes:
                    upd_c = self.state.set_mission_contract(
                        {
                            "status": "ACTIVE",
                            "goal": user_msg[:80] if user_msg else self.state.mission_contract.get("goal", ""),
                            "current_step": round_notes[-1][:90],
                        },
                        decision="ADJUST_PLAN",
                    )
                    self.state.emit(
                        {
                            "type": "supervisor_result",
                            "decision": "ADJUST_PLAN",
                            "latency_ms": ms,
                            "thinking_tier": profile.tier,
                            "thinking_label": profile.label,
                            "thinking_reason": profile.reason,
                            "chat_to_user": assistant_text or None,
                            "immediate_actions": round_notes,
                            "mission_contract": upd_c,
                            "notes": self.vault.list_notes(),
                        }
                    )
        except Exception as exc:
            self.state.emit({"type": "supervisor_error", "error": str(exc)})
            print(f"[DroneHarness Fehler] {exc}", flush=True)
            if is_jev_escalation and jev_decision_id and self.on_system2_result is not None:
                try:
                    self.on_system2_result(
                        jev_decision_id,
                        f"DeepSeek System-2 nicht erreichbar ({str(exc)[:100]}) – Mensch entscheidet auf System-1-Basis.",
                        False,
                        0.0,
                    )
                except Exception:
                    pass
        finally:
            with self.state.lock:
                self.state.supervisor_busy = False
            if launched_skill_name is None:
                self._set_harness_state("IDLE")

    def _run(self) -> None:
        while self.state.running:
            try:
                self.state.user_event.wait(timeout=1.5)
                self.state.user_event.clear()

                if not self.state.running:
                    break

                with self.state.lock:
                    user_msg = self.state.pending_user_msg
                    user_img_b64 = self.state.pending_user_image_b64
                    skill_res = self.state.last_skill_result
                    scene_ev = self.state.pending_scene_event
                    self.state.pending_user_msg = None
                    self.state.pending_user_image_b64 = None
                    self.state.last_skill_result = None
                    self.state.pending_scene_event = None

                if not user_msg and skill_res is None and scene_ev is None:
                    continue

                self._run_mission_cycle(
                    user_msg=user_msg,
                    user_img_b64=user_img_b64,
                    skill_res=skill_res,
                    scene_event=scene_ev,
                )
            except Exception as exc:
                logger.warning("DroneHarness _run Loop-Fehler (abgefangen, A3-Fix): %s", exc)
                time.sleep(0.5)
