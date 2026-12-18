#!/usr/bin/env python3
"""
Typisierte Pydantic-Tool-Registry (`harness_tools.py`) für DeepSeek V4.1 Flash (`strict: True`).

Strikte Trennung in drei Klassen für physische Sicherheit:
- kind="read"   : Lese- & Gedächtnis-Tools -> dürfen innerhalb eines Turns parallel laufen.
- kind="action" : Physische Flug-/Kamera-Primitive -> strikte TURN-BARRIERE (max. 1 pro Turn!).
- kind="skill"  : Deterministische Behavior-Tree-Skills -> strikte TURN-BARRIERE + Async-Ausführung.
"""

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError


# ---------------------------------------------------------------------------
# Strict-JSON-Schema-Normalisierer für DeepSeek `/beta` (`strict: True`)
# ---------------------------------------------------------------------------
def _clean_strict_schema(node: Any) -> Any:
    if isinstance(node, dict):
        out: Dict[str, Any] = {}
        for k, v in node.items():
            # DeepSeek strict lehnt 'title' / 'default' teils ab oder ignoriert sie -> sauber schlank halten
            if k in ("title", "default"):
                continue
            out[k] = _clean_strict_schema(v)
        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"].keys())
        return out
    if isinstance(node, list):
        return [_clean_strict_schema(x) for x in node]
    return node


def pydantic_to_strict_tool(name: str, description: str, model_cls: Type[BaseModel]) -> Dict[str, Any]:
    raw = model_cls.model_json_schema()
    schema = _clean_strict_schema(raw)
    if "properties" not in schema:
        schema = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": schema,
        },
    }


# ---------------------------------------------------------------------------
# Pydantic-Schemas (alle Felder explizit + extra="forbid")
# ---------------------------------------------------------------------------
class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetFlightStateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_objects: bool = Field(description="Ob aktuelle YOLO11n-Objekte mitgeliefert werden.")


class GetSceneMemoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_vanished: bool = Field(
        description="True = auch Objekte der letzten 35s liefern, die kurz aus dem Bild verschwunden sind (inkl. Kompass-Drehhinweis)."
    )


class SahiInspectArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tile_size: int = Field(ge=320, le=960, description="Kachelgröße in Pixeln für SAHI-Detailscan (empfohlen 640).")
    overlap: float = Field(ge=0.1, le=0.4, description="Kachel-Überlappung (0.1 bis 0.4, empfohlen 0.2).")


class OsmContextArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    radius_m: float = Field(ge=20.0, le=300.0, description="Suchradius in Metern um die Drohne im OpenStreetMap Geo-Prior.")


class QueryWorldMapArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filter_label: str = Field(description="Optionaler Klassenfilter wie 'car', 'building_wall', 'tree_single' (leer = alle Objekte).")
    zone: Literal["ALL", "VOR_UNS", "HINTER_UNS", "LINKS", "RECHTS", "UNTER_UNS"] = Field(
        description="Ego-Zone relativ zur aktuellen Drohnennase ('ALL', 'VOR_UNS', 'HINTER_UNS', 'LINKS', 'RECHTS', 'UNTER_UNS')."
    )
    max_dist_m: float = Field(ge=5.0, le=150.0, description="Maximaler Suchradius in Metern in der gemerkten 3D-Karte.")


class PlanRouteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent_type: Literal["ugv", "uav_scout", "uav_overwatch"] = Field(
        description="Für welche Einheit die Route berechnet wird: 'ugv' (Boden-Rover auf 0.5m-Costmap), 'uav_scout' (Sub-Drohne 6-14m) oder 'uav_overwatch' (Koordinator 25-45m)."
    )
    preset: Literal["none", "best_landing_zone", "best_frontier"] = Field(
        description="Automatisches Ziel ('best_landing_zone' = sicherer UGV/Sub-Drohnen-Landeplatz, 'best_frontier' = größter blinder Fleck) oder 'none' für Koordinaten/Landmark-ID."
    )
    target_landmark_id: int = Field(description="Optionale Landmark-#ID als Ziel (-1 wenn nicht genutzt).")
    target_east_m: float = Field(description="Optionale ENU-Ost-Koordinate in Metern (0.0 wenn preset/ID genutzt).")
    target_north_m: float = Field(description="Optionale ENU-Nord-Koordinate in Metern (0.0 wenn preset/ID genutzt).")
    cruise_alt_m: float = Field(ge=0.0, le=50.0, description="Gewünschte Flughöhe für UAV-Korridor (0.0 für UGV, z.B. 10.0 für uav_scout, 28.0 für uav_overwatch).")


class SetLiveWatcherArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = Field(description="True = automatischer Live-Event-Watcher an, False = aus.")
    watch_labels: str = Field(
        description="Kommagetrennte Klassen zum Melden, z.B. 'car,person,truck' (leer = bisherige behalten)."
    )


class ReadNoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(description="Notizname im Obsidian-Vault, z.B. 'Regeln.md', 'Ziele.md', 'Tagebuch.md'.")


class LogTagebuchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entry: str = Field(description="Knapper 1-Satz-Fluglog für Obsidian Tagebuch.md.")


class TakeoffArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    altitude_m: float = Field(ge=1.5, le=12.0, description="Ziel-Starthöhe in Metern (1.5 bis 12.0).")


class SetAltitudeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    altitude_m: float = Field(ge=1.5, le=55.0, description="Neue Ziel-Flughöhe in Metern (z.B. 28.0–50.0 für Dach-/Hochhaus-Übersicht im Simulator; echte Drohne durch SafetyGate geklemmt).")


class TurnArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    direction: Literal["left", "right"] = Field(description="Drehrichtung: 'left' oder 'right'.")
    degrees: float = Field(ge=5.0, le=45.0, description="Drehwinkel in Grad (immer positiv, 5 bis 45).")


class MoveArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    direction: Literal["forward", "backward"] = Field(description="Flugrichtung: 'forward' oder 'backward'.")
    meters: float = Field(ge=0.2, le=20.0, description="Strecke in Metern (0.2 bis 20). Längere Strecken werden intern in sichere Einzelschritte zerlegt.")


class SetGimbalArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pitch_deg: float = Field(ge=-90.0, le=15.0, description="Gimbal-Neigung in Grad (-90 = senkrecht nach unten, 0 = geradeaus).")


class TrackTargetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_id: int = Field(description="Echte YOLO #ID zum Tracken, oder -1 zum Beenden des Trackings.")


class SkillApproachPhotoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_label: str = Field(description="Gesuchte Objektklasse, z.B. 'car', 'person', 'truck' oder 'any'.")
    cruise_alt_m: float = Field(ge=2.0, le=10.0, description="Flughöhe für die Annäherung (Standard 3.5–4.0).")
    target_box_h: float = Field(ge=0.15, le=0.60, description="Gewünschte relative Bildhöhe des Ziels vor Foto (z.B. 0.28).")
    min_front_dist_m: float = Field(ge=2.5, le=10.0, description="Mindestabstand nach vorn in Metern (z.B. 4.0).")
    max_steps: int = Field(ge=4, le=18, description="Maximale Annäherungsschritte (z.B. 12).")


class SkillPanoramaArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turns: int = Field(ge=2, le=12, description="Anzahl Drehschritte (z.B. 3 oder 6).")
    step_deg: float = Field(ge=15.0, le=45.0, description="Grad pro Drehung (z.B. 30).")
    gimbal_pitch: float = Field(ge=-60.0, le=0.0, description="Gimbal-Winkel während des Scans (z.B. -20).")
    cruise_alt_m: float = Field(ge=2.0, le=12.0, description="Flughöhe während des Rundumblicks (z.B. 4.5).")


class SkillSearchGridArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    legs: int = Field(ge=2, le=6, description="Anzahl paralleler Suchbahnen (Mäander).")
    leg_steps: int = Field(ge=2, le=8, description="Vorwärtsschritte pro Suchbahn.")
    alt_m: float = Field(ge=3.0, le=12.0, description="Suchhöhe in Metern (z.B. 6.0).")
    target_label: str = Field(description="Gesuchtes Zielobjekt ('car', 'person', 'truck' oder '' für reine Kartierung).")
    on_detect: Literal["hover_and_ask", "photo_and_continue", "mark_and_continue"] = Field(
        description="Deterministischer <50ms Layer-0-Reflex bei Zielerkennung."
    )


class SkillLandOnTargetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    track_id: Optional[int] = Field(
        default=None,
        description="Feste Objekt-Track-ID (z.B. 12 aus yolo_objects), oder null für nächstes Ziel der Klasse.",
    )
    target_label: str = Field(
        default="car",
        description="Zielklasse für Präzisionslandung (z.B. 'car', 'landing_pad', 'building_roof').",
    )
    approach_alt_m: float = Field(
        default=0.0,
        ge=0.0,
        le=25.0,
        description="Optionale Anflughöhe in Metern (0 = automatisch Zieloberkante + 5 m, mind. 6 m).",
    )


class SkillFlyOverLandArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    over_alt_m: float = Field(ge=6.0, le=52.0, description="Sichere Überflughöhe (für Dachlandung mind. 28.0–50.0 m in AirSimNH/CityEnviron, damit das Dach im -60°-Gimbal sichtbar bleibt!).")
    turn_deg: float = Field(ge=-180.0, le=180.0, description="Optionale vorherige Ausrichtung in Grad (0 = nutzt automatisch `best_roof_target` falls vorhanden).")
    forward_m: float = Field(ge=0.0, le=45.0, description="Überflugstrecke in Metern bis über den Dach-Landepunkt (0 = automatisch aus `roof_landing_enu`).")
    land: bool = Field(description="True = danach sanft senkrecht aufsetzen, False = oben schweben.")


class SkillPatrolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: int = Field(ge=3, le=14, description="Anzahl Patrouillen-Schritte entlang des freien Korridors.")
    alt_m: float = Field(ge=2.5, le=45.0, description="Patrouillenhöhe in Metern (echte Drohne wird durch SafetyGate begrenzt).")
    gimbal_pitch: float = Field(ge=-45.0, le=0.0, description="Gimbal-Winkel (z.B. -15).")
    target_label: str = Field(description="Optionales Zielobjekt ('car', 'person' oder '').")
    on_detect: Literal["hover_and_ask", "photo_and_continue", "mark_and_continue"] = Field(
        description="Deterministischer Reflex bei Treffer."
    )


class SkillExploreUnknownArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_area_m2: float = Field(ge=150.0, le=2500.0, description="Zusätzlich NEU zu kartierende Fläche in m² (Zuwachs gegenüber jetzt, z.B. 750.0).")
    alt_m: float = Field(ge=4.0, le=45.0, description="Kartierungshöhe in Metern (z.B. 18.0-25.0 im Simulator; echte Drohne über SafetyGate geklemmt).")
    max_waypoints: int = Field(ge=2, le=6, description="Maximale Anzahl anzusteuernder unkartierter Frontiers (z.B. 3 oder 4).")
    gimbal_pitch: float = Field(ge=-65.0, le=-15.0, description="Gimbal-Neigung für weite 2.5D-Kartierung (empfohlen -35.0).")


class CreateCustomSkillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Skill-Name in snake_case (3-32 Zeichen), z.B. 'orbit_object' oder 'square_flight'.")
    description: str = Field(description="Kurze Beschreibung, was der neue Skill tut.")
    code: str = Field(
        description=(
            "Vollständiger Python-Code mit `def run(ctx, params): -> dict` (mit 'ok' und 'summary'). "
            "Erlaubte Imports: nur math, time, typing. Verfügbare ctx-Methoden: "
            "ctx.ensure_airborne(alt_m), ctx.move_forward(m), ctx.move_backward(m), ctx.turn(deg), "
            "ctx.set_altitude(alt_m), ctx.set_gimbal(pitch), ctx.take_photo(), ctx.hover(), ctx.land(), "
            "ctx.get_telemetry(), ctx.get_objects(), ctx.sleep(s), ctx.is_stopped(), ctx.log(msg)."
        )
    )
    test_params_json: str = Field(description="JSON-String mit Testparametern für den MockDrone-Dry-Run, z.B. '{}'.")


class RunCustomSkillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Name eines geprüften Custom-Skills aus skills/custom/.")
    params_json: str = Field(description="JSON-String mit Parametern für den Skill, z.B. '{\"alt_m\": 4.0}'.")


class RollbackSkillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Name des zurückzurollenden Custom-Skills.")


class ProposeReflexArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Kurzer Reflex-Name in snake_case.")
    event_type: str = Field(description="Auslösendes Event (z.B. 'NEW_OBJECT', 'LOW_CONF_DETECTION' oder '').")
    label: str = Field(description="Optionale Objektklasse (z.B. 'person', 'car' oder '').")
    dist_m_lt: float = Field(ge=0.0, le=50.0, description="Distanzschwelle in Metern (0.0 = ungenutzt).")
    action: Literal["hover", "sahi_check", "stop_skill", "set_profile_garden_safe"] = Field(
        description="Sichere Reflex-Aktion aus der festen Whitelist."
    )
    cooldown_s: float = Field(ge=5.0, le=120.0, description="Cooldown zwischen Auslösungen in Sekunden.")


class SetTaskPrioritiesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    map_area: float = Field(ge=0.1, le=5.0, description="Priorität für Overwatch-Flächenkartierung (0.1..5.0).")
    inspect_low: float = Field(ge=0.1, le=5.0, description="Priorität für Scout-Tiefflug-Aufklärung unter Bäumen/in Gassen.")
    inspect_lz: float = Field(ge=0.1, le=5.0, description="Priorität für Landeplatz-Prüfung.")
    verify_traversal: float = Field(ge=0.1, le=5.0, description="Priorität für UGV-Befahrbarkeitsprüfung.")
    deliver: float = Field(ge=0.1, le=5.0, description="Priorität für UGV-Transport-/Zielaufgaben.")


@dataclass
class RegisteredTool:
    name: str
    kind: Literal["read", "action", "skill"]
    description: str
    schema_model: Type[BaseModel]
    handler: Callable[[BaseModel], Dict[str, Any]]
    desk_allowed: bool = True


class ToolRegistry:
    """Verwaltet alle typisierten Drohnen-Tools, Strict-Schemas und Sicherheits-Ausführung."""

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
    ) -> None:
        self.state = state
        self.drone = drone
        self.vault = vault
        self.skill_runner = skill_runner
        self.gatekeeper = gatekeeper
        self.vision_tracker = vision_tracker
        self.osm_prior = osm_prior
        self.reflex_engine = reflex_engine
        self.fleet_manager = fleet_manager
        self._tools: Dict[str, RegisteredTool] = {}
        self._schema_cache: Dict[bool, List[Dict[str, Any]]] = {}  # AN7: Tool-Schemas pro desk_mode cachen!
        self._register_all()

    def _reg(
        self,
        name: str,
        kind: Literal["read", "action", "skill"],
        description: str,
        model_cls: Type[BaseModel],
        handler: Callable[[Any], Dict[str, Any]],
        desk_allowed: bool = True,
    ) -> None:
        self._tools[name] = RegisteredTool(
            name=name,
            kind=kind,
            description=description,
            schema_model=model_cls,
            handler=handler,
            desk_allowed=desk_allowed,
        )

    # FIX-1: Diese Flug-Tools bleiben IMMER erlaubt, weil sie die Drohne nur sicherer machen.
    _ALWAYS_ALLOWED_FLIGHT = {"hover", "land", "stop_skill"}

    def _autonomy_block_reason(self, name: str, t: Any) -> Optional[str]:
        """FIX-1: Sperrt Flugaktionen nach Pilot-Landung/-Stopp und verbietet selbstständige Starts vom Boden."""
        if t.desk_allowed or name in self._ALWAYS_ALLOWED_FLIGHT:
            return None
        if t.kind not in ("action", "skill") and not name.startswith("run_"):
            return None
        with self.state.lock:
            hold = bool(getattr(self.state, "autonomy_hold", False))
            hold_reason = str(getattr(self.state, "autonomy_hold_reason", "") or "")
            user_cycle = bool(getattr(self.state, "cycle_user_initiated", False))
        if hold:
            return (
                f"AUTONOMIE-SPERRE ({hold_reason or 'Pilot'}): Flugaktion '{name}' gesperrt, bis der Pilot einen neuen Auftrag gibt. "
                "Nur hover/land sind erlaubt. Melde dem Piloten den Stand und warte."
            )
        if not user_cycle and not bool(self.drone.get_status().get("armed")):
            return (
                f"STARTSPERRE: Die Drohne steht am Boden. '{name}' würde selbstständig abheben – "
                "Starten nur auf ausdrücklichen Pilot-Auftrag."
            )
        return None

    def _desk_mode(self) -> bool:
        with self.state.lock:
            return bool(self.state.desk_mode)

    def _compact_telem(self) -> Dict[str, Any]:
        t = self.drone.get_status()
        return {
            "mode": t.get("flight_mode"),
            "armed": t.get("armed"),
            "alt_m": t.get("rel_alt_m"),
            "hdg_deg": t.get("heading_deg"),
            "gimbal_deg": t.get("gimbal_pitch_deg"),
            "front_dist_m": t.get("front_dist_m"),
            "battery_pct": t.get("battery_pct"),
        }

    def _register_all(self) -> None:
        # ---- A) LESE- & GEDÄCHTNIS-TOOLS (parallel-fähig, keine Turn-Barriere) ----
        def _h_state(a: GetFlightStateArgs) -> Dict[str, Any]:
            out: Dict[str, Any] = {"ok": True, "telemetry": self._compact_telem()}
            if a.include_objects:
                with self.state.lock:
                    out["yolo_objects"] = list(self.state.yolo_objects)[:10]
                    out["active_track_id"] = self.state.active_track_id
                    out["active_skill"] = self.state.active_skill
            return out

        def _h_objs(_: EmptyArgs) -> Dict[str, Any]:
            with self.state.lock:
                return {"ok": True, "yolo_objects": list(self.state.yolo_objects)[:12]}

        def _h_read_note(a: ReadNoteArgs) -> Dict[str, Any]:
            txt = self.vault.read_note(a.filename)
            ok = not txt.startswith("[FEHLER]")
            return {"ok": ok, "filename": a.filename, "content": txt[:1200]}

        def _h_log_tb(a: LogTagebuchArgs) -> Dict[str, Any]:
            self.vault.append_tagebuch(a.entry.strip())
            return {"ok": True, "message": "In Obsidian Tagebuch.md geloggt."}

        def _h_scene_mem(a: GetSceneMemoryArgs) -> Dict[str, Any]:
            sg = self.state.temporal.get_scene_graph(include_vanished=a.include_vanished, limit=12)
            return {"ok": True, "scene_graph": sg, "count": len(sg)}

        def _h_watcher(a: SetLiveWatcherArgs) -> Dict[str, Any]:
            cfg = self.state.temporal.configure_watcher(enabled=a.enabled, watch_labels=a.watch_labels)
            return {"ok": True, "message": f"Live-Watcher {'AN' if cfg['watch_enabled'] else 'AUS'} ({cfg['watch_labels']})", **cfg}

        self._reg("get_flight_state", "read", "Liest aktuelle Drohnen-Telemetrie (Höhe, Kurs, Front-Abstand, Akku) und optional YOLO-Objekte.", GetFlightStateArgs, _h_state)
        self._reg("get_detected_objects", "read", "Liefert die aktuell von YOLO11n + ByteTrack erkannten Objekte (#ID, Klasse, offset_x/y, box_h).", EmptyArgs, _h_objs)
        self._reg("get_scene_memory", "read", "Liest das 35s Rolling-3D-Raumgedächtnis (auch verschwundene Objekte inkl. Bewegung, world_hdg_deg & turn_hint_deg).", GetSceneMemoryArgs, _h_scene_mem)
        self._reg("set_live_watcher", "read", "Schaltet den ereignisgesteuerten Live-Szenen-Wächter ein/aus (meldet automatisch neue Objekte, Zielverlust oder Hindernisse).", SetLiveWatcherArgs, _h_watcher)
        self._reg("read_obsidian_note", "read", "Liest eine Notiz aus dem Obsidian-Gehirn (z.B. Regeln.md, Ziele.md, Tagebuch.md).", ReadNoteArgs, _h_read_note)
        self._reg("log_to_tagebuch", "read", "Schreibt einen knappen 1-Satz-Fluglog ins Obsidian Tagebuch.md.", LogTagebuchArgs, _h_log_tb)

        # ---- B) PHYSISCHE FLUG- & KAMERA-PRIMITIVE (strikte Turn-Barriere: max 1 pro Turn!) ----
        def _h_takeoff(a: TakeoffArgs) -> Dict[str, Any]:
            st = self.drone.get_status()
            cur_alt = float(st.get("rel_alt_m") or 0.0)
            if st.get("armed") and cur_alt >= 1.0:
                return {"ok": True, "message": f"Bereits in der Luft ({cur_alt:.1f}m) – nutze set_altitude zum Ändern.", "telemetry": self._compact_telem()}
            res = self.drone.takeoff(a.altitude_m, desk_mode=self._desk_mode())
            res["telemetry"] = self._compact_telem()
            return res

        def _h_set_alt(a: SetAltitudeArgs) -> Dict[str, Any]:
            res = self.drone.set_altitude(a.altitude_m, desk_mode=self._desk_mode())
            res["telemetry"] = self._compact_telem()
            return res

        def _h_land(_: EmptyArgs) -> Dict[str, Any]:
            self.skill_runner.stop()
            with self.state.lock:
                self.state.active_track_id = None
                self.state.active_skill = None
            res = self.drone.land(desk_mode=self._desk_mode())
            res["telemetry"] = self._compact_telem()
            return res

        def _h_hover(_: EmptyArgs) -> Dict[str, Any]:
            self.skill_runner.stop()
            with self.state.lock:
                self.state.active_skill = None
            res = self.drone.hover(from_watchdog=False)
            res["telemetry"] = self._compact_telem()
            return res

        def _h_turn(a: TurnArgs) -> Dict[str, Any]:
            signed = -abs(a.degrees) if a.direction == "left" else abs(a.degrees)
            res = self.drone.turn_by(signed, desk_mode=self._desk_mode())
            res["telemetry"] = self._compact_telem()
            return res

        def _h_move(a: MoveArgs) -> Dict[str, Any]:
            # FIX-4 + AP7: Strecken > Schrittweite als Schrittfolge mit ehrlicher Gesamtmeldung!
            total = abs(float(a.meters))
            step_max = max(0.2, float(getattr(self.drone.safety, "SOFT_MAX_STEP_M", 0.8)))
            flown = 0.0
            step_log: List[float] = []
            res: Dict[str, Any] = {"ok": True}
            while flown < total - 0.05:
                with self.state.lock:
                    if getattr(self.state, "autonomy_hold", False):
                        res = {"ok": False, "error": "Pilot hat gestoppt/gelandet – Bewegung abgebrochen."}
                        break
                step = min(step_max, total - flown)
                if a.direction == "backward":
                    res = self.drone.move_backward(step, desk_mode=self._desk_mode())
                else:
                    res = self.drone.move_forward(step, desk_mode=self._desk_mode())
                if not isinstance(res, dict) or not res.get("ok"):
                    break
                flown += step
                step_log.append(round(step, 2))
            res = dict(res or {})
            res["flown_m"] = round(flown, 2)
            res["requested_m"] = round(total, 2)
            if step_log:
                steps_str = " + ".join(f"{s:.1f} m" for s in step_log)
                res["message"] = f"{flown:.1f} m in {len(step_log)} Schritt(en) ({steps_str}) geflogen."
            if flown < total - 0.05:
                res["ok"] = False
                res.setdefault("error", "Bewegung vorzeitig beendet.")
            res["telemetry"] = self._compact_telem()
            return res

        def _h_gimbal(a: SetGimbalArgs) -> Dict[str, Any]:
            cur = float(self.drone.get_status().get("gimbal_pitch_deg") or 0.0)
            if abs(a.pitch_deg - cur) < 1.5:
                return {"ok": True, "message": f"Gimbal bereits auf {cur:.1f}°.", "telemetry": self._compact_telem()}
            res = self.drone.set_gimbal(a.pitch_deg)
            res["telemetry"] = self._compact_telem()
            return res

        def _h_track(a: TrackTargetArgs) -> Dict[str, Any]:
            if a.target_id < 0:
                return self.drone.track_target(self.state, None)
            with self.state.lock:
                valid_ids = {int(o["id"]) for o in self.state.yolo_objects if "id" in o}
            if valid_ids and a.target_id not in valid_ids:
                return {"ok": False, "error": f"Ghost-ID #{a.target_id} nicht sichtbar (aktuell: {sorted(valid_ids)})"}
            return self.drone.track_target(self.state, a.target_id)

        def _h_photo(_: EmptyArgs) -> Dict[str, Any]:
            with self.state.lock:
                frame = None if self.state.raw_frame is None else self.state.raw_frame.copy()
            return self.drone.take_photo(frame)

        def _h_sim_reset(_: EmptyArgs) -> Dict[str, Any]:
            self.skill_runner.stop()
            with self.state.lock:
                self.state.active_track_id = None
                self.state.active_skill = None
            res = self.drone.reset_sim()
            if res.get("ok") and hasattr(self.state, "world_model") and self.state.world_model is not None:
                self.state.world_model.clear_map()
                if getattr(self.state, "vo", None) is not None:
                    self.state.vo.reset()  # FIX-3: wie /api/sim/reset auch VO zurücksetzen
            res["telemetry"] = self._compact_telem()
            return res

        self._reg("takeoff", "action", "Startet die Drohne senkrecht auf altitude_m (nur wenn am Boden / nicht armed).", TakeoffArgs, _h_takeoff, desk_allowed=False)
        self._reg("set_altitude", "action", "Passt die Flughöhe sicher an (Steigen oder Sinken, bis 55 m im Simulator, echte Drohne via SafetyGate begrenzt).", SetAltitudeArgs, _h_set_alt, desk_allowed=False)
        self._reg("land", "action", "Landet die Drohne sanft senkrecht bis zum Boden- oder Dachkontakt.", EmptyArgs, _h_land, desk_allowed=False)
        self._reg("hover", "action", "Stoppt aktive Bewegungen/Skills sofort und hält die Position im Schwebeflug.", EmptyArgs, _h_hover, desk_allowed=False)
        self._reg("turn", "action", "Dreht die Drohne um exakt degrees Grad nach 'left' oder 'right'.", TurnArgs, _h_turn, desk_allowed=False)
        self._reg("move", "action", "Fliegt kontrolliert vorwärts ('forward') oder rückwärts ('backward').", MoveArgs, _h_move, desk_allowed=False)
        self._reg("set_gimbal", "action", "Neigt den Kamera-Gimbal (-90° = senkrecht runter, 0° = geradeaus).", SetGimbalArgs, _h_gimbal, desk_allowed=True)
        self._reg("track_target", "action", "Aktiviert das 10-Hz-Live-Tracking auf YOLO-Objekt #target_id (oder -1 für Aus).", TrackTargetArgs, _h_track, desk_allowed=True)
        self._reg("take_photo", "action", "Nimmt ein scharfes Foto vom aktuellen Kamerabild auf und speichert es.", EmptyArgs, _h_photo, desk_allowed=True)
        self._reg("sim_reset", "action", "NUR IM AIRSIM-SIMULATOR: Setzt eine in einem Baum/Gebäude festgefahrene Drohne sauber auf die freie Startposition zurück und leert alte Karten-Geister.", EmptyArgs, _h_sim_reset, desk_allowed=False)

        # ---- C) DETERMINISTISCHE PYTHON-SKILLS (Behavior Trees, strikte Turn-Barriere + Async!) ----
        def _start_sk(name: str, params: Dict[str, Any]) -> Dict[str, Any]:
            if self._desk_mode():
                return {"ok": False, "error": "DESK_MODE aktiv: Flug-Skills sind gesperrt."}
            res = self.skill_runner.start_skill(name, params)
            if res.get("ok"):
                with self.state.lock:
                    self.state.active_skill = name
                res["skill_started"] = name
            return res

        self._reg(
            "run_approach_and_photo",
            "skill",
            "Startet den deterministischen Python-Skill: findet Ziel (YOLO11n), zentriert es, fliegt kollisionsfrei (front_dist_m) heran und macht 1 scharfes Foto.",
            SkillApproachPhotoArgs,
            lambda a: _start_sk("approach_and_photo", a.model_dump()),
            desk_allowed=False,
        )
        self._reg(
            "run_panorama_scan",
            "skill",
            "Startet den deterministischen Python-Skill: sauberer Rundumblick in N Drehschritten mit Objektzählung und Fotos.",
            SkillPanoramaArgs,
            lambda a: _start_sk("panorama_scan", a.model_dump()),
            desk_allowed=False,
        )
        self._reg(
            "run_search_grid",
            "skill",
            "Startet ein mathematisches Mäander-Suchraster inkl. Akku-/Reichweiten-Check und deterministischem <50ms on_detect-Reflex.",
            SkillSearchGridArgs,
            lambda a: _start_sk("search_grid", a.model_dump()),
            desk_allowed=False,
        )
        self._reg(
            "run_land_on_target",
            "skill",
            "Präzisionslandung auf einem konkreten Objekt (Auto, Landepad, Dach) per geschlossenem 20-Hz Nadir-Visual-Servoing (Gimbal -90° + X/Y-Zentrierung beim Sinken).",
            SkillLandOnTargetArgs,
            lambda a: _start_sk("land_on_target", a.model_dump()),
            desk_allowed=False,
        )
        self._reg(
            "run_fly_over_and_land",
            "skill",
            "Steigt sicher über Hindernis-/Dachhöhe (z.B. 10m), überfliegt die Distanz und setzt sanft auf dem Dach/Ziel auf.",
            SkillFlyOverLandArgs,
            lambda a: _start_sk("fly_over_and_land", a.model_dump()),
            desk_allowed=False,
        )
        self._reg(
            "run_patrol_corridor",
            "skill",
            "Fliegt eine hindernisfreie Straßen-/Korridor-Patrouille mit Energie-Check, Fotos und on_detect-Reflex.",
            SkillPatrolArgs,
            lambda a: _start_sk("patrol_corridor", a.model_dump()),
            desk_allowed=False,
        )
        self._reg(
            "run_explore_unknown",
            "skill",
            "Aktive Frontier-Exploration: fliegt autonom die größten blinden Flecken (`frontiers`) per 2.5D-A* an, schwenkt für Multi-View-Raycasting und erstellt Landeplätze (LZ) & Orts-Graph für UGV/Sub-Drohnen.",
            SkillExploreUnknownArgs,
            lambda a: _start_sk("explore_unknown", a.model_dump()),
            desk_allowed=False,
        )

        def _h_stop_skill(_: EmptyArgs) -> Dict[str, Any]:
            self.skill_runner.stop()
            with self.state.lock:
                self.state.active_skill = None
            return {"ok": True, "message": "Aktiver Python-Skill gestoppt."}

        self._reg("stop_skill", "action", "Bricht einen laufenden Python-Skill sofort ab.", EmptyArgs, _h_stop_skill, desk_allowed=True)

        # ---- D) SELBST-ERWEITERBARER SKILL-GATEKEEPER (AST + MockDrone Dry-Run + Hot-Load + Rollback) ----
        if self.gatekeeper is not None:
            def _h_create_skill(a: CreateCustomSkillArgs) -> Dict[str, Any]:
                try:
                    tp = json.loads(a.test_params_json or "{}")
                    if not isinstance(tp, dict):
                        tp = {}
                except Exception:
                    tp = {}
                return self.gatekeeper.register_skill(
                    name=a.name,
                    description=a.description,
                    code=a.code,
                    test_params=tp,
                )

            def _h_list_skills(_: EmptyArgs) -> Dict[str, Any]:
                sk = self.gatekeeper.list_skills()
                return {"ok": True, "custom_skills": sk, "count": len(sk)}

            def _h_run_custom(a: RunCustomSkillArgs) -> Dict[str, Any]:
                # SN1: Stufenprüfung (draft=Sim / live=Echtflug) erfolgt zentral in SkillGatekeeper.execute_live()!
                try:
                    params = json.loads(a.params_json or "{}")
                    if not isinstance(params, dict):
                        params = {}
                except Exception:
                    params = {}
                return _start_sk(a.name, params)

            def _h_rollback(a: RollbackSkillArgs) -> Dict[str, Any]:
                return self.gatekeeper.rollback_skill(a.name)

            self._reg(
                "create_custom_skill",
                "read",
                "Schreibt, prüft (AST + Whitelist + MockDrone Dry-Run) und aktiviert einen neuen wiederverwendbaren Python-Flug-Skill in skills/custom/.",
                CreateCustomSkillArgs,
                _h_create_skill,
                desk_allowed=True,
            )
            self._reg(
                "list_custom_skills",
                "read",
                "Listet alle geprüften selbstgeschriebenen Custom-Skills in skills/custom/ auf.",
                EmptyArgs,
                _h_list_skills,
                desk_allowed=True,
            )
            self._reg(
                "run_custom_skill",
                "skill",
                "Startet einen zuvor über create_custom_skill geprüften Custom-Skill deterministisch im SkillRunner.",
                RunCustomSkillArgs,
                _h_run_custom,
                desk_allowed=False,
            )
            self._reg(
                "rollback_custom_skill",
                "read",
                "Rollt einen fehlerhaften Custom-Skill auf sein letztes Backup zurück oder entfernt ihn.",
                RollbackSkillArgs,
                _h_rollback,
                desk_allowed=True,
            )

        # ---- E) 3D-WELTMODELL, ON-DEMAND SAHI & OPENSTREETMAP GEO-PRIOR (parallel-fähig) ----
        def _h_world_radar(_a: EmptyArgs) -> Dict[str, Any]:
            if hasattr(self.state, "world_model") and self.state.world_model is not None:
                return {"ok": True, **self.state.world_model.get_snapshot(limit=10)}
            return {"ok": False, "error": "3D-Weltmodell nicht initialisiert."}

        def _h_sahi(a: SahiInspectArgs) -> Dict[str, Any]:
            if self.vision_tracker is None or not hasattr(self.vision_tracker, "sahi_inspect_frame"):
                return {"ok": False, "error": "VisionTracker/SAHI nicht verfügbar."}
            return self.vision_tracker.sahi_inspect_frame(tile_size=a.tile_size, overlap=a.overlap)

        def _h_osm(a: OsmContextArgs) -> Dict[str, Any]:
            if self.osm_prior is None:
                return {"ok": False, "error": "OSMPrior nicht initialisiert."}
            wm = getattr(self.state, "world_model", None)
            t = self.drone.get_status()
            de, dn = 0.0, 0.0
            h_lat, h_lon = t.get("lat"), t.get("lon")
            if wm is not None:
                snap = wm.get_snapshot(limit=1)
                enu = snap.get("relations", {}).get("drone_enu") or [0.0, 0.0, 0.0]
                de, dn = float(enu[0]), float(enu[1])
                h_lat = wm.home_lat or h_lat
                h_lon = wm.home_lon or h_lon
            return self.osm_prior.get_nearby_summary(de, dn, h_lat, h_lon, radius_m=a.radius_m)

        def _h_world_map(a: QueryWorldMapArgs) -> Dict[str, Any]:
            if hasattr(self.state, "world_model") and self.state.world_model is not None:
                return self.state.world_model.query_map(
                    filter_label=a.filter_label, zone=a.zone, max_dist_m=a.max_dist_m, limit=20
                )
            return {"ok": False, "error": "3D-Weltmodell nicht initialisiert."}

        def _h_world_intel(_a: EmptyArgs) -> Dict[str, Any]:
            if hasattr(self.state, "world_model") and self.state.world_model is not None:
                return self.state.world_model.get_world_intelligence()
            return {"ok": False, "error": "3D-Weltmodell nicht initialisiert."}

        def _h_plan_route(a: PlanRouteArgs) -> Dict[str, Any]:
            if hasattr(self.state, "world_model") and self.state.world_model is not None:
                t_enu = (
                    (a.target_east_m, a.target_north_m)
                    if (a.preset == "none" and a.target_landmark_id < 0)
                    else None
                )
                return self.state.world_model.plan_route(
                    agent_type=a.agent_type,
                    target_enu=t_enu,
                    target_landmark_id=(a.target_landmark_id if a.target_landmark_id >= 0 else None),
                    preset=a.preset,
                    cruise_alt_m=a.cruise_alt_m,
                )
            return {"ok": False, "error": "3D-Weltmodell nicht initialisiert."}

        self._reg(
            "get_3d_world_radar",
            "read",
            "Liefert die 8-Sektoren-360°-Radar-Matrix, Ego-Zonen (VOR_UNS/HINTER_UNS/LINKS/RECHTS/UNTER_UNS), Korridorbreite und 3D-ENU-Objekte.",
            EmptyArgs,
            _h_world_radar,
            desk_allowed=True,
        )
        self._reg(
            "query_3d_world_map",
            "read",
            "Durchsucht die dauerhafte 3D-JSON-Umgebungskarte (dataset/world_map_3d.json) nach allen gemerkten Objekten vor, hinter, neben oder unter der Drohne inkl. exaktem Drehwinkel.",
            QueryWorldMapArgs,
            _h_world_map,
            desk_allowed=True,
        )
        self._reg(
            "get_world_intelligence",
            "read",
            "Liefert die Overwatch-Lageanalyse für Multi-Agent-Planung: kartierte Fläche (m²), UGV-Befahrbarkeit, sichere Lande-/Rendezvous-Zonen (LZ) und unkartierte Frontiers/blinde Flecken für Sub-Drohnen.",
            EmptyArgs,
            _h_world_intel,
            desk_allowed=True,
        )
        self._reg(
            "plan_route_on_map",
            "read",
            "Berechnet lokal per 2D/2.5D-A* (0 € Kosten, <10 ms) eine kollisionsfreie Wegpunkt-Route auf der 0.5m-Costmap für ein Boden-UGV ('ugv'), eine Sub-Drohne ('uav_scout') oder den Koordinator ('uav_overwatch').",
            PlanRouteArgs,
            _h_plan_route,
            desk_allowed=True,
        )
        self._reg(
            "sahi_inspect_scene",
            "read",
            "Startet einen hochauflösenden SAHI-Kachelscan (1280×720, überlappende Ausschnitte auf GPU) für winzige/entfernte Objekte, ohne den Live-Flugloop zu blockieren.",
            SahiInspectArgs,
            _h_sahi,
            desk_allowed=True,
        )
        self._reg(
            "get_osm_map_context",
            "read",
            "Liest lokale OpenStreetMap-Umgebungsdaten (Straßen, Gebäude, Stromleitungen, Wasser) im ENU-Radius um die Drohne.",
            OsmContextArgs,
            _h_osm,
            desk_allowed=True,
        )

        # ---- F) OPTIONALE TOOLS HINTER FEATURE-FLAGS (AN7: spart Schema-Tokens pro LLM-Turn!) ----
        if self.reflex_engine is not None and os.getenv("REFLEX_PROPOSE", "0").strip().lower() in ("1", "true", "yes"):
            def _h_propose_reflex(a: ProposeReflexArgs) -> Dict[str, Any]:
                when: Dict[str, Any] = {}
                if a.event_type:
                    when["event"] = a.event_type
                if a.label:
                    when["label"] = a.label
                if a.dist_m_lt > 0.0:
                    when["dist_m_lt"] = a.dist_m_lt
                do_list = [{"set_profile": "garden_safe"}] if a.action == "set_profile_garden_safe" else [a.action]
                return self.reflex_engine.propose_reflex(a.name, when, do_list, cooldown_s=a.cooldown_s)

            self._reg(
                "propose_reflex",
                "read",
                "Schlägt eine neue deterministische 10-Hz-Reflex-Regel vor (landet als 'pending' in reflexes.yaml bis zur Suite-Prüfung).",
                ProposeReflexArgs,
                _h_propose_reflex,
                desk_allowed=True,
            )

        if self.fleet_manager is not None:
            def _h_set_prio(a: SetTaskPrioritiesArgs) -> Dict[str, Any]:
                return self.fleet_manager.set_task_priorities(a.model_dump())

            self._reg(
                "set_task_priorities",
                "read",
                "Setzt die Missions-Prioritäten für die lokale 1-Hz-Flotten-Auktion (Overwatch, Scout, UGV-Rover).",
                SetTaskPrioritiesArgs,
                _h_set_prio,
                desk_allowed=True,
            )

    def get_openai_tools(self, desk_mode: bool) -> List[Dict[str, Any]]:
        key = bool(desk_mode)
        cached = self._schema_cache.get(key)
        if cached is not None:
            return cached
        tools: List[Dict[str, Any]] = []
        for t in self._tools.values():
            if key and not t.desk_allowed:
                continue
            tools.append(pydantic_to_strict_tool(t.name, t.description, t.schema_model))
        self._schema_cache[key] = tools
        return tools

    def get_kind(self, name: str) -> str:
        t = self._tools.get(name)
        return t.kind if t else "unknown"

    def execute(self, name: str, raw_args: Dict[str, Any]) -> Dict[str, Any]:
        t = self._tools.get(name)
        if t is None:
            return {"ok": False, "error": f"Unbekanntes Tool: {name}"}
        if self._desk_mode() and not t.desk_allowed:
            return {"ok": False, "error": f"Tool '{name}' ist im DESK_MODE gesperrt."}
        blocked = self._autonomy_block_reason(name, t)
        if blocked:
            return {"ok": False, "error": blocked}
        try:
            validated = t.schema_model.model_validate(raw_args or {})
        except ValidationError as exc:
            return {"ok": False, "error": f"Schema-Validierungsfehler für {name}: {exc.errors()[:2]}"}
        try:
            return t.handler(validated)
        except Exception as exc:
            return {"ok": False, "error": f"Tool-Ausführungsfehler ({name}): {exc}"}
