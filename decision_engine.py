"""
LJ6 & LJ7: Entscheidungs-, Schwellen- & Human-in-the-Loop-Engine (`decision_engine.py`)
=======================================================================================
- Unterstützt zwei Modi für den wissenschaftlichen Vergleich:
    * `rules_only`: Rein deterministische Regel-Baseline (offline, reproduzierbar)
    * `jev_hybrid`: TypeSafe AI Jev + harte Sicherheitsregeln + automatischer Fallback bei Timeout/Offline
- Schwellen (LJ6):
    * `score = alarm_prob * dringlichkeit`
    * `< 0.30` -> NONE (keine Meldung)
    * `0.30..0.60` -> MAP_MARKER (Markierung auf der Lagekarte)
    * `> 0.60` -> DISPATCH_PROPOSAL (Vorschlag an Leitstelle mit Bestätigen/Verwerfen)
- Harte Regeln unabhängig von Jev:
    * `data_age_s > 3.0 s` -> LAGE_UNKLAR (kein Jev-Call, kein blinder Alarm)
    * Fahrzeug > 20 km/h in Sperrzone -> IMMER DISPATCH_PROPOSAL ("sofort Kräfte entsenden")
- EU-AI-Act-Audit-Protokoll (LJ7):
    * Jede Bewertung & jede menschliche Entscheidung wird vollständig in `logs/decisions.jsonl` geloggt.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from jev_client import QUESTIONS_VERSION, JevClient, JevResult
from jev_state import build_event_state


def _utc_iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _select_best_unit_by_rules(
    free_units: List[Dict[str, Any]],
    preferred_roles: Tuple[str, ...],
) -> Optional[Dict[str, Any]]:
    if not free_units:
        return None
    # Bevorzuge passende Rolle, solange sie nicht mehr als +25 m weiter weg ist als die absolut nächste Einheit
    nearest = free_units[0]
    for role in preferred_roles:
        cands = [u for u in free_units if u.get("role") == role]
        if cands and (float(cands[0]["walking_dist_m"]) <= float(nearest["walking_dist_m"]) + 25.0):
            return cands[0]
    return nearest


def evaluate_rules_only(event_state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministische LJ6-Regel-Baseline (dient sowohl als Offline-Fallback als auch als
    wissenschaftliche Vergleichsbasis „Regeln allein“ vs. „Regeln + Jev“).
    """
    t0 = time.monotonic()
    ev_type = str(event_state.get("event_type") or "")
    m = event_state.get("metrics") or {}
    dens = float(m.get("density_pm2", 0.0))
    trend = float(m.get("density_trend_pm2_per_min", 0.0))
    pressure = float(m.get("crowd_pressure", 0.0))
    cf = float(m.get("counter_flow_ratio", 0.0))
    scatter = float(m.get("scattering_index", 0.0))
    veh_kmh = float(m.get("vehicle_speed_kmh", 0.0))
    grp_n = int(m.get("group_size", 0))
    flow_mps = float(m.get("flow_mps", 0.0))
    inflow_mps = float(m.get("inflow_speed_mps", 0.0))
    free_corr_m = float(m.get("free_corridor_width_m", 6.0))
    req_corr_m = float(m.get("osm_required_rescue_width_m", 3.5))
    corr_blocked = bool(m.get("corridor_blocked", free_corr_m < req_corr_m))
    zdist = event_state.get("zone_distances_m") or {}
    free_units = event_state.get("nearest_free_units") or []

    # Lokale System-1-Noul-Wahrscheinlichkeiten (Offline-Äquivalent zu Jev 1.14 `noul`)
    p_bottleneck = 0.05
    if dens >= 4.0 or (dens >= 2.5 and trend > 0.3) or (dens >= 1.5 and flow_mps < 0.35 and inflow_mps > 0.5):
        p_bottleneck = min(0.98, round(0.55 + 0.1 * dens + 0.15 * max(0.0, trend), 3))
    elif dens >= 1.0 or pressure >= 1.0:
        p_bottleneck = min(0.85, round(0.35 + 0.25 * dens + 0.15 * pressure, 3))

    p_rescue_blocked = 0.05
    if corr_blocked or free_corr_m < req_corr_m:
        deficit = max(0.0, req_corr_m - free_corr_m)
        p_rescue_blocked = min(0.98, round(0.65 + 0.12 * deficit, 3))
    elif free_corr_m < req_corr_m + 0.8:
        p_rescue_blocked = 0.42

    p_vehicle_threat = 0.02
    if ev_type == "vehicle_in_restricted_zone" or (veh_kmh > 5.0 and zdist.get("restricted", 99.0) <= 0.2):
        p_vehicle_threat = 0.98 if veh_kmh > 20.0 else 0.85

    noul_local = {
        "is_bottleneck_critical": p_bottleneck,
        "is_rescue_lane_blocked": p_rescue_blocked,
        "is_vehicle_threat": p_vehicle_threat,
    }

    alarm = "nein"
    alarm_prob = 0.15
    lage = "normal"
    dringlichkeit = 0.10
    risk_level = 1.0
    next_action = "CONTINUE_PATROL"
    pref_roles = ("security", "police", "medical")
    reasons: List[str] = []

    if ev_type == "vehicle_in_restricted_zone" or (veh_kmh > 5.0 and zdist.get("restricted", 99.0) <= 0.2):
        lage = "Fahrzeug in Sperrzone"
        pref_roles = ("police", "security", "medical")
        if veh_kmh > 20.0:
            alarm = "sofort Kräfte entsenden"
            alarm_prob = 0.98
            dringlichkeit = 0.98
            risk_level = 5.0
            next_action = "WAKE_DEEPSEEK_PLANNER"
            reasons.append(f"Fahrzeug mit {veh_kmh:.1f} km/h (>20 km/h) in Sperrzone")
        else:
            alarm = "Einsatzleitung informieren"
            alarm_prob = 0.85
            dringlichkeit = 0.78
            risk_level = 4.1
            next_action = "WAKE_DEEPSEEK_PLANNER"
            reasons.append(f"Fahrzeug ({veh_kmh:.1f} km/h) in Sperrzone erkannt")
    elif ev_type == "scatter_panic" or scatter >= 1.2:
        lage = "Panik/Flucht"
        alarm = "sofort Kräfte entsenden"
        alarm_prob = 0.90
        dringlichkeit = 0.90
        risk_level = 4.8
        next_action = "WAKE_DEEPSEEK_PLANNER"
        pref_roles = ("medical", "police", "security")
        reasons.append(f"Plötzliche Flucht/Scattering ({scatter:.2f} m/s)")
    elif ev_type == "rescue_lane_blocked" or (corr_blocked and free_corr_m < req_corr_m and ev_type not in ("normal",)):
        lage = "Rettungsgasse blockiert"
        pref_roles = ("security", "police", "medical")
        if free_corr_m <= 1.8:
            alarm = "sofort Kräfte entsenden"
            alarm_prob = 0.88
            dringlichkeit = 0.88
            risk_level = 4.5
            next_action = "WAKE_DEEPSEEK_PLANNER"
        else:
            alarm = "Einsatzleitung informieren"
            alarm_prob = 0.82
            dringlichkeit = 0.78
            risk_level = 3.8
            next_action = "WAKE_DEEPSEEK_PLANNER"
        reasons.append(f"Rettungsgasse {free_corr_m:.1f} m < {req_corr_m:.1f} m OSM-Mindestbreite")
    elif ev_type in ("crowd_surge", "crowd_pressure") or dens >= 0.75:
        lage = "Gerangel" if pressure >= 1.2 else "normal"
        pref_roles = ("security", "medical", "police")
        near_exit = zdist.get("exit", 99.0) <= 10.0 or zdist.get("barrier", 99.0) <= 5.0
        if (dens >= 4.0 and trend > 0.2) or dens >= 5.0 or pressure >= 1.8:
            alarm = "sofort Kräfte entsenden"
            alarm_prob = 0.92
            dringlichkeit = 0.92
            risk_level = 4.7
            next_action = "WAKE_DEEPSEEK_PLANNER"
            reasons.append(f"Kritische Dichte {dens:.2f} P/m² (Trend {trend:+.1f}/min, Pressure {pressure:.2f})")
        elif dens >= 1.25 or (dens >= 0.75 and (trend > 0.5 or near_exit)):
            alarm = "Einsatzleitung informieren"
            alarm_prob = 0.82
            dringlichkeit = 0.78
            risk_level = 3.7
            next_action = "WAKE_DEEPSEEK_PLANNER" if corr_blocked else "REPOSITION_OVERVIEW"
            reasons.append(f"Stau/Verdichtung {dens:.2f} P/m² nahe Engstelle/Ausgang")
        else:
            alarm = "beobachten"
            alarm_prob = 0.65
            dringlichkeit = 0.55
            risk_level = 2.6
            next_action = "HOLD_POSITION"
            reasons.append(f"Leichte Verdichtung {dens:.2f} P/m²")
    elif ev_type == "counter_flow" or cf >= 0.25:
        lage = "Gerangel"
        alarm = "Einsatzleitung informieren" if cf >= 0.35 else "beobachten"
        alarm_prob = 0.82 if cf >= 0.35 else 0.68
        dringlichkeit = 0.76 if cf >= 0.35 else 0.55
        risk_level = 3.7 if cf >= 0.35 else 2.8
        next_action = "WAKE_DEEPSEEK_PLANNER" if cf >= 0.35 else "HOLD_POSITION"
        pref_roles = ("security", "police", "medical")
        reasons.append(f"Gegenstrom {int(cf * 100)} % an Engstelle")
    elif ev_type == "outside_geofence_group":
        lage = "Durchbruch Absperrung" if zdist.get("barrier", 99.0) <= 8.0 else "normal"
        alarm = "Einsatzleitung informieren" if grp_n >= 3 else "beobachten"
        alarm_prob = 0.80 if grp_n >= 3 else 0.60
        dringlichkeit = 0.76 if grp_n >= 3 else 0.50
        risk_level = 3.8 if grp_n >= 3 else 2.5
        next_action = "WAKE_DEEPSEEK_PLANNER" if grp_n >= 3 else "VERIFY_WITH_GIMBAL_LASER"
        pref_roles = ("police", "security", "medical")
        reasons.append(f"Gruppe ({grp_n} P.) außerhalb Event-Geofence (Abstand Absperrung {zdist.get('barrier', '?')} m)")

    chosen_u = _select_best_unit_by_rules(free_units, pref_roles)
    return {
        "engine": "rules_only",
        "alarm": alarm,
        "alarm_prob": round(alarm_prob, 3),
        "lage": lage,
        "einheit": chosen_u["id"] if chosen_u else None,
        "einheit_dist_m": chosen_u["walking_dist_m"] if chosen_u else None,
        "einheit_role": chosen_u["role"] if chosen_u else None,
        "dringlichkeit": round(dringlichkeit, 3),
        "risk_level": round(risk_level, 2),
        "next_action": next_action,
        "noul": noul_local,
        "confidence": round(alarm_prob, 3),
        "reasons": reasons,
        "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


class DecisionEngine:
    """
    LJ6 & LJ7: Verbindet Zustandsbauer (LJ4), TypeSafe Jev (LJ5), harte Regeln (LJ6),
    Human-in-the-Loop-Bestätigung und EU-AI-Act-Audit-Logging (`logs/decisions.jsonl`).
    """

    COOLDOWN_PER_EVENT_S = 10.0
    SYSTEM2_WAKE_COOLDOWN_S = 20.0

    def __init__(
        self,
        jev_client: Optional[JevClient] = None,
        mode: str = "jev_hybrid",  # "rules_only" | "jev_hybrid"
        log_path: str = "logs/decisions.jsonl",
        on_proposal: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_wake_system2: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.lock = threading.RLock()
        self.jev = jev_client or JevClient()
        self.mode = mode if mode in ("rules_only", "jev_hybrid") else "jev_hybrid"
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.on_proposal = on_proposal
        self.on_wake_system2 = on_wake_system2

        self.jev_offline: bool = not self.jev.is_configured
        self.last_jev_error: Optional[str] = None
        self.situation_unclear: bool = False

        self._event_cooldowns: Dict[str, float] = {}
        self._system2_cooldowns: Dict[str, float] = {}
        self._system2_wake_count: int = 0
        self._proposals: Dict[str, Dict[str, Any]] = {}
        self._recent_decisions: Deque[Dict[str, Any]] = deque(maxlen=60)

    @staticmethod
    def _validate_dispatch_guardrails(rec: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Strikte Schema- & Vollständigkeitsprüfung vor Leitstellen-Freigabe (Jev-Guardrail)."""
        missing: List[str] = []
        for req_k in ("decision_id", "t", "lage", "alarm", "score", "confidence", "gps"):
            if rec.get(req_k) is None:
                missing.append(req_k)
        gps = rec.get("gps") or {}
        if not isinstance(gps, dict) or gps.get("lat") is None or gps.get("lon") is None:
            missing.append("gps.lat/lon")
        return len(missing) == 0, missing

    def set_mode(self, mode: str) -> Dict[str, Any]:
        if mode not in ("rules_only", "jev_hybrid"):
            return {"ok": False, "error": "Modus muss 'rules_only' oder 'jev_hybrid' sein."}
        with self.lock:
            self.mode = mode
        return {"ok": True, "mode": self.mode, "jev_configured": self.jev.is_configured}

    def evaluate_single_event(
        self,
        event: Dict[str, Any],
        situation: Dict[str, Any],
        zones_enu: Optional[List[Dict[str, Any]]] = None,
        record_audit: bool = True,
    ) -> Dict[str, Any]:
        """Bewertet ein einzelnes Ereignis end-to-end (LJ4 -> LJ5 -> LJ6 -> LJ7)."""
        t_start = time.monotonic()
        ev_state = build_event_state(event, situation, zones_enu=zones_enu)
        now_t = _utc_iso()
        dec_id = f"dec_{uuid.uuid4().hex[:8]}"

        # 1) Strikte Freshness-Regel (LJ4): Daten > 3 s alt -> KEIN Jev-Call, Status "Lage unklar"!
        if ev_state["is_stale"]:
            with self.lock:
                self.situation_unclear = True
            rec = {
                "decision_id": dec_id,
                "t": now_t,
                "event_id": ev_state["event_id"],
                "event_type": ev_state["event_type"],
                "mode": self.mode,
                "action_level": "LAGE_UNKLAR",
                "alarm": "nein",
                "lage": "Lage unklar (Daten veraltet)",
                "einheit": None,
                "einheit_dist_m": None,
                "score": 0.0,
                "confidence": 0.0,
                "hard_rule": "STALE_DATA_BLOCK",
                "requires_human_confirm": False,
                "needs_second_opinion": False,
                "jev_offline": self.jev_offline,
                "questions_version": QUESTIONS_VERSION,
                "latency_ms": round((time.monotonic() - t_start) * 1000.0, 2),
                "reasons": [f"Sensordaten zu alt ({ev_state['data_age_s']}s > 3.0s) — kein Jev-Aufruf."],
                "human_decision": None,
                "state": {k: v for k, v in ev_state.items() if k != "state_text"},
                "jev_raw": None,
            }
            if record_audit:
                self._append_audit(rec)
            return rec

        with self.lock:
            self.situation_unclear = False
            active_mode = self.mode

        # 2) Regel-Baseline immer berechnen (Fallback + Vergleichsreferenz)
        rule_res = evaluate_rules_only(ev_state)

        # 3) Optional: TypeSafe AI Jev aufrufen (LJ5)
        jev_res: Optional[JevResult] = None
        used_engine = "rules_only"
        if active_mode == "jev_hybrid":
            jev_res = self.jev.evaluate_event_state(ev_state)
            with self.lock:
                self.jev_offline = bool(jev_res.offline)
                self.last_jev_error = jev_res.error
            if jev_res.ok:
                used_engine = f"jev:{jev_res.model}"

        # 4) Basiswerte aus Jev (falls online) oder Regel-Baseline
        if jev_res is not None and jev_res.ok:
            alarm = jev_res.alarm
            alarm_prob = jev_res.alarm_prob
            lage = jev_res.lage
            unit_id = jev_res.einheit or rule_res["einheit"]
            dringlichkeit = jev_res.dringlichkeit
            risk_level = float(jev_res.risk_level)
            next_action = str(jev_res.next_action or rule_res["next_action"])
            noul_map = dict(jev_res.noul or rule_res["noul"])
            confidence = jev_res.confidence
            reasons = [f"Jev ({jev_res.model}, {jev_res.latency_ms:.0f}ms): {lage} -> {alarm} ({next_action})"] + rule_res["reasons"]
        else:
            alarm = rule_res["alarm"]
            alarm_prob = rule_res["alarm_prob"]
            lage = rule_res["lage"]
            unit_id = rule_res["einheit"]
            dringlichkeit = rule_res["dringlichkeit"]
            risk_level = float(rule_res["risk_level"])
            next_action = str(rule_res["next_action"])
            noul_map = dict(rule_res["noul"])
            confidence = rule_res["confidence"]
            reasons = list(rule_res["reasons"])
            if active_mode == "jev_hybrid":
                reasons.append("Jev offline -> lokaler System-1-Fallback aktiv")

        # Gehweg-Distanz der gewählten Einheit nachschlagen
        u_obj = next((u for u in ev_state.get("nearest_free_units", []) if u["id"] == unit_id), None)
        if u_obj is None and ev_state.get("nearest_free_units"):
            u_obj = ev_state["nearest_free_units"][0]
            unit_id = u_obj["id"]
        unit_dist_m = u_obj["walking_dist_m"] if u_obj else None
        unit_role = u_obj["role"] if u_obj else None

        # 5) Schwellenwert (LJ6): alarm_prob * dringlichkeit (bei "nein" effektiv 0)
        eff_alarm_p = 0.0 if alarm == "nein" else alarm_prob
        score = round(eff_alarm_p * dringlichkeit, 3)

        if score < 0.30:
            action_level = "NONE"
        elif score <= 0.60:
            action_level = "MAP_MARKER"
        else:
            action_level = "DISPATCH_PROPOSAL"

        # 6) HARTE REGEL unabhängig von Jev (LJ6): Fahrzeug > 20 km/h in Sperrzone -> IMMER höchste Stufe!
        hard_rule: Optional[str] = None
        m = ev_state.get("metrics") or {}
        if (
            ev_state["event_type"] == "vehicle_in_restricted_zone"
            or ev_state.get("zone_distances_m", {}).get("restricted", 99.0) <= 0.1
        ) and float(m.get("vehicle_speed_kmh", 0.0)) > 20.0:
            hard_rule = "VEHICLE_FAST_IN_RESTRICTED_ZONE"
            alarm = "sofort Kräfte entsenden"
            lage = "Fahrzeug in Sperrzone"
            action_level = "DISPATCH_PROPOSAL"
            risk_level = 5.0
            next_action = "WAKE_DEEPSEEK_PLANNER"
            noul_map["is_vehicle_threat"] = 0.99
            score = max(score, 0.99)
            reasons.insert(0, f"HARTE REGEL: Fahrzeug {m.get('vehicle_speed_kmh')} km/h (>20 km/h) in Sperrzone!")

        # 7) Routing by Confidence & Menschliche Bestätigung (LJ6 + System-2-Weckruf an DeepSeek)
        requires_confirm = action_level == "DISPATCH_PROPOSAL" or alarm == "sofort Kräfte entsenden"
        needs_second_opinion = (alarm == "sofort Kräfte entsenden" and confidence < 0.70 and hard_rule is None)
        wake_reasons: List[str] = []
        if next_action == "WAKE_DEEPSEEK_PLANNER":
            wake_reasons.append("next_action=WAKE_DEEPSEEK_PLANNER")
        if needs_second_opinion or (confidence < 0.70 and action_level != "NONE"):
            wake_reasons.append(f"low_confidence({confidence:.2f}<0.70)")
        if action_level == "DISPATCH_PROPOSAL" and (
            float(noul_map.get("is_rescue_lane_blocked", 0.0)) >= 0.70
            or float(noul_map.get("is_bottleneck_critical", 0.0)) >= 0.75
        ):
            wake_reasons.append("critical_noul_trigger")
        wake_system2 = bool(wake_reasons) and action_level != "NONE"

        rec = {
            "decision_id": dec_id,
            "t": now_t,
            "event_id": ev_state["event_id"],
            "event_type": ev_state["event_type"],
            "cell_id": ev_state["cell_id"],
            "gps": ev_state["gps"],
            "mode": active_mode,
            "engine_used": used_engine,
            "action_level": action_level,
            "alarm": alarm,
            "lage": lage,
            "einheit": unit_id,
            "einheit_role": unit_role,
            "einheit_dist_m": unit_dist_m,
            "dringlichkeit": round(dringlichkeit, 3),
            "risk_level": round(risk_level, 2),
            "next_action": next_action,
            "noul": {k: round(float(v), 3) for k, v in noul_map.items()},
            "free_corridor_width_m": m.get("free_corridor_width_m"),
            "osm_required_rescue_width_m": m.get("osm_required_rescue_width_m"),
            "corridor_blocked": bool(m.get("corridor_blocked", False)),
            "osm_alternatives": ev_state.get("osm_alternatives", []),
            "score": score,
            "confidence": round(confidence, 3),
            "hard_rule": hard_rule,
            "requires_human_confirm": requires_confirm,
            "needs_second_opinion": needs_second_opinion,
            "wake_system2": wake_system2,
            "wake_system2_reasons": wake_reasons,
            "system2_status": "queued" if (wake_system2 and self.on_wake_system2 is not None) else ("pending" if wake_system2 else "not_needed"),
            "system2_assessment": None,
            "jev_offline": bool(self.jev_offline and active_mode == "jev_hybrid"),
            "questions_version": QUESTIONS_VERSION,
            "latency_ms": round((time.monotonic() - t_start) * 1000.0, 2),
            "reasons": reasons,
            "human_decision": "pending" if requires_confirm else "auto_logged",
            "human_decided_at": None,
            "state": {k: v for k, v in ev_state.items() if k != "state_text"},
            "jev_raw": jev_res.to_dict() if jev_res is not None else None,
            "rules_baseline": rule_res,
        }
        guard_ok, guard_missing = self._validate_dispatch_guardrails(rec)
        rec["guardrails_ok"] = guard_ok
        rec["guardrails_missing"] = guard_missing

        if record_audit:
            with self.lock:
                self._recent_decisions.append(rec)
                if requires_confirm:
                    # Deduplizierung: Offene Vorschlaege derselben Lage in-place aktualisieren statt UI-Spam
                    existing_id = None
                    for pid, p_rec in self._proposals.items():
                        if p_rec.get("human_decision") == "pending" and p_rec.get("lage") == rec.get("lage"):
                            existing_id = pid
                            break
                    if existing_id is not None:
                        prev = self._proposals[existing_id]
                        rec["decision_id"] = existing_id
                        rec["seen_count"] = int(prev.get("seen_count", 1)) + 1
                        if not rec.get("system2_assessment") and prev.get("system2_assessment"):
                            rec["system2_assessment"] = prev["system2_assessment"]
                            rec["system2_status"] = prev.get("system2_status", "done")
                        self._proposals[existing_id] = rec
                        dec_id = existing_id
                    else:
                        rec["seen_count"] = 1
                        self._proposals[dec_id] = rec
            self._append_audit(rec)

        if wake_system2 and self.on_wake_system2 is not None:
            now_m = time.monotonic()
            ev_key = str(ev_state["event_id"])
            should_wake = False
            with self.lock:
                if (now_m - self._system2_cooldowns.get(ev_key, 0.0)) >= self.SYSTEM2_WAKE_COOLDOWN_S:
                    self._system2_cooldowns[ev_key] = now_m
                    self._system2_wake_count += 1
                    should_wake = True
                else:
                    rec["system2_status"] = "cooldown"
            if should_wake:
                try:
                    self.on_wake_system2(rec)
                except Exception as exc:
                    rec["system2_status"] = "wake_error"
                    rec["system2_assessment"] = f"System-2-Weckruf fehlgeschlagen: {exc}"
        return rec

    def attach_system2_assessment(
        self,
        decision_id: str,
        assessment_text: str,
        ok: bool = True,
        latency_ms: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Hängt die System-2-Lagebewertung (DeepSeek) an einen Vorschlag an,
        prüft erneut alle Pflicht-Guardrails und protokolliert sie im Audit-Log.
        """
        with self.lock:
            rec = self._proposals.get(decision_id)
            if rec is None:
                rec = next((r for r in reversed(self._recent_decisions) if r.get("decision_id") == decision_id), None)
            if rec is None:
                return {"ok": False, "error": f"Entscheidung '{decision_id}' nicht gefunden."}
            rec["system2_status"] = "completed" if ok else "offline_fallback"
            rec["system2_assessment"] = str(assessment_text or "").strip()[:400]
            rec["system2_latency_ms"] = round(float(latency_ms), 1)
            rec["system2_at"] = _utc_iso()
            guard_ok, guard_missing = self._validate_dispatch_guardrails(rec)
            rec["guardrails_ok"] = guard_ok
            rec["guardrails_missing"] = guard_missing

        self._append_audit(
            {
                "record_type": "system2_assessment",
                "t": _utc_iso(),
                "decision_id": decision_id,
                "ok": bool(ok),
                "latency_ms": round(float(latency_ms), 1),
                "guardrails_ok": guard_ok,
                "assessment": str(assessment_text or "").strip()[:400],
            }
        )
        return {"ok": True, "decision": rec}

    def process_situation(
        self,
        situation: Dict[str, Any],
        zones_enu: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Wertet alle aktuellen auffälligen Ereignisse aus der Lagekarte mit Cooldown aus."""
        now_m = time.monotonic()
        if float(situation.get("data_age_s", 999.0)) > 3.0:
            with self.lock:
                self.situation_unclear = True
            return []

        with self.lock:
            self.situation_unclear = False

        emitted: List[Dict[str, Any]] = []
        for ev in situation.get("events", []):
            ev_key = str(ev.get("id") or ev.get("type"))
            with self.lock:
                last_t = self._event_cooldowns.get(ev_key, 0.0)
                if (now_m - last_t) < self.COOLDOWN_PER_EVENT_S:
                    continue
                self._event_cooldowns[ev_key] = now_m
            rec = self.evaluate_single_event(ev, situation, zones_enu=zones_enu, record_audit=True)
            emitted.append(rec)
            if rec["action_level"] == "DISPATCH_PROPOSAL" and self.on_proposal is not None:
                try:
                    self.on_proposal(rec)
                except Exception:
                    pass
        return emitted

    def resolve_proposal(
        self,
        decision_id: str,
        human_action: str,  # "confirmed" | "rejected"
        operator_note: str = "",
        situation_map: Any = None,
    ) -> Dict[str, Any]:
        """LJ6/LJ7: Leitstellen-Mensch bestätigt oder verwirft einen Vorschlag -> Audit-Log + Unit-Status."""
        if human_action not in ("confirmed", "rejected"):
            return {"ok": False, "error": "human_action muss 'confirmed' oder 'rejected' sein."}
        with self.lock:
            rec = self._proposals.get(decision_id)
            if rec is None:
                return {"ok": False, "error": f"Vorschlag '{decision_id}' nicht gefunden."}
            rec["human_decision"] = human_action
            rec["human_decided_at"] = _utc_iso()
            rec["operator_note"] = operator_note
            unit_id = rec.get("einheit")

        if human_action == "confirmed" and unit_id and situation_map is not None:
            try:
                situation_map.update_unit(unit_id, status="dispatched")
            except Exception:
                pass

        self._append_audit(
            {
                "record_type": "human_resolution",
                "t": _utc_iso(),
                "decision_id": decision_id,
                "human_decision": human_action,
                "einheit": unit_id,
                "operator_note": operator_note,
            }
        )
        return {"ok": True, "decision": rec}

    def _append_audit(self, record: Dict[str, Any]) -> None:
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def get_dashboard_state(self) -> Dict[str, Any]:
        with self.lock:
            pending = [p for p in self._proposals.values() if p.get("human_decision") == "pending"]
            pending.sort(key=lambda x: -float(x.get("score", 0.0)))
            recent = list(self._recent_decisions)[-15:]
            return {
                "mode": self.mode,
                "jev_configured": self.jev.is_configured,
                "jev_model": self.jev.model,
                "jev_offline": bool(self.jev_offline and self.mode == "jev_hybrid"),
                "last_jev_error": self.last_jev_error,
                "situation_unclear": self.situation_unclear,
                "system2_wakes": self._system2_wake_count,
                "pending_count": len(pending),
                "pending_proposals": pending[:6],
                "recent_decisions": recent,
                "audit_log_file": str(self.log_path),
            }

    def compute_audit_metrics(self) -> Dict[str, Any]:
        """LJ7: Berechnet Forschungskennzahlen aus logs/decisions.jsonl."""
        if not self.log_path.exists():
            return {
                "total_evaluations": 0,
                "proposals": 0,
                "confirmed": 0,
                "rejected": 0,
                "pending": 0,
                "false_alarms_per_hour": 0.0,
                "avg_latency_ms": 0.0,
            }
        evals: Dict[str, Dict[str, Any]] = {}
        resolutions: Dict[str, str] = {}
        timestamps: List[float] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("record_type") == "human_resolution":
                resolutions[str(rec.get("decision_id"))] = str(rec.get("human_decision"))
            elif rec.get("record_type") == "system2_assessment":
                continue
            elif rec.get("decision_id"):
                evals[str(rec["decision_id"])] = rec
                try:
                    dt = datetime.strptime(rec["t"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                    timestamps.append(dt.timestamp())
                except Exception:
                    pass

        proposals = [r for r in evals.values() if r.get("action_level") == "DISPATCH_PROPOSAL"]
        confirmed = sum(1 for r in proposals if resolutions.get(r["decision_id"], r.get("human_decision")) == "confirmed")
        rejected = sum(1 for r in proposals if resolutions.get(r["decision_id"], r.get("human_decision")) == "rejected")
        pending = max(0, len(proposals) - confirmed - rejected)
        latencies = [float(r.get("latency_ms", 0.0)) for r in evals.values() if r.get("latency_ms") is not None]
        span_h = max(1.0 / 60.0, (max(timestamps) - min(timestamps)) / 3600.0) if len(timestamps) >= 2 else 1.0

        return {
            "total_evaluations": len(evals),
            "proposals": len(proposals),
            "confirmed": confirmed,
            "rejected": rejected,
            "pending": pending,
            "precision_human_pct": round(100.0 * confirmed / max(1, confirmed + rejected), 1) if (confirmed + rejected) else None,
            "false_alarms_per_hour": round(rejected / span_h, 2),
            "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
            "audit_log_file": str(self.log_path),
        }
