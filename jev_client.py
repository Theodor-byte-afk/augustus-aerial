"""
LJ5: TypeSafe AI Jev 1.14 System-One Anbindung (`jev_client.py`)
================================================================
Bindet das diskriminative System-1-Entscheidungsmodell Jev (TypeSafe AI, Standard: `jev-1.14.0`)
über `POST /v1/systemone` (SDK-first, REST-Fallback) an:
- Lädt `TYPESAFE_API_KEY` (oder optional `OPENROUTER_API_KEY`) aus der Umgebung (.env).
- Stellt ALLE typisierten Primitives in EINEM parallelen Request isoliert gegen denselben Zustand:
    * `noul`   (Ja/Nein-Wahrscheinlichkeit 0..1):
        - `is_bottleneck_critical`
        - `is_rescue_lane_blocked`
        - `is_vehicle_threat`
    * `score`  (Skala 1..5 mit Kriterien -> `risk_level` + normierte `dringlichkeit` 0..1):
        - `risk_level`
    * `choice` (feste Systemaktionen & Leitstellen-Triage):
        - `next_action` (`CONTINUE_PATROL` | `HOLD_POSITION` | `REPOSITION_OVERVIEW`
                         | `VERIFY_WITH_GIMBAL_LASER` | `WAKE_DEEPSEEK_PLANNER`)
        - `alarm`       (`nein` | `beobachten` | `Einsatzleitung informieren` | `sofort Kräfte entsenden`)
        - `lage`        (`normal` | `Gerangel` | `Pyrotechnik` | `Panik/Flucht` | `Durchbruch Absperrung`
                         | `Person am Boden` | `Fahrzeug in Sperrzone` | `Rettungsgasse blockiert`)
        - `einheit`     (die freien Einsatzkräfte aus dem Zustand)
    * `box`    (optional, NUR wenn `JEV_ALLOW_IMAGE_BOX=1` explizit aktiviert ist — Standard: aus
                wegen Datenschutz-Grundsatz „nur anonymer Text/JSON in die Cloud, keine Kamerabilder“).
- Striktes Timeout (`1.0 s`): Bei Timeout, Fehler oder fehlendem Key -> sauberer Fallback auf
  `offline=True` (LJ6 übernimmt deterministisch per lokalem System-1-Klassifikator + Hinweis „Jev offline“).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

QUESTIONS_VERSION = "jev114_systemone_v2.0"
DEFAULT_JEV_MODEL = os.getenv("JEV_MODEL", "jev-1.14.0")

ALARM_OPTIONS = [
    "nein",
    "beobachten",
    "Einsatzleitung informieren",
    "sofort Kräfte entsenden",
]

LAGE_OPTIONS = [
    "normal",
    "Gerangel",
    "Pyrotechnik",
    "Panik/Flucht",
    "Durchbruch Absperrung",
    "Person am Boden",
    "Fahrzeug in Sperrzone",
    "Rettungsgasse blockiert",
]

NEXT_ACTION_OPTIONS = [
    "CONTINUE_PATROL",
    "HOLD_POSITION",
    "REPOSITION_OVERVIEW",
    "VERIFY_WITH_GIMBAL_LASER",
    "WAKE_DEEPSEEK_PLANNER",
]

URGENCY_LEVELS = ["sehr_niedrig", "niedrig", "mittel", "hoch", "kritisch"]


def build_jev_questions(
    free_unit_ids: List[str],
    include_box: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Erzeugt die parallelen Jev-1.14-SystemOne-Fragen (`noul`, `score`, `choice`, optional `box`)
    mit explizit versionierten `instructions` und `criteria`.
    """
    unit_opts = list(free_unit_ids) if free_unit_ids else ["keine_freie_einheit"]
    unit_criteria = {
        uid: f"Einsatzkraft {uid} auswählen, falls sie die kürzeste walking_dist_m und passende Rolle hat."
        for uid in unit_opts
    }
    questions: Dict[str, Dict[str, Any]] = {
        "is_bottleneck_critical": {
            "type": "noul",
            "instructions": (
                "Tritt ein kritischer Staudruck auf (Personendichte > 3.5 Pers./m² mit steigendem Trend "
                "oder stockender Abfluss flow_mps < 0.35 m/s bei gleichzeitigem Zustrom inflow_speed_mps > 0.5 m/s)?"
            ),
        },
        "is_rescue_lane_blocked": {
            "type": "noul",
            "instructions": (
                "Unterschreitet die gemessene freie Korridorbreite free_corridor_width_m die geforderte "
                "OSM-Rettungsgassenbreite osm_required_rescue_width_m (oder corridor_blocked == true)?"
            ),
        },
        "is_vehicle_threat": {
            "type": "noul",
            "instructions": (
                "Befindet sich ein unautorisiertes oder schnelles Fahrzeug (vehicle_speed_kmh > 10 km/h) "
                "innerhalb einer Fußgänger-/Sperrzone?"
            ),
        },
        "risk_level": {
            "type": "score",
            "instructions": "Bewerte die unmittelbare Gefährdungslage der Menschenmenge auf einer Skala von 1 bis 5.",
            "criteria": {
                "1": "Normaler, ungehinderter Besucherfluss ohne Engpass",
                "2": "Leichte Verdichtung, noch unkritisch",
                "3": "Hohe Dichte, Gegenstrom oder verengte Rettungsgasse — Beobachtung & Entlastung vorbereiten",
                "4": "Deutliche Gefährdung (blockierte Rettungsgasse, Gruppe an Absperrung, starker Staudruck)",
                "5": "Akute Lebens-/Staudruckgefahr (Dichte > 5/m², Panik/Flucht oder Fahrzeug > 20 km/h in Sperrzone)",
            },
        },
        "next_action": {
            "type": "choice",
            "instructions": "Wähle den nächsten Systemschritt für Drohne und System-2-Planer (DeepSeek).",
            "criteria": {
                "CONTINUE_PATROL": "Lage unkritisch, reguläre Überwachung fortsetzen",
                "HOLD_POSITION": "Leichte Auffälligkeit, Position halten und weiter beobachten",
                "REPOSITION_OVERVIEW": "Engpass von der Seite besser überblicken, ohne über die Menge zu fliegen",
                "VERIFY_WITH_GIMBAL_LASER": "Messwerte mehrdeutig oder Verdeckung vermutet — per Gimbal/Snapshot verifizieren",
                "WAKE_DEEPSEEK_PLANNER": "Kritische Lage, blockierte Rettungsgasse oder Unsicherheit — DeepSeek für OSM-Ausweichrouten und Einsatzvorschlag wecken",
            },
        },
        "alarm": {
            "type": "choice",
            "instructions": "Welche Alarmstufe ist für die Einsatzleitung angemessen?",
            "criteria": {
                "nein": "Normallage ohne Handlungsbedarf",
                "beobachten": "Leichte Auffälligkeit, Lage weiter verfolgen",
                "Einsatzleitung informieren": "Deutlicher Stau, Gegenstrom, blockierte Rettungsgasse oder Gruppe außerhalb Geofence",
                "sofort Kräfte entsenden": "Dichte > 5/m² mit steigendem Trend, Panik/Flucht, Person am Boden in dichter Menge oder Fahrzeug in Sperrzone",
            },
        },
        "lage": {
            "type": "choice",
            "instructions": "Welche Lagebeschreibung passt am besten zu den numerischen Messwerten im Zustand?",
            "criteria": {opt: f"Lagebild entspricht '{opt}' gemäß den Messwerten." for opt in LAGE_OPTIONS},
        },
        "einheit": {
            "type": "choice",
            "instructions": (
                "Welche der verfügbaren freien Einsatzkräfte aus nearest_free_units sollte primär vorgeschlagen "
                "werden (police bei Fahrzeug/Absperrung, medical bei Panik/Person am Boden, security bei Stau/Rettungsgasse)?"
            ),
            "criteria": unit_criteria,
        },
    }
    if include_box:
        questions["hotspot_box"] = {
            "type": "box",
            "instructions": "Lokalisiere den dichtesten kritischen Engpass oder das auffällige Fahrzeug im Kamerabild.",
        }
    return questions


@dataclass
class JevResult:
    ok: bool
    offline: bool = False
    model: str = DEFAULT_JEV_MODEL
    questions_version: str = QUESTIONS_VERSION
    latency_ms: float = 0.0
    alarm: str = "nein"
    alarm_prob: float = 0.0
    alarm_probs: Dict[str, float] = field(default_factory=dict)
    lage: str = "normal"
    lage_prob: float = 0.0
    einheit: Optional[str] = None
    einheit_prob: float = 0.0
    dringlichkeit: float = 0.0
    risk_level: float = 1.0
    next_action: str = "CONTINUE_PATROL"
    next_action_prob: float = 0.0
    noul: Dict[str, float] = field(default_factory=dict)
    box: Optional[Dict[str, float]] = None
    confidence: float = 0.0
    error: Optional[str] = None
    raw_answers: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "offline": self.offline,
            "model": self.model,
            "questions_version": self.questions_version,
            "latency_ms": round(self.latency_ms, 1),
            "alarm": self.alarm,
            "alarm_prob": round(self.alarm_prob, 3),
            "alarm_probs": {k: round(float(v), 3) for k, v in self.alarm_probs.items()},
            "lage": self.lage,
            "lage_prob": round(self.lage_prob, 3),
            "einheit": self.einheit,
            "einheit_prob": round(self.einheit_prob, 3),
            "dringlichkeit": round(self.dringlichkeit, 3),
            "risk_level": round(self.risk_level, 2),
            "next_action": self.next_action,
            "next_action_prob": round(self.next_action_prob, 3),
            "noul": {k: round(float(v), 3) for k, v in self.noul.items()},
            "box": self.box,
            "confidence": round(self.confidence, 3),
            "error": self.error,
        }


def _extract_choice(ans: Dict[str, Any], default: str) -> tuple[str, float, Dict[str, float], Optional[float]]:
    probs = dict(ans.get("probabilities") or ans.get("distribution") or {})
    sel = ans.get("value") or ans.get("selected_option") or ans.get("choice")
    if not sel and probs:
        sel = max(probs.items(), key=lambda kv: float(kv[1]))[0]
    sel_s = str(sel or default)
    prob = ans.get("probability")
    if prob is None and sel_s in probs:
        prob = probs[sel_s]
    if prob is None:
        prob = ans.get("confidence", 0.0)
    conf = ans.get("confidence")
    return sel_s, float(prob or 0.0), probs, (float(conf) if conf is not None else None)


def _extract_noul(ans: Dict[str, Any]) -> tuple[float, Optional[float]]:
    if not isinstance(ans, dict):
        return (float(ans) if isinstance(ans, (int, float)) else 0.0), None
    for k in ("probability", "value", "score", "p_true"):
        v = ans.get(k)
        if isinstance(v, bool):
            return (1.0 if v else 0.0), (float(ans["confidence"]) if ans.get("confidence") is not None else None)
        if v is not None:
            p = max(0.0, min(1.0, float(v)))
            conf = float(ans["confidence"]) if ans.get("confidence") is not None else None
            return p, conf
    return 0.0, None


class JevClient:
    """
    Client für TypeSafe AI Jev 1.14 (`POST /v1/systemone`, SDK-first, REST-Fallback, 1.0 s Timeout).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 1.0,
        base_url: Optional[str] = None,
        allow_image_box: Optional[bool] = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else (os.getenv("TYPESAFE_API_KEY") or "")).strip()
        self.openrouter_key = ("" if api_key == "" else (os.getenv("OPENROUTER_API_KEY") or "")).strip()
        self.model = (model or os.getenv("JEV_MODEL") or DEFAULT_JEV_MODEL).strip()
        self.timeout_s = max(0.2, min(5.0, float(timeout_s)))
        self.base_url = (base_url or os.getenv("TYPESAFE_BASE_URL") or "https://api.typesafe.ai/v1").rstrip("/")
        self.allow_image_box = (
            bool(allow_image_box)
            if allow_image_box is not None
            else (os.getenv("JEV_ALLOW_IMAGE_BOX", "0").strip() == "1")
        )
        self._sdk_client = None
        if self.api_key:
            try:
                from typesafe import TypeSafeClient  # type: ignore

                self._sdk_client = TypeSafeClient(api_key=self.api_key, timeout=self.timeout_s)
            except Exception:
                self._sdk_client = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key or self.openrouter_key)

    def build_systemone_payload(
        self,
        event_state: Dict[str, Any],
        image_b64: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Erzeugt den strikt typisierten Jev-1.14-Request-Body für `POST /v1/systemone`."""
        free_ids = [u["id"] for u in event_state.get("nearest_free_units", [])]
        use_box = bool(self.allow_image_box and image_b64)
        questions = build_jev_questions(free_ids, include_box=use_box)

        # Kompakter, strukturierter State (ohne redundantes state_text-Duplikat)
        state_obj = {k: v for k, v in event_state.items() if k != "state_text"}
        if use_box and image_b64:
            state_obj["image_b64"] = image_b64

        return {
            "model": self.model,
            "state": state_obj,
            "questions": questions,
        }

    def evaluate_event_state(
        self,
        event_state: Dict[str, Any],
        image_b64: Optional[str] = None,
    ) -> JevResult:
        """
        Wertet einen fertigen LJ4-Ereigniszustand in EINEM parallelen `/v1/systemone`-Aufruf aus.
        Bei fehlendem Key, Netzwerkfehler oder Timeout (> 1.0 s) -> JevResult(ok=False, offline=True).
        """
        t0 = time.monotonic()
        if event_state.get("is_stale"):
            return JevResult(
                ok=False,
                offline=False,
                model=self.model,
                error="stale_state_blocked",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )

        if not self.is_configured:
            return JevResult(
                ok=False,
                offline=True,
                model=self.model,
                error="TYPESAFE_API_KEY nicht gesetzt (Jev offline)",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )

        payload = self.build_systemone_payload(event_state, image_b64=image_b64)

        try:
            if self._sdk_client is not None:
                if hasattr(self._sdk_client, "systemone"):
                    resp = self._sdk_client.systemone(
                        model=payload["model"],
                        state=payload["state"],
                        questions=payload["questions"],
                    )
                else:
                    resp = self._sdk_client.evaluate(
                        model=payload["model"],
                        state=payload["state"],
                        questions=payload["questions"],
                    )
                return self._parse_sdk_response(resp, (time.monotonic() - t0) * 1000.0)
            return self._call_rest(payload, t0)
        except Exception as e:
            return JevResult(
                ok=False,
                offline=True,
                model=self.model,
                error=f"Jev-Fehler/Timeout: {e}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )

    def _call_rest(self, payload: Dict[str, Any], t0: float) -> JevResult:
        url = f"{self.base_url}/systemone"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key or self.openrouter_key}",
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return self._parse_json_response(data, (time.monotonic() - t0) * 1000.0)

    def _parse_sdk_response(self, resp: Any, latency_ms: float) -> JevResult:
        ans = getattr(resp, "results", None) or getattr(resp, "answers", None)
        if isinstance(ans, dict):
            converted = {}
            for k, v in ans.items():
                if isinstance(v, dict):
                    converted[k] = v
                else:
                    converted[k] = {
                        "value": getattr(v, "value", None),
                        "selected_option": getattr(v, "selected_option", None),
                        "probability": getattr(v, "probability", None),
                        "probabilities": getattr(v, "probabilities", {}) or {},
                        "confidence": getattr(v, "confidence", None),
                        "score": getattr(v, "score", None),
                        "box": getattr(v, "box", None),
                    }
            return self._parse_json_response({"results": converted}, latency_ms)
        return self._parse_json_response(resp if isinstance(resp, dict) else {}, latency_ms)

    def _parse_json_response(self, data: Dict[str, Any], latency_ms: float) -> JevResult:
        answers = data.get("results") or data.get("answers") or data

        # 1) Noul-Screening-Wahrscheinlichkeiten (0..1)
        noul_keys = ("is_bottleneck_critical", "is_rescue_lane_blocked", "is_vehicle_threat")
        noul_out: Dict[str, float] = {}
        noul_confs: List[float] = []
        for nk in noul_keys:
            if nk in answers:
                p_n, c_n = _extract_noul(answers[nk])
                noul_out[nk] = round(p_n, 3)
                if c_n is not None:
                    noul_confs.append(c_n)

        # 2) Choice-Ausgaben (`alarm`, `lage`, `einheit`, `next_action`)
        alarm_sel, alarm_prob, alarm_probs, alarm_conf = _extract_choice(answers.get("alarm") or {}, "nein")
        lage_sel, lage_prob, _, lage_conf = _extract_choice(answers.get("lage") or {}, "normal")
        unit_sel, unit_prob, _, _ = _extract_choice(answers.get("einheit") or {}, "keine_freie_einheit")
        act_sel, act_prob, _, act_conf = _extract_choice(answers.get("next_action") or {}, "CONTINUE_PATROL")

        # 3) Score (`risk_level` 1..5 oder Legacy `dringlichkeit` 0..1)
        a_risk = answers.get("risk_level") or {}
        a_urg = answers.get("dringlichkeit") or {}
        risk_level = 1.0
        risk_conf: Optional[float] = None
        if isinstance(a_risk, dict) and any(a_risk.get(k) is not None for k in ("score", "value", "expected_value")):
            raw_r = float(
                a_risk.get("score")
                if a_risk.get("score") is not None
                else (a_risk.get("value") if a_risk.get("value") is not None else a_risk.get("expected_value", 1.0))
            )
            risk_level = max(1.0, min(5.0, raw_r))
            urg_score = max(0.0, min(1.0, (risk_level - 1.0) / 4.0))
            if a_risk.get("confidence") is not None:
                risk_conf = float(a_risk["confidence"])
        else:
            urg_score = float(a_urg.get("score") if a_urg.get("score") is not None else a_urg.get("probability", 0.0))
            urg_score = max(0.0, min(1.0, urg_score))
            risk_level = round(1.0 + 4.0 * urg_score, 2)

        # 4) Optionales Box-Primitive (nur wenn angefordert)
        a_box = answers.get("hotspot_box")
        box_out = None
        if isinstance(a_box, dict):
            b = a_box.get("box") if isinstance(a_box.get("box"), dict) else a_box
            if all(k in b for k in ("top", "bottom", "left", "right")):
                box_out = {
                    "top": float(b["top"]),
                    "bottom": float(b["bottom"]),
                    "left": float(b["left"]),
                    "right": float(b["right"]),
                    "confidence": float(a_box.get("confidence", b.get("confidence", 0.0))),
                }

        # 5) Gesamtkonfidenz für Routing by Confidence (Minimum der kritischen Teilkonfidenzen)
        confs = [c for c in (alarm_conf, lage_conf, act_conf, risk_conf, alarm_prob if alarm_prob > 0 else None) if c is not None]
        confs.extend(noul_confs)
        conf = float(min(confs)) if confs else alarm_prob

        return JevResult(
            ok=True,
            offline=False,
            model=self.model,
            questions_version=QUESTIONS_VERSION,
            latency_ms=latency_ms,
            alarm=alarm_sel,
            alarm_prob=alarm_prob,
            alarm_probs=alarm_probs,
            lage=lage_sel,
            lage_prob=lage_prob,
            einheit=str(unit_sel) if unit_sel and unit_sel != "keine_freie_einheit" else None,
            einheit_prob=unit_prob,
            dringlichkeit=urg_score,
            risk_level=risk_level,
            next_action=act_sel,
            next_action_prob=act_prob,
            noul=noul_out,
            box=box_out,
            confidence=conf,
            raw_answers=answers,
        )
