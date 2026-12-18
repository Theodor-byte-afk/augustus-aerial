#!/usr/bin/env python3
"""
Adaptiver Thinking-Router (effort_router.py) für DeepSeek V4.1 Flash (`deepseek-flash`).

Mappt Aufgaben sauber auf die echten DeepSeek-API-Parameter:
- Tier 0 ("none"):  thinking={"type": "disabled"},               max_tokens=320   (~0,6-1,1s)
- Tier 1 ("low"):   thinking={"type": "enabled"}, effort="low",  max_tokens=1024  (~0,9-2,0s)
- Tier 2 ("high"):  thinking={"type": "enabled"}, effort="high", max_tokens=4096  (~3,0-6,0s)

Unterstützt automatische Eskalation bei Tool-Fehlern/Blockaden sowie manuellen Cockpit-Override.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class EffortProfile:
    tier: str  # "none" | "low" | "high"
    label: str
    max_tokens: int
    extra_body: Dict[str, Any]
    reasoning_effort: Optional[str]
    reason: str


PROFILES = {
    "none": lambda reason: EffortProfile(
        tier="none",
        label="⚡ Reflex (none)",
        max_tokens=320,
        extra_body={"thinking": {"type": "disabled"}},
        reasoning_effort=None,
        reason=reason,
    ),
    "low": lambda reason: EffortProfile(
        tier="low",
        label="🧭 Planung (low)",
        max_tokens=1024,
        extra_body={"thinking": {"type": "enabled"}},
        reasoning_effort="low",
        reason=reason,
    ),
    "high": lambda reason: EffortProfile(
        tier="high",
        label="🧠 Strategie (high)",
        max_tokens=4096,
        extra_body={"thinking": {"type": "enabled"}},
        reasoning_effort="high",
        reason=reason,
    ),
}

REFLEX_KEYWORDS = (
    "stopp",
    "stop",
    "halt",
    "hover",
    "schweb",
    "lande",
    "landen",
    "not-landung",
    "gimbal",
    "foto",
    "knips",
    "akku",
    "batterie",
    "wie hoch",
    "was siehst",
    "status",
    "dreh",
    "links",
    "rechts",
    "vorwärts",
    "rückwärts",
    "starte auf",
    "steig auf",
    "sink auf",
)

HIGH_KEYWORDS = (
    "strategie",
    "analysiere",
    "tagebuch",
    "obsidian",
    "mehrstufig",
    "komplex",
    "plane ausführlich",
    "vergleiche",
    "erstelle einen plan",
    "skill",
)

PLAN_KEYWORDS = (
    "such",
    "finde",
    "raster",
    "grid",
    "rundumblick",
    "360",
    "panorama",
    "patrouill",
    "hausdach",
    "dach",
    "danach",
    "und dann",
    "wenn ",
    "falls ",
    "sobald",
    "verfolge",
    "erkunde",
    "überflieg",
)


class EffortRouter:
    """Entscheidet dynamisch pro Turn über das DeepSeek-Thinking-Budget."""

    def __init__(self) -> None:
        self.override_mode: str = "auto"  # "auto" | "none" | "low" | "high"

    def set_override(self, mode: str) -> str:
        m = str(mode or "auto").strip().lower()
        if m not in ("auto", "none", "low", "high"):
            m = "auto"
        self.override_mode = m
        return self.override_mode

    def select(
        self,
        user_msg: Optional[str],
        is_skill_debrief: bool = False,
        error_streak: int = 0,
        is_airborne: bool = False,
        turn_idx: int = 0,
    ) -> EffortProfile:
        # 1) Manueller Pilot-Override hat immer Vorrang
        if self.override_mode in PROFILES:
            return PROFILES[self.override_mode](f"Manuell: {self.override_mode}")

        # 2) Auto-Eskalation bei Tool-Fehlern oder SafetyGate-Blockaden
        if error_streak >= 2:
            return PROFILES["high" if not is_airborne else "low"](
                f"Auto-Eskalation (error_streak={error_streak})"
            )
        if error_streak == 1:
            return PROFILES["low"]("Auto-Eskalation nach Tool-Fehler")

        # 3) Skill-Abschlussbericht -> blitzschnell (none), außer es folgt ein komplexer Folgeschritt
        if is_skill_debrief and not user_msg:
            return PROFILES["none"]("Skill-Abschlussbericht")

        text = (user_msg or "").strip().lower()
        if not text:
            # Folgeturn in einer laufenden Multi-Turn-Mission
            if turn_idx >= 2:
                return PROFILES["low"](f"Multi-Turn Folgeschritt #{turn_idx}")
            return PROFILES["none"]("Folgeschritt")

        # 4) Strategie / komplexe Analyse (High nur am Boden oder bei explizitem Wunsch)
        if any(k in text for k in HIGH_KEYWORDS) or len(text) > 220:
            if is_airborne and "strategie" not in text and "analysiere" not in text:
                return PROFILES["low"]("Komplexer Auftrag im Flug (Latenzschutz -> low)")
            return PROFILES["high"]("Strategie-/Analyse-Auftrag")

        # 5) Mehrstufige Mission / Such- / Dach- / Verfolgungsaufgabe -> low
        has_plan_kw = any(k in text for k in PLAN_KEYWORDS)
        has_multi_clause = (" und " in text and len(text) > 45) or text.count(",") >= 2
        if has_plan_kw or has_multi_clause:
            return PROFILES["low"]("Taktische Missions-/Skill-Planung")

        # 6) Direkte Einzelbefehle & Statusfragen -> none (schnellster Reflex)
        if any(k in text for k in REFLEX_KEYWORDS) or len(text) <= 45:
            return PROFILES["none"]("Direkter Einzelbefehl / Reflex")

        return PROFILES["low"]("Standard-Taktik")
