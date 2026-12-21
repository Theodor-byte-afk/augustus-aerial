"""
Schicht 5 — Lage-Assistenz (`augustus/assistant/advisor.py`)
============================================================
Fasst den strukturierten `SituationSnapshot` zusammen, priorisiert Kamerablickwinkel
und formuliert Meldungsentwürfe für Einsatzkräfte.
HARTE REGELN:
  - Erhält NIEMALS Rohbilder (nur anonyme Zahlen & Positionen).
  - Löst NIEMALS selbst Alarme aus (`advisory_only=True`).
  - Funktioniert offline deterministisch; nutzt optional `deepseek-chat` bei gesetztem `DEEPSEEK_API_KEY`.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

from augustus.contracts import AssistantBriefing, SituationSnapshot


class SituationAdvisor:
    """Rein beratender KI-Assistent für den Sicherheits-Leitstand (Schicht 5)."""

    def __init__(self, use_llm: bool = True, model: Optional[str] = None) -> None:
        self.use_llm = bool(use_llm)
        self.model = model or os.getenv("DEEPSEEK_ADVISOR_MODEL", "deepseek-chat")
        self._api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()

    def _offline_briefing(self, snap: SituationSnapshot) -> AssistantBriefing:
        if snap.risk_level == "KRITISCH":
            summary = (
                f"Kritische Lage bei {snap.cam_id}: {snap.person_count} Personen "
                f"({snap.moving_count} in Bewegung), Maximaldichte {snap.max_density_pm2:.1f} Pers./m², "
                f"Helbing-Druck {snap.helbing_pressure:.2f}. {len(snap.proposals)} Regel-Vorschlag/Vorschläge offen."
            )
            prio = [f"{snap.cam_id}: PTZ-Detailprüfung auf dichteste Zelle", "Notausgänge & Zuläufe im Blick halten"]
            draft = (
                f"Lagehinweis ({snap.cam_id}): Dichte {snap.max_density_pm2:.1f} Pers./m² "
                f"bei {snap.person_count} Personen. Bitte Zulauf prüfen und Lage vor Ort verifizieren."
            )
        elif snap.risk_level == "ERHOEHT":
            summary = (
                f"Erhöhte Auslastung bei {snap.cam_id}: {snap.person_count} Personen, "
                f"Maximaldichte {snap.max_density_pm2:.1f} Pers./m² (Tiefeneichung: {snap.depth_calib_source})."
            )
            prio = [f"{snap.cam_id}: Engstellen weiter beobachten"]
            draft = f"Info ({snap.cam_id}): Steigende Dichte ({snap.max_density_pm2:.1f} Pers./m²), aktuell stabil."
        else:
            summary = (
                f"Normallage bei {snap.cam_id}: {snap.person_count} Personen, "
                f"Maximaldichte {snap.max_density_pm2:.1f} Pers./m², keine aktiven Regel-Alarme."
            )
            prio = [f"{snap.cam_id}: Regelbetrieb / Übersicht halten"]
            draft = ""

        return AssistantBriefing(
            summary_de=summary,
            camera_priorities=prio,
            draft_message=draft,
            model="rules_offline",
            advisory_only=True,
        )

    def brief(self, snap: SituationSnapshot, allow_cloud: bool = False) -> AssistantBriefing:
        """Erstellt ein kompaktes Lage-Briefing (Standard: lokal/offline; optional DeepSeek bei `allow_cloud=True`)."""
        if not (allow_cloud and self.use_llm and self._api_key):
            return self._offline_briefing(snap)

        try:
            from openai import OpenAI

            client = OpenAI(api_key=self._api_key, base_url="https://api.deepseek.com", timeout=15.0)
            payload = snap.to_dict()
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Du bist der rein beratende Lage-Assistent eines Sicherheits-Leitstands. "
                            "Fasse das anonyme JSON-Lagebild in 2 sachlichen deutschen Sätzen zusammen, "
                            "nenne 1–2 Kamera-Prioritäten und optional einen kurzen Meldungsentwurf. "
                            "Löse NIEMALS eigenständig Alarme aus. Antworte als JSON: "
                            '{"summary_de": "...", "camera_priorities": ["..."], "draft_message": "..."}'
                        ),
                    },
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
                ],
                temperature=0.2,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content or "{}"
            obj = json.loads(raw)
            prios: List[str] = [str(x) for x in (obj.get("camera_priorities") or [])][:3]
            return AssistantBriefing(
                summary_de=str(obj.get("summary_de") or self._offline_briefing(snap).summary_de),
                camera_priorities=prios,
                draft_message=str(obj.get("draft_message") or ""),
                model=self.model,
                advisory_only=True,
            )
        except Exception:
            return self._offline_briefing(snap)
