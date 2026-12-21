"""
Schicht 5 — Jev System-1-Triage + DeepSeek System-2-Zweitmeinung (`augustus/assistant/jev_triage.py`)
=====================================================================================================
Bewertet gemessene Engpass-Zustände aus Schicht 4 (`BottleneckMonitor`):
  1. Freshness-Gate: `is_stale=True` (`data_age_s > 3.0 s`) -> KEIN Jev-Aufruf, Status `LAGE UNKLAR`.
  2. System 1 (Jev 1.14 via `jev_client.JevClient`, Timeout 1.0 s):
     - Wenn `TYPESAFE_API_KEY` (oder `OPENROUTER_API_KEY`) gesetzt -> echte Jev-Wahrscheinlichkeiten.
     - Sonst -> deterministischer, transparenter Regel-Fallback (`jev_mode="offline_rules"`).
  3. Harte Sicherheitsregeln unabhängig von Jev (Fahrzeug im Korridor, akute Engpass-Blockade).
  4. Optional DeepSeek System-2-Zweitmeinung (gedrosselt, rein beratend `advisory_only=True`).
  5. Erzeugt einen Leitstand-`AlertProposal` (Mensch entscheidet: Freigeben / Verwerfen).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional, Tuple

from augustus.command.audit import AnonymousAuditLogger
from augustus.contracts import AlertProposal
from jev_client import JevClient


class JevBottleneckDecisionLayer:
    """Verbindet Schicht-4-Engpassmessung mit TypeSafe Jev (System 1) & DeepSeek (System 2)."""

    def __init__(
        self,
        audit_logger: Optional[AnonymousAuditLogger] = None,
        enable_deepseek_second_opinion: bool = True,
    ) -> None:
        self.jev = JevClient()
        self.audit = audit_logger
        self.enable_deepseek = bool(enable_deepseek_second_opinion)
        self._deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        self._last_ds_ts = 0.0
        self._last_ds_text = ""
        self._prop_seq = 0
        self._last_decision: Dict[str, Any] = {
            "status": "INIT",
            "jev_mode": "live" if self.jev.is_configured else "offline_rules",
            "alarm": "nein",
            "risk_score": 0.0,
            "recommended_unit": None,
        }

    @property
    def last_decision(self) -> Dict[str, Any]:
        return dict(self._last_decision)

    def _rule_fallback_scores(self, bn: Dict[str, Any]) -> Dict[str, Any]:
        """Transparenter lokaler System-1-Fallback (identisches Format wie Jev-Antwort)."""
        dens = float(bn.get("density_pm2", 0.0))
        free_w = float(bn.get("free_corridor_width_m", 4.4))
        req_w = float(bn.get("required_rescue_width_m", 3.5))
        blocked = bool(bn.get("corridor_blocked", False))
        veh = bool(bn.get("vehicle_in_corridor", False))
        dur = float(bn.get("blocked_duration_s", 0.0))
        outflow = float(bn.get("outflow_mps", 0.0))
        inflow = float(bn.get("inflow_mps", 0.0))

        p_bn_crit = min(0.99, max(0.05, (dens / 4.2) * 0.7 + (0.25 if (outflow < 0.45 and inflow > 0.4) else 0.0)))
        p_lane_blk = min(0.99, max(0.05, (req_w - free_w) / max(0.5, req_w) + (0.35 if blocked else 0.0)))
        if veh:
            p_bn_crit = max(p_bn_crit, 0.95)
            p_lane_blk = 0.99

        score = round(max(p_bn_crit, p_lane_blk), 3)
        if veh or (blocked and (dur >= 3.0 or free_w < 2.2 or dens >= 3.5)):
            alarm = "sofort Kräfte entsenden"
            risk_level = 5 if veh else 4
            lage = "Fahrzeug in Sperrzone" if veh else "Rettungsgasse blockiert"
        elif blocked or score >= 0.55:
            alarm = "Einsatzleitung informieren"
            risk_level = 3
            lage = "Rettungsgasse blockiert"
        elif dens >= 1.8:
            alarm = "beobachten"
            risk_level = 2
            lage = "normal"
        else:
            alarm = "nein"
            risk_level = 1
            lage = "normal"

        units = bn.get("nearest_free_units") or []
        best_unit = units[0]["id"] if units else "keine_freie_einheit"
        return {
            "jev_mode": "offline_rules",
            "is_bottleneck_critical": round(p_bn_crit, 3),
            "is_rescue_lane_blocked": round(p_lane_blk, 3),
            "is_vehicle_threat": 0.98 if veh else 0.02,
            "alarm": alarm,
            "lage": lage,
            "einheit": best_unit,
            "risk_level": risk_level,
            "risk_score": score,
            "confidence": 0.82,
            "latency_ms": 0.2,
        }

    def _maybe_deepseek_second_opinion(self, bn: Dict[str, Any], triage: Dict[str, Any]) -> str:
        """Gedrosselte System-2-Zweitmeinung (max. 1x alle 18 s, rein beratend, keine Bilder)."""
        if not (self.enable_deepseek and self._deepseek_key):
            return ""
        now = time.time()
        if (now - self._last_ds_ts) < 18.0 and self._last_ds_text:
            return self._last_ds_text
        self._last_ds_ts = now
        try:
            from openai import OpenAI

            client = OpenAI(api_key=self._deepseek_key, base_url="https://api.deepseek.com", timeout=8.0)
            prompt_data = {
                "zone": bn.get("zone_id"),
                "density_pm2": bn.get("density_pm2"),
                "free_corridor_width_m": bn.get("free_corridor_width_m"),
                "blocked_duration_s": bn.get("blocked_duration_s"),
                "vehicle_in_corridor": bn.get("vehicle_in_corridor"),
                "jev_alarm": triage.get("alarm"),
                "unit": triage.get("einheit"),
            }
            resp = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Du gibst eine 1–2 Sätze lange, sachliche Zweitmeinung für einen Sicherheits-Leitstand "
                            "(nur beratend, keine Emojis). Nenne kurz Grund und konkrete Entlastungsmaßnahme."
                        ),
                    },
                    {"role": "user", "content": json.dumps(prompt_data, ensure_ascii=False)},
                ],
                temperature=0.2,
                max_tokens=110,
            )
            self._last_ds_text = str(resp.choices[0].message.content or "").strip()
        except Exception:
            pass
        return self._last_ds_text

    def evaluate(
        self,
        bn_metrics: Dict[str, Any],
        allow_deepseek: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[AlertProposal]]:
        """
        Führt Freshness-Gate -> Jev System-1 (oder Regel-Fallback) -> Harte Regeln -> Proposal aus.
        Gibt `(decision_dict, optional_AlertProposal)` zurück.
        """
        if bn_metrics.get("is_stale"):
            dec = {
                "status": "LAGE_UNKLAR",
                "reason": f"Sensordaten zu alt ({bn_metrics.get('data_age_s')}s > 3.0s) — kein Jev-Aufruf.",
                "jev_mode": "skipped_stale",
                "alarm": "nein",
                "risk_score": 0.0,
                "recommended_unit": None,
                "bottleneck": bn_metrics,
            }
            self._last_decision = dec
            return dec, None

        units = bn_metrics.get("nearest_free_units") or []
        free_ids = [u["id"] for u in units]

        # 1) System 1: TypeSafe Jev 1.14 (wenn Key vorhanden) oder transparenter Regel-Fallback
        triage: Dict[str, Any]
        if self.jev.is_configured:
            state_txt = json.dumps(
                {
                    "zone": bn_metrics["zone_id"],
                    "density_pm2": bn_metrics["density_pm2"],
                    "density_trend_per_min": bn_metrics["density_trend_per_min"],
                    "outflow_mps": bn_metrics["outflow_mps"],
                    "inflow_mps": bn_metrics["inflow_mps"],
                    "free_corridor_width_m": bn_metrics["free_corridor_width_m"],
                    "required_rescue_width_m": bn_metrics["required_rescue_width_m"],
                    "corridor_blocked": bn_metrics["corridor_blocked"],
                    "blocked_duration_s": bn_metrics["blocked_duration_s"],
                    "vehicle_in_corridor": bn_metrics["vehicle_in_corridor"],
                    "free_units": units,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            jev_res = self.jev.evaluate(state_txt, free_unit_ids=free_ids)
            if jev_res.ok and not jev_res.offline:
                triage = {
                    "jev_mode": "live",
                    "is_bottleneck_critical": round(float(jev_res.is_bottleneck_critical), 3),
                    "is_rescue_lane_blocked": round(float(jev_res.is_rescue_lane_blocked), 3),
                    "is_vehicle_threat": round(float(jev_res.is_vehicle_threat), 3),
                    "alarm": jev_res.alarm,
                    "lage": jev_res.lage,
                    "einheit": jev_res.einheit,
                    "risk_level": int(jev_res.risk_level),
                    "risk_score": round(float(jev_res.alarm_prob * jev_res.dringlichkeit), 3),
                    "confidence": round(float(jev_res.alarm_prob), 3),
                    "latency_ms": round(float(jev_res.latency_ms), 1),
                }
            else:
                triage = self._rule_fallback_scores(bn_metrics)
        else:
            triage = self._rule_fallback_scores(bn_metrics)

        # 2) Harte Sicherheitsregeln unabhängig von Jev
        hard_override = bool(
            bn_metrics.get("vehicle_in_corridor")
            or (bn_metrics.get("corridor_blocked") and float(bn_metrics.get("free_corridor_width_m", 4.4)) < 2.2)
        )
        if hard_override and triage["risk_score"] < 0.75:
            triage["risk_score"] = 0.85
            triage["alarm"] = "sofort Kräfte entsenden"

        # 3) Optionale DeepSeek-Zweitmeinung bei hohem Risiko oder niedriger Konfidenz
        second_opinion = ""
        if allow_deepseek and (triage["risk_score"] >= 0.60 or triage["confidence"] < 0.70):
            second_opinion = self._maybe_deepseek_second_opinion(bn_metrics, triage)

        unit_info = next((u for u in units if u["id"] == triage["einheit"]), units[0] if units else None)
        status_str = (
            "ENGPASS_BLOCKIERT"
            if (bn_metrics.get("corridor_blocked") or triage["risk_score"] >= 0.60)
            else ("ENGPASS_ERHOEHT" if triage["risk_score"] >= 0.35 else "ENGPASS_FREI")
        )

        decision = {
            "status": status_str,
            **triage,
            "hard_rule_override": hard_override,
            "recommended_unit": unit_info,
            "second_opinion": second_opinion,
            "bottleneck": bn_metrics,
        }
        self._last_decision = decision

        # 4) Leitstand-Vorschlag nur ab Schwelle >= 0.60 (Mensch bestätigt!)
        proposal: Optional[AlertProposal] = None
        if triage["risk_score"] >= 0.60:
            self._prop_seq += 1
            u_txt = (
                f"{unit_info['id']} ({unit_info['walking_dist_m']}m / ETA {unit_info['eta_s']}s)"
                if unit_info
                else "keine freie Einheit"
            )
            reason = (
                f"{triage['lage']} · Dichte {bn_metrics['density_pm2']}/m² · "
                f"freie Breite {bn_metrics['free_corridor_width_m']}m (Soll {bn_metrics['required_rescue_width_m']}m) · "
                f"Empfehlung: {u_txt} [{triage['jev_mode'].upper()}]"
            )
            if second_opinion:
                reason += f" | Zweitmeinung: {second_opinion}"
            proposal = AlertProposal(
                proposal_id=f"jev_{self._prop_seq:05d}",
                rule_id="JEV_BOTTLENECK_BLOCKED",
                severity="critical" if triage["risk_score"] >= 0.75 else "warn",
                title=f"Engpass blockiert ({bn_metrics['zone_id']})",
                reason=reason,
                enu_m=(float(bn_metrics["center_enu"][0]), float(bn_metrics["center_enu"][1])),
                metrics={
                    "jev_mode": triage["jev_mode"],
                    "risk_score": triage["risk_score"],
                    "is_bottleneck_critical": triage["is_bottleneck_critical"],
                    "is_rescue_lane_blocked": triage["is_rescue_lane_blocked"],
                    "unit": triage["einheit"],
                    "free_width_m": bn_metrics["free_corridor_width_m"],
                },
            )
            if self.audit is not None:
                self.audit.log_event("jev_bottleneck_evaluation", {"decision": decision, "proposal_id": proposal.proposal_id})

        return decision, proposal
