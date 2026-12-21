"""
Schicht 4 — Lage- & Regel-Engine (`augustus/situation/engine.py`)
=================================================================
Berechnet aus dem metrischen `SpatialFrame` (Schicht 3) Dichte (Pers./m²), Fluss,
Helbing-Turbulenz, Divergenz und Gegenstrom und erzeugt nachvollziehbare, rein
regelbasierte `AlertProposal`s. Das LLM hat hier KEINE Entscheidungsgewalt.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from augustus.contracts import AlertProposal, SituationSnapshot, SpatialFrame
from crowd_physics import CrowdPhysicsEngine


class SituationEngine:
    """Deterministische Lagebewertung & Schwellwert-Regelwerk (Schicht 4)."""

    DENSITY_WARN_PM2 = 2.5
    DENSITY_CRIT_PM2 = 4.0
    PRESSURE_CRIT = 0.45
    DIVERGENCE_CRIT = 1.2

    def __init__(self, cell_size_m: float = 2.0) -> None:
        self.cell_size_m = max(0.5, float(cell_size_m))
        self.physics = CrowdPhysicsEngine()
        self._proposal_seq = 0

    def _new_proposal_id(self) -> str:
        self._proposal_seq += 1
        return f"prop_{self._proposal_seq:05d}"

    def evaluate(
        self,
        spatial: SpatialFrame,
        work_bgr: Optional[np.ndarray] = None,
        pose_counts: Optional[Dict[str, int]] = None,
    ) -> SituationSnapshot:
        cs = self.cell_size_m
        area_m2 = cs * cs

        # 1) Dichte je 2x2m-Zelle + Schwerpunkt der dichtesten Zelle
        cell_bins: Dict[Tuple[int, int], int] = {}
        moving = 0
        for p in spatial.persons:
            if p.state == "coasting" and p.missed_s > 1.2:
                continue
            key = (int(math.floor(p.e_m / cs)), int(math.floor(p.n_m / cs)))
            cell_bins[key] = cell_bins.get(key, 0) + 1
            if math.hypot(p.vx_ms, p.vy_ms) >= 0.45:
                moving += 1

        max_dens = 0.0
        hotspot_enu = (0.0, 0.0)
        for (ix, iy), cnt in cell_bins.items():
            dens = cnt / area_m2
            if dens > max_dens:
                max_dens = dens
                hotspot_enu = ((ix + 0.5) * cs, (iy + 0.5) * cs)

        # 2) Optischer Fluss / Helbing-Turbulenz / Panik-Divergenz
        phys: Dict[str, float] = {}
        if work_bgr is not None and work_bgr.size > 0:
            phys = self.physics.update(work_bgr, max_density_pm2=max_dens, person_count=len(spatial.persons))

        helbing = float(phys.get("helbing_pressure", 0.0))
        div = float(phys.get("panic_divergence", 0.0))
        counterflow = float(phys.get("counterflow_ratio", 0.0))
        stop_go = float(phys.get("stop_and_go_index", 0.0))

        # 3) Feste, nachvollziehbare Schwellwert-Regeln (NIEMALS LLM!)
        proposals: List[AlertProposal] = []
        risk = "NORMAL"

        if max_dens >= self.DENSITY_CRIT_PM2:
            risk = "KRITISCH"
            proposals.append(
                AlertProposal(
                    proposal_id=self._new_proposal_id(),
                    rule_id="R_DENSITY_CRITICAL",
                    severity="critical",
                    title="Kritische Personendichte",
                    reason=f"Gemessene Dichte {max_dens:.1f} Pers./m² >= {self.DENSITY_CRIT_PM2:.1f} Pers./m².",
                    enu_m=hotspot_enu,
                    metrics={"max_density_pm2": round(max_dens, 2), "persons": len(spatial.persons)},
                    ts_wall=spatial.ts_wall,
                )
            )
        elif max_dens >= self.DENSITY_WARN_PM2:
            risk = "ERHOEHT"
            proposals.append(
                AlertProposal(
                    proposal_id=self._new_proposal_id(),
                    rule_id="R_DENSITY_ELEVATED",
                    severity="warn",
                    title="Erhöhte Personendichte",
                    reason=f"Gemessene Dichte {max_dens:.1f} Pers./m² >= {self.DENSITY_WARN_PM2:.1f} Pers./m².",
                    enu_m=hotspot_enu,
                    metrics={"max_density_pm2": round(max_dens, 2)},
                    ts_wall=spatial.ts_wall,
                )
            )

        # Helbing-Turbulenz existiert physikalisch erst bei dichter Menge (ab >= 2.0 Pers./m²)!
        if helbing >= self.PRESSURE_CRIT and max_dens >= 2.0:
            risk = "KRITISCH"
            proposals.append(
                AlertProposal(
                    proposal_id=self._new_proposal_id(),
                    rule_id="R_HELBING_TURBULENCE",
                    severity="critical",
                    title="Crowd-Turbulenz erkannt",
                    reason=f"Helbing-Druck {helbing:.2f} >= {self.PRESSURE_CRIT:.2f} bei {max_dens:.1f} Pers./m².",
                    enu_m=hotspot_enu,
                    metrics={"helbing_pressure": round(helbing, 3), "max_density_pm2": round(max_dens, 2)},
                    ts_wall=spatial.ts_wall,
                )
            )

        # Panik-Divergenz erfordert eine echte Menschenansammlung (verhindert Fehlalarme bei wenigen Passanten)
        if div >= self.DIVERGENCE_CRIT and len(spatial.persons) >= 15 and max_dens >= 0.75:
            risk = "KRITISCH"
            proposals.append(
                AlertProposal(
                    proposal_id=self._new_proposal_id(),
                    rule_id="R_PANIC_DIVERGENCE",
                    severity="critical",
                    title="Strahlenförmige Fluchtbewegung",
                    reason=f"Divergenz {div:.2f} >= {self.DIVERGENCE_CRIT:.2f} ({len(spatial.persons)} Personen).",
                    enu_m=hotspot_enu,
                    metrics={"divergence": round(div, 3), "persons": len(spatial.persons)},
                    ts_wall=spatial.ts_wall,
                )
            )

        if pose_counts and int(pose_counts.get("lying", 0)) > 0:
            risk = "KRITISCH"
            proposals.append(
                AlertProposal(
                    proposal_id=self._new_proposal_id(),
                    rule_id="R_POSE_LYING",
                    severity="critical",
                    title="Liegende Person im Sichtfeld",
                    reason=f"Situatives Skelett-Modell meldet {pose_counts['lying']} liegende Person(en).",
                    enu_m=hotspot_enu,
                    metrics={"lying": int(pose_counts["lying"])},
                    ts_wall=spatial.ts_wall,
                )
            )

        return SituationSnapshot(
            ts_wall=spatial.ts_wall,
            cam_id=spatial.cam_id,
            person_count=len(spatial.persons),
            moving_count=moving,
            max_density_pm2=round(max_dens, 2),
            helbing_pressure=round(helbing, 3),
            divergence=round(div, 3),
            counterflow_ratio=round(counterflow, 3),
            stop_and_go_index=round(stop_go, 3),
            risk_level=risk,
            depth_calib_source=spatial.depth_calib_source,
            proposals=proposals,
        )
