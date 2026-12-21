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
        self._alert_since: Dict[str, float] = {}
        self._div_streak: int = 0

    def _new_proposal_id(self) -> str:
        self._proposal_seq += 1
        return f"prop_{self._proposal_seq:05d}"

    @staticmethod
    def _zone_name_from_enu(e_m: float, n_m: float) -> str:
        """Lesbarer Sektorname für Einsatzkräfte (WO?)."""
        ns = "Nord" if n_m >= 24.0 else ("Mitte" if n_m >= 14.0 else "Sued")
        ew = "West" if e_m <= -4.0 else ("Ost" if e_m >= 4.0 else "Zentrum")
        return f"Sektor {ns}-{ew} (E={e_m:+.0f}m, N={n_m:.0f}m)"

    def _track_alert_duration(self, key: str, ts_wall: float) -> float:
        if key not in self._alert_since:
            self._alert_since[key] = ts_wall
        return max(0.0, ts_wall - self._alert_since[key])

    def evaluate(
        self,
        spatial: SpatialFrame,
        work_bgr: Optional[np.ndarray] = None,
        pose_counts: Optional[Dict[str, int]] = None,
    ) -> SituationSnapshot:
        cs = self.cell_size_m
        area_m2 = cs * cs
        is_cal = spatial.depth_calib_source in ("laser", "lidar", "reference")

        # 1) Dichte strikt je 2x2m-Rasterzelle + Hotspot-Ort (3D ENU + 2D Bild-Schwerpunkt)
        cell_bins: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        moving = 0
        for p in spatial.persons:
            if p.state == "coasting" and p.missed_s > 1.2:
                continue
            key = (int(math.floor(p.e_m / cs)), int(math.floor(p.n_m / cs)))
            cell_bins.setdefault(key, []).append((p.u_norm, p.v_norm))
            if math.hypot(p.vx_ms, p.vy_ms) >= 0.45:
                moving += 1

        max_dens = 0.0
        hotspot_enu = (0.0, 0.0)
        hotspot_uv: Optional[Tuple[float, float]] = None
        hotspot_persons = 0
        for (ix, iy), uvs in cell_bins.items():
            cnt = len(uvs)
            dens = cnt / area_m2
            if dens > max_dens:
                max_dens = dens
                hotspot_persons = cnt
                hotspot_enu = ((ix + 0.5) * cs, (iy + 0.5) * cs)
                hotspot_uv = (
                    sum(u for u, _ in uvs) / float(cnt),
                    sum(v for _, v in uvs) / float(cnt),
                )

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
        active_alerts: List[Dict[str, object]] = []
        active_keys = set()
        risk = "NORMAL"
        ts_w = float(spatial.ts_wall)
        hs_zone = self._zone_name_from_enu(hotspot_enu[0], hotspot_enu[1])
        cal_hint = "" if is_cal else " [unkalibriert]"

        # 3a) Fahrzeug in / direkt neben Fußgängerzone — klare Unterscheidung STEHEND (Hinweis) vs. FAHREND (Kritisch)!
        ped_vehicles = []
        for v in spatial.vehicles:
            cls_v = str(v.get("cls") or "").lower()
            if cls_v not in ("car", "van", "truck", "bus"):
                continue
            venu = v.get("enu_m") or [0.0, 15.0]
            ve, vn = float(venu[0]), float(venu[1])
            near_p = sum(1 for p in spatial.persons if math.hypot(p.e_m - ve, p.n_m - vn) <= 9.0)
            in_ped_zone = (abs(ve) <= 12.0 and 5.0 <= vn <= 33.5) or (near_p >= 5)
            if in_ped_zone:
                spd_v = float(v.get("speed_ms", 0.0))
                is_mov = bool(v.get("is_moving", spd_v >= 0.45))
                ped_vehicles.append((v, ve, vn, near_p, spd_v, is_mov))

        # Fahrende Fahrzeuge zuerst priorisieren
        ped_vehicles.sort(key=lambda x: (not x[5], -x[4], -x[3]))
        for v0, ve0, vn0, near_p0, spd_v0, is_mov0 in ped_vehicles[:2]:
            vcls = str(v0.get("cls") or "Fahrzeug").upper()
            vid = str(v0.get("track_id") or "V1")
            vzone = self._zone_name_from_enu(ve0, vn0)
            ak = "R_VEHICLE_MOVING_CROWD" if is_mov0 else "R_VEHICLE_IN_PEDESTRIAN_ZONE"
            # Bündelung nach Regel + Sektor (nicht nach flüchtiger V-ID -> auch über Video-Loops exakt 1 Eintrag!)
            zone_slug = vzone.split("(")[0].strip().replace(" ", "_")
            ev_key = f"{ak}:{zone_slug}"
            active_keys.add(ev_key)
            since_s = round(self._track_alert_duration(ev_key, ts_w), 1)
            if is_mov0:
                risk = "KRITISCH"
                sev = "critical"
                title_v = f"FAHRENDES Fahrzeug Richtung Menge ({vcls} #{vid})"
                what_v = f"FAHRENDES FAHRZEUG ({vcls} #{vid}, {spd_v0*3.6:.0f} km/h)"
                reason_v = f"{vcls} (#{vid}) bewegt sich mit {spd_v0*3.6:.0f} km/h in {vzone} ({near_p0} Pers. im 9m-Umkreis), seit {since_s:.0f}s."
            else:
                if risk == "NORMAL":
                    risk = "ERHOEHT"
                sev = "warn"
                title_v = f"Stehendes Fahrzeug in Fußgängerzone ({vcls} #{vid})"
                what_v = f"STEHENDES FAHRZEUG ({vcls} #{vid})"
                reason_v = f"Stehender {vcls} (#{vid}) in {vzone} ({near_p0} Pers. im 9m-Umkreis), seit {since_s:.0f}s — Zufahrt prüfen."

            active_alerts.append({
                "event_key": ev_key,
                "rule_id": ak,
                "severity": sev,
                "what": what_v,
                "where": vzone,
                "since_s": since_s,
                "bbox_norm": v0.get("bbox_norm"),
                "enu_m": [round(ve0, 1), round(vn0, 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=ev_key,
                    event_key=ev_key,
                    rule_id=ak,
                    severity=sev,
                    title=title_v,
                    reason=reason_v,
                    enu_m=(ve0, vn0),
                    metrics={"vehicle_cls": vcls, "speed_kmh": round(spd_v0 * 3.6, 1), "is_moving": is_mov0, "near_persons": near_p0, "since_s": since_s},
                    ts_wall=ts_w,
                )
            )

        # 3b) Dichte pro 2x2m Rasterzelle
        if max_dens >= self.DENSITY_CRIT_PM2:
            risk = "KRITISCH"
            ak = "R_DENSITY_CRITICAL"
            active_keys.add(ak)
            since_s = round(self._track_alert_duration(ak, ts_w), 1)
            active_alerts.append({
                "rule_id": ak,
                "severity": "critical",
                "what": f"KRITISCHE DICHTE ({max_dens:.1f} Pers./m²{cal_hint})",
                "where": hs_zone,
                "since_s": since_s,
                "hotspot_uv": list(hotspot_uv) if hotspot_uv else None,
                "enu_m": [round(hotspot_enu[0], 1), round(hotspot_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=f"{ak}:{hs_zone[:18]}",
                    event_key=f"{ak}:{hs_zone[:18]}",
                    rule_id=ak,
                    severity="critical",
                    title="Kritische Personendichte",
                    reason=f"{max_dens:.1f} Pers./m²{cal_hint} ({hotspot_persons} Pers. in 2×2m-Zelle) in {hs_zone}, seit {since_s:.0f}s.",
                    enu_m=hotspot_enu,
                    metrics={"max_density_pm2": round(max_dens, 2), "hotspot_persons": hotspot_persons, "since_s": since_s},
                    ts_wall=ts_w,
                )
            )
        elif max_dens >= self.DENSITY_WARN_PM2:
            if risk == "NORMAL":
                risk = "ERHOEHT"
            ak = "R_DENSITY_ELEVATED"
            active_keys.add(ak)
            since_s = round(self._track_alert_duration(ak, ts_w), 1)
            active_alerts.append({
                "event_key": f"{ak}:{hs_zone[:18]}",
                "rule_id": ak,
                "severity": "warn",
                "what": f"ERHOEHTE DICHTE ({max_dens:.1f} Pers./m²{cal_hint})",
                "where": hs_zone,
                "since_s": since_s,
                "hotspot_uv": list(hotspot_uv) if hotspot_uv else None,
                "enu_m": [round(hotspot_enu[0], 1), round(hotspot_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=f"{ak}:{hs_zone[:18]}",
                    event_key=f"{ak}:{hs_zone[:18]}",
                    rule_id=ak,
                    severity="warn",
                    title="Erhöhte Personendichte",
                    reason=f"{max_dens:.1f} Pers./m²{cal_hint} ({hotspot_persons} Pers. in 2×2m-Zelle) in {hs_zone}, seit {since_s:.0f}s.",
                    enu_m=hotspot_enu,
                    metrics={"max_density_pm2": round(max_dens, 2), "since_s": since_s},
                    ts_wall=ts_w,
                )
            )

        # 3c) Helbing-Turbulenz (erst ab echter hoher Dichte >= 2.5 Pers./m²)
        if helbing >= self.PRESSURE_CRIT and max_dens >= 2.5:
            risk = "KRITISCH"
            ak = "R_HELBING_TURBULENCE"
            active_keys.add(ak)
            since_s = round(self._track_alert_duration(ak, ts_w), 1)
            active_alerts.append({
                "rule_id": ak,
                "severity": "critical",
                "what": f"CROWD-TURBULENZ (Druck {helbing:.2f})",
                "where": hs_zone,
                "since_s": since_s,
                "hotspot_uv": list(hotspot_uv) if hotspot_uv else None,
                "enu_m": [round(hotspot_enu[0], 1), round(hotspot_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=self._new_proposal_id(),
                    rule_id=ak,
                    severity="critical",
                    title="Crowd-Turbulenz erkannt",
                    reason=f"Helbing-Druck {helbing:.2f} bei {max_dens:.1f} Pers./m²{cal_hint} in {hs_zone}, seit {since_s:.0f}s.",
                    enu_m=hotspot_enu,
                    metrics={"helbing_pressure": round(helbing, 3), "max_density_pm2": round(max_dens, 2)},
                    ts_wall=ts_w,
                )
            )

        # 3d) Panik-Divergenz: verhindert 1-Frame-Spikes (Video-Loop/Auto) — nur bei anhaltender Divergenz & echter Menge!
        if div >= self.DIVERGENCE_CRIT and len(spatial.persons) >= 15 and max_dens >= 1.5:
            self._div_streak += 1
        else:
            self._div_streak = 0

        if self._div_streak >= 3:
            risk = "KRITISCH"
            ak = "R_PANIC_DIVERGENCE"
            active_keys.add(ak)
            since_s = round(self._track_alert_duration(ak, ts_w), 1)
            active_alerts.append({
                "rule_id": ak,
                "severity": "critical",
                "what": f"FLUCHTBEWEGUNG (Divergenz {div:.2f})",
                "where": hs_zone,
                "since_s": since_s,
                "hotspot_uv": list(hotspot_uv) if hotspot_uv else None,
                "enu_m": [round(hotspot_enu[0], 1), round(hotspot_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=self._new_proposal_id(),
                    rule_id=ak,
                    severity="critical",
                    title="Strahlenförmige Fluchtbewegung",
                    reason=f"Anhaltende Divergenz {div:.2f} ({len(spatial.persons)} Pers.) in {hs_zone}, seit {since_s:.0f}s.",
                    enu_m=hotspot_enu,
                    metrics={"divergence": round(div, 3), "persons": len(spatial.persons)},
                    ts_wall=ts_w,
                )
            )

        # 3e) Situatives Skelett (nur wenn tatsächlich aktiviert & liegende Person gefunden)
        if pose_counts and int(pose_counts.get("lying", 0)) > 0:
            risk = "KRITISCH"
            ak = "R_POSE_LYING"
            active_keys.add(ak)
            since_s = round(self._track_alert_duration(ak, ts_w), 1)
            active_alerts.append({
                "rule_id": ak,
                "severity": "critical",
                "what": f"LIEGENDE PERSON ({int(pose_counts['lying'])})",
                "where": hs_zone,
                "since_s": since_s,
                "enu_m": [round(hotspot_enu[0], 1), round(hotspot_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=self._new_proposal_id(),
                    rule_id=ak,
                    severity="critical",
                    title="Liegende Person im Sichtfeld",
                    reason=f"Situatives Skelett-Modell meldet {pose_counts['lying']} liegende Person(en) in {hs_zone}, seit {since_s:.0f}s.",
                    enu_m=hotspot_enu,
                    metrics={"lying": int(pose_counts["lying"])},
                    ts_wall=ts_w,
                )
            )

        # Abgelaufene Alarm-Timer bereinigen
        for k in list(self._alert_since.keys()):
            if k not in active_keys:
                del self._alert_since[k]

        return SituationSnapshot(
            ts_wall=ts_w,
            cam_id=spatial.cam_id,
            person_count=len(spatial.persons),
            moving_count=moving,
            max_density_pm2=round(max_dens, 2),
            is_calibrated=is_cal,
            hotspot_enu=hotspot_enu,
            hotspot_uv=hotspot_uv,
            hotspot_persons=hotspot_persons,
            helbing_pressure=round(helbing, 3),
            divergence=round(div, 3),
            counterflow_ratio=round(counterflow, 3),
            stop_and_go_index=round(stop_go, 3),
            risk_level=risk,
            depth_calib_source=spatial.depth_calib_source,
            active_alerts=active_alerts,
            proposals=proposals,
        )
