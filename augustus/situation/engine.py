"""
Schicht 4 — Lage- & Regel-Engine (`augustus/situation/engine.py`)
=================================================================
Berechnet aus dem metrischen `SpatialFrame` (Schicht 3) Dichte (Pers./m²), Fluss,
Helbing-Turbulenz, Divergenz und Gegenstrom und erzeugt nachvollziehbare, rein
regelbasierte `AlertProposal`s. Das LLM hat hier KEINE Entscheidungsgewalt.

Sicherheits-Garantien:
  - Alle Regeln nutzen koordinatenfreie, stabile Schlüssel (`rule_id:Sektor_Name`).
  - Hysterese (`HYSTERESIS_END_S = 4.0 s`) verhindert 0-Sprünge bei 1-Frame-Aussetzern.
  - Ohne metrische Eichung (`default`) setzt Dichte höchstens Stufe `ERHOEHT` (nie `KRITISCH`).
  - Fahrzeugzonen stammen aus `SiteConfig` (Polygone), nie fest verdrahtet; `KRITISCH`
    („Richtung Menge“) erfordert reale Personen in der Nähe.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from augustus.contracts import AlertProposal, SituationSnapshot, SpatialFrame
from augustus.spatial.site_config import SiteConfig
from crowd_physics import CrowdPhysicsEngine


class SituationEngine:
    """Deterministische Lagebewertung & Schwellwert-Regelwerk (Schicht 4)."""

    DENSITY_WARN_PM2 = 2.5
    DENSITY_CRIT_PM2 = 4.0
    PRESSURE_CRIT = 0.45
    DIVERGENCE_CRIT = 1.2
    HYSTERESIS_END_S = 4.0

    def __init__(
        self,
        cell_size_m: float = 2.0,
        site_config: Optional[SiteConfig] = None,
    ) -> None:
        self.cell_size_m = max(0.5, float(cell_size_m))
        self.site = site_config if site_config is not None else SiteConfig.load()
        self.physics = CrowdPhysicsEngine()
        self._proposal_seq = 0
        self._alert_since: Dict[str, float] = {}
        self._alert_last_seen: Dict[str, float] = {}
        self._lying_since: Dict[int, float] = {}
        self._lying_last_seen: Dict[int, float] = {}
        self._div_streak: int = 0
        self._scuffle_streak: int = 0
        self.lying_min_duration_s: float = 5.0

        thr = self.site.thresholds or {}
        self.density_warn_pm2 = float(thr.get("density_warn_pm2", self.DENSITY_WARN_PM2))
        self.density_crit_pm2 = float(thr.get("density_crit_pm2", self.DENSITY_CRIT_PM2))
        self.pressure_crit = float(thr.get("helbing_pressure_crit", self.PRESSURE_CRIT))
        self.divergence_crit = float(thr.get("divergence_crit", self.DIVERGENCE_CRIT))
        self.hysteresis_end_s = float(thr.get("hysteresis_end_s", self.HYSTERESIS_END_S))
        self.veh_crowd_radius_m = float(thr.get("vehicle_crowd_radius_m", 9.0))
        self.veh_crowd_min_persons = int(thr.get("vehicle_crowd_min_persons", 3))

    def _new_proposal_id(self) -> str:
        self._proposal_seq += 1
        return f"prop_{self._proposal_seq:05d}"

    @staticmethod
    def _sector_slug(e_m: float, n_m: float) -> str:
        """Koordinatenfreier, stabiler Sektor-Schlüssel (wandert nicht bei 1m Hotspot-Drift)."""
        ns = "Nord" if n_m >= 24.0 else ("Mitte" if n_m >= 14.0 else "Sued")
        ew = "West" if e_m <= -4.0 else ("Ost" if e_m >= 4.0 else "Zentrum")
        return f"Sektor_{ns}-{ew}"

    @classmethod
    def _zone_name_from_enu(cls, e_m: float, n_m: float) -> str:
        """Lesbarer Sektorname für Einsatzkräfte (WO?)."""
        slug = cls._sector_slug(e_m, n_m).replace("_", " ")
        return f"{slug} (E={e_m:+.0f}m, N={n_m:.0f}m)"

    def _track_alert_duration(self, key: str, ts_wall: float) -> float:
        """Startzeit je stabilem Schlüssel mit Hysterese gegen 1-Frame-Aussetzer."""
        if key not in self._alert_since:
            self._alert_since[key] = ts_wall
        self._alert_last_seen[key] = ts_wall
        return max(0.0, ts_wall - self._alert_since[key])

    def _expire_stale_alerts(self, active_keys: set, ts_wall: float) -> None:
        """Löscht einen Seit-Timer erst nach `hysteresis_end_s` ununterbrochener Ruhe."""
        for k in list(self._alert_since.keys()):
            if k in active_keys:
                continue
            last = self._alert_last_seen.get(k, ts_wall)
            if (ts_wall - last) > self.hysteresis_end_s:
                self._alert_since.pop(k, None)
                self._alert_last_seen.pop(k, None)

    def evaluate(
        self,
        spatial: SpatialFrame,
        work_bgr: Optional[np.ndarray] = None,
        pose_counts: Optional[Dict[str, int]] = None,
    ) -> SituationSnapshot:
        cs = self.cell_size_m
        area_m2 = cs * cs
        is_cal = spatial.depth_calib_source in ("laser", "lidar", "reference", "ground_plane")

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
        active_keys: set = set()
        risk = "NORMAL"
        ts_w = float(spatial.ts_wall)
        hs_slug = self._sector_slug(hotspot_enu[0], hotspot_enu[1])
        hs_zone = self._zone_name_from_enu(hotspot_enu[0], hotspot_enu[1])
        cal_hint = "" if is_cal else " [unkalibriert]"

        # 3a) Fahrzeug in konfigurierter Fußgängerzone (SiteConfig-Polygon!) oder direkt neben Menschenmenge
        ped_vehicles = []
        for v in spatial.vehicles:
            cls_v = str(v.get("cls") or "").lower()
            if cls_v not in ("car", "van", "truck", "bus"):
                continue
            venu = v.get("enu_m") or [0.0, 15.0]
            ve, vn = float(venu[0]), float(venu[1])
            near_p = sum(1 for p in spatial.persons if math.hypot(p.e_m - ve, p.n_m - vn) <= self.veh_crowd_radius_m)
            z_match = self.site.match_pedestrian_zone(ve, vn)
            in_ped_zone = (z_match is not None) or (near_p >= max(5, self.veh_crowd_min_persons))
            if in_ped_zone:
                spd_v = float(v.get("speed_ms", 0.0))
                is_mov = bool(v.get("is_moving", spd_v >= 0.45))
                ped_vehicles.append((v, ve, vn, near_p, spd_v, is_mov, z_match))

        ped_vehicles.sort(key=lambda x: (not (x[5] and x[3] >= self.veh_crowd_min_persons), -x[4], -x[3]))
        for v0, ve0, vn0, near_p0, spd_v0, is_mov0, z_match0 in ped_vehicles[:2]:
            vcls = str(v0.get("cls") or "Fahrzeug").upper()
            vid = str(v0.get("track_id") or "V1")
            v_slug = z_match0.zone_id if z_match0 is not None else self._sector_slug(ve0, vn0)
            vzone = f"{z_match0.name} ({self._sector_slug(ve0, vn0).replace('_', ' ')})" if z_match0 else self._zone_name_from_enu(ve0, vn0)

            # KRITISCH („Richtung Menge“) NUR wenn fahrend UND tatsächlich Personen in der Nähe!
            if is_mov0 and near_p0 >= self.veh_crowd_min_persons:
                ak = "R_VEHICLE_MOVING_CROWD"
                ev_key = f"{ak}:{v_slug}"
                active_keys.add(ev_key)
                since_s = round(self._track_alert_duration(ev_key, ts_w), 1)
                risk = "KRITISCH"
                sev = "critical"
                title_v = f"FAHRENDES Fahrzeug Richtung Menge ({vcls} #{vid})"
                what_v = f"FAHRENDES FAHRZEUG ({vcls} #{vid}, {spd_v0*3.6:.0f} km/h)"
                reason_v = f"{vcls} (#{vid}) bewegt sich mit {spd_v0*3.6:.0f} km/h in {vzone} ({near_p0} Pers. im {self.veh_crowd_radius_m:.0f}m-Umkreis), seit {since_s:.0f}s."
            elif near_p0 >= self.veh_crowd_min_persons or z_match0 is not None:
                # Ohne Personen in der Nähe oder stehend -> höchstens Hinweis/Warnung (nie KRITISCH „Richtung Menge“)
                if near_p0 == 0 and z_match0 is None:
                    continue
                ak = "R_VEHICLE_IN_PEDESTRIAN_ZONE"
                ev_key = f"{ak}:{v_slug}"
                active_keys.add(ev_key)
                since_s = round(self._track_alert_duration(ev_key, ts_w), 1)
                if risk == "NORMAL":
                    risk = "ERHOEHT"
                sev = "warn"
                state_txt = f"fahrend ({spd_v0*3.6:.0f} km/h, ohne Menge)" if is_mov0 else "stehend"
                title_v = f"Fahrzeug in Sperrzone ({vcls} #{vid}, {state_txt})"
                what_v = f"FAHRZEUG IN ZONE ({vcls} #{vid}, {state_txt})"
                reason_v = f"{vcls} (#{vid}, {state_txt}) in {vzone} ({near_p0} Pers. im Umkreis), seit {since_s:.0f}s — Zufahrt prüfen."
            else:
                continue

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

        # 3b) Dichte pro 2x2m Rasterzelle — ohne Eichung (`not is_cal`) HÖCHSTENS Stufe ERHOEHT!
        if max_dens >= self.density_crit_pm2 and is_cal:
            risk = "KRITISCH"
            ak = "R_DENSITY_CRITICAL"
            ev_key = f"{ak}:{hs_slug}"
            active_keys.add(ev_key)
            since_s = round(self._track_alert_duration(ev_key, ts_w), 1)
            active_alerts.append({
                "event_key": ev_key,
                "rule_id": ak,
                "severity": "critical",
                "what": f"KRITISCHE DICHTE ({max_dens:.1f} Pers./m²)",
                "where": hs_zone,
                "since_s": since_s,
                "hotspot_uv": list(hotspot_uv) if hotspot_uv else None,
                "enu_m": [round(hotspot_enu[0], 1), round(hotspot_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=ev_key,
                    event_key=ev_key,
                    rule_id=ak,
                    severity="critical",
                    title="Kritische Personendichte",
                    reason=f"{max_dens:.1f} Pers./m² ({hotspot_persons} Pers. in 2×2m-Zelle) in {hs_zone}, seit {since_s:.0f}s.",
                    enu_m=hotspot_enu,
                    metrics={"max_density_pm2": round(max_dens, 2), "hotspot_persons": hotspot_persons, "since_s": since_s},
                    ts_wall=ts_w,
                )
            )
        elif max_dens >= self.density_warn_pm2:
            if risk == "NORMAL":
                risk = "ERHOEHT"
            ak = "R_DENSITY_ELEVATED"
            ev_key = f"{ak}:{hs_slug}"
            active_keys.add(ev_key)
            since_s = round(self._track_alert_duration(ev_key, ts_w), 1)
            dens_desc = f"{max_dens:.1f} Pers./m²" if is_cal else f"~{hotspot_persons} Pers./Zelle [unkalibriert]"
            active_alerts.append({
                "event_key": ev_key,
                "rule_id": ak,
                "severity": "warn",
                "what": f"ERHOEHTE DICHTE ({dens_desc})",
                "where": hs_zone,
                "since_s": since_s,
                "hotspot_uv": list(hotspot_uv) if hotspot_uv else None,
                "enu_m": [round(hotspot_enu[0], 1), round(hotspot_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=ev_key,
                    event_key=ev_key,
                    rule_id=ak,
                    severity="warn",
                    title="Erhöhte Personendichte" if is_cal else "Hohe Personendichte (unkalibriert)",
                    reason=f"{dens_desc} in {hs_zone}, seit {since_s:.0f}s.",
                    enu_m=hotspot_enu,
                    metrics={"max_density_pm2": round(max_dens, 2), "hotspot_persons": hotspot_persons, "since_s": since_s},
                    ts_wall=ts_w,
                )
            )

        # 3c) Helbing-Turbulenz (stabiler Schlüssel pro Sektor, erst ab echter Dichte >= 2.5 Pers./m²)
        if helbing >= self.pressure_crit and max_dens >= 2.5:
            ak = "R_HELBING_TURBULENCE"
            ev_key = f"{ak}:{hs_slug}"
            active_keys.add(ev_key)
            since_s = round(self._track_alert_duration(ev_key, ts_w), 1)
            sev_h = "critical" if is_cal else "warn"
            if is_cal:
                risk = "KRITISCH"
            elif risk == "NORMAL":
                risk = "ERHOEHT"
            active_alerts.append({
                "event_key": ev_key,
                "rule_id": ak,
                "severity": sev_h,
                "what": f"CROWD-TURBULENZ (Druck {helbing:.2f}{cal_hint})",
                "where": hs_zone,
                "since_s": since_s,
                "hotspot_uv": list(hotspot_uv) if hotspot_uv else None,
                "enu_m": [round(hotspot_enu[0], 1), round(hotspot_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=ev_key,
                    event_key=ev_key,
                    rule_id=ak,
                    severity=sev_h,
                    title="Crowd-Turbulenz erkannt",
                    reason=f"Helbing-Druck {helbing:.2f} bei {max_dens:.1f} Pers./m²{cal_hint} in {hs_zone}, seit {since_s:.0f}s.",
                    enu_m=hotspot_enu,
                    metrics={"helbing_pressure": round(helbing, 3), "max_density_pm2": round(max_dens, 2), "since_s": since_s},
                    ts_wall=ts_w,
                )
            )

        # 3d) Panik-Divergenz & akute Flucht-/Sprintwelle (stabiler Schlüssel pro Sektor, 2-Tick-Streak)
        sprint_persons = [p for p in spatial.persons if math.hypot(p.vx_ms, p.vy_ms) >= 2.0]
        sprint_wave = (len(sprint_persons) >= 8) and (max_dens >= 1.0)
        if (div >= self.divergence_crit and len(spatial.persons) >= 15 and max_dens >= 1.5) or sprint_wave:
            self._div_streak += 1
        else:
            self._div_streak = 0

        if self._div_streak >= 2:
            risk = "KRITISCH"
            ak = "R_PANIC_DIVERGENCE"
            if sprint_wave:
                sp_e = sum(float(p.e_m) for p in sprint_persons) / float(len(sprint_persons))
                sp_n = sum(float(p.n_m) for p in sprint_persons) / float(len(sprint_persons))
                pan_enu = (round(sp_e, 1), round(sp_n, 1))
                pan_slug = self._sector_slug(pan_enu[0], pan_enu[1])
                pan_zone = self._zone_name_from_enu(pan_enu[0], pan_enu[1])
                what_p = f"FLUCHTWELLE ({len(sprint_persons)} Pers. > 2,0 m/s)"
                title_p = "Fluchtbewegung / Panikwelle erkannt"
                reason_p = f"{len(sprint_persons)} Personen rennen gleichzeitig (> 2,0 m/s, Divergenz {div:.2f}) in {pan_zone}."
            else:
                pan_enu = hotspot_enu
                pan_slug = hs_slug
                pan_zone = hs_zone
                what_p = f"FLUCHTBEWEGUNG (Divergenz {div:.2f})"
                title_p = "Strahlenförmige Fluchtbewegung"
                reason_p = f"Anhaltende Divergenz {div:.2f} ({len(spatial.persons)} Pers.) in {pan_zone}."
            ev_key = f"{ak}:{pan_slug}"
            active_keys.add(ev_key)
            since_s = round(self._track_alert_duration(ev_key, ts_w), 1)
            active_alerts.append({
                "event_key": ev_key,
                "rule_id": ak,
                "severity": "critical",
                "what": what_p,
                "where": pan_zone,
                "since_s": since_s,
                "hotspot_uv": list(hotspot_uv) if hotspot_uv else None,
                "enu_m": [round(pan_enu[0], 1), round(pan_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=ev_key,
                    event_key=ev_key,
                    rule_id=ak,
                    severity="critical",
                    title=title_p,
                    reason=f"{reason_p} Seit {since_s:.0f}s.",
                    enu_m=pan_enu,
                    metrics={"divergence": round(div, 3), "sprinting": len(sprint_persons), "persons": len(spatial.persons), "since_s": since_s},
                    ts_wall=ts_w,
                )
            )

        # 3d2) Tumult / Auseinandersetzung (R_POSE_SCUFFLE):
        #      Entweder explizite `scuffle`-Haltung ODER >= 3 schnelle Personen (>= 1.8 m/s)
        #      mit gegenläufiger Bewegungsrichtung in einer 4x4m-Zelle (2-Tick-Streak).
        scuffle_tracks = [p for p in spatial.persons if getattr(p, "posture", "unknown") == "scuffle"]
        tumult_enu: Optional[Tuple[float, float]] = None
        tumult_cnt = len(scuffle_tracks)
        if scuffle_tracks:
            tumult_enu = (
                round(sum(float(p.e_m) for p in scuffle_tracks) / len(scuffle_tracks), 1),
                round(sum(float(p.n_m) for p in scuffle_tracks) / len(scuffle_tracks), 1),
            )
        else:
            fast_cells: Dict[Tuple[int, int], List[Any]] = {}
            for p in spatial.persons:
                if math.hypot(p.vx_ms, p.vy_ms) >= 1.8:
                    key4 = (int(math.floor(p.e_m / 4.0)), int(math.floor(p.n_m / 4.0)))
                    fast_cells.setdefault(key4, []).append(p)
            best_cell = None
            for pts4 in fast_cells.values():
                if len(pts4) < 3:
                    continue
                # Prüfe auf gegenläufige Richtungen (dot < -0.2) -> Gerangel / Tumult statt geordnetes Joggen
                opposing = False
                for i in range(len(pts4)):
                    v1x, v1y = pts4[i].vx_ms, pts4[i].vy_ms
                    n1 = math.hypot(v1x, v1y) or 1.0
                    for j in range(i + 1, len(pts4)):
                        v2x, v2y = pts4[j].vx_ms, pts4[j].vy_ms
                        n2 = math.hypot(v2x, v2y) or 1.0
                        if (v1x * v2x + v1y * v2y) / (n1 * n2) < -0.2:
                            opposing = True
                            break
                    if opposing:
                        break
                if opposing and (best_cell is None or len(pts4) > len(best_cell)):
                    best_cell = pts4
            if best_cell is not None:
                tumult_cnt = len(best_cell)
                tumult_enu = (
                    round(sum(float(p.e_m) for p in best_cell) / len(best_cell), 1),
                    round(sum(float(p.n_m) for p in best_cell) / len(best_cell), 1),
                )

        if tumult_enu is not None:
            self._scuffle_streak += 1
        else:
            self._scuffle_streak = 0

        if self._scuffle_streak >= 2 and tumult_enu is not None:
            ak = "R_POSE_SCUFFLE"
            sc_slug = self._sector_slug(tumult_enu[0], tumult_enu[1])
            sc_zone = self._zone_name_from_enu(tumult_enu[0], tumult_enu[1])
            ev_key = f"{ak}:{sc_slug}"
            active_keys.add(ev_key)
            since_s = round(self._track_alert_duration(ev_key, ts_w), 1)
            sev_sc = "critical" if tumult_cnt >= 5 else "warn"
            if sev_sc == "critical":
                risk = "KRITISCH"
            elif risk == "NORMAL":
                risk = "ERHOEHT"
            active_alerts.append({
                "event_key": ev_key,
                "rule_id": ak,
                "severity": sev_sc,
                "what": f"TUMULT / GERANGEL ({tumult_cnt} Pers.)",
                "where": sc_zone,
                "since_s": since_s,
                "enu_m": [round(tumult_enu[0], 1), round(tumult_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=ev_key,
                    event_key=ev_key,
                    rule_id=ak,
                    severity=sev_sc,
                    title="Tumult / Auseinandersetzung prüfen",
                    reason=f"Hohe gegenläufige Bewegungsenergie ({tumult_cnt} Pers.) in {sc_zone}, seit {since_s:.0f}s — Sicherheitsdienst prüfen.",
                    enu_m=tumult_enu,
                    metrics={"tumult_persons": tumult_cnt, "scuffle_postures": len(scuffle_tracks), "since_s": since_s},
                    ts_wall=ts_w,
                )
            )

        # 3e) Medizinischer Notfall (liegende / zusammengesunkene Person / Helferkreis):
        #     Mindestdauer 5.0 s still vor Ort -> Meldung als Zustand + Ort an Sanitätsdienst (keine Wertung „betrunken“!).
        med_tracks = [
            p for p in spatial.persons
            if getattr(p, "posture", "unknown") == "lying"
            or (
                getattr(p, "posture", "unknown") in ("slumped", "helper_circle")
                and math.hypot(p.vx_ms, p.vy_ms) <= 0.30
            )
        ]
        active_lying_tids = set()
        qualified_lying = []
        for lp in med_tracks:
            tid = int(lp.track_id)
            active_lying_tids.add(tid)
            if tid not in self._lying_since:
                self._lying_since[tid] = ts_w
            self._lying_last_seen[tid] = ts_w
            dur_s = max(0.0, ts_w - self._lying_since[tid])
            if dur_s >= self.lying_min_duration_s:
                qualified_lying.append((lp, dur_s))
        for tid in list(self._lying_since.keys()):
            if tid not in active_lying_tids and (ts_w - self._lying_last_seen.get(tid, ts_w)) > self.hysteresis_end_s:
                self._lying_since.pop(tid, None)
                self._lying_last_seen.pop(tid, None)

        if qualified_lying:
            lp0, dur0 = max(qualified_lying, key=lambda x: x[1])
            l_enu = (float(lp0.e_m), float(lp0.n_m))
            l_slug = self._sector_slug(l_enu[0], l_enu[1])
            l_zone = self._zone_name_from_enu(l_enu[0], l_enu[1])
            p_kind = getattr(lp0, "posture", "lying")
            kind_de = "Liegende Person" if p_kind == "lying" else ("Helferkreis / Person am Boden" if p_kind == "helper_circle" else "Zusammengesunkene Person")
            risk = "KRITISCH"
            ak = "R_POSE_LYING"
            ev_key = f"{ak}:{l_slug}"
            active_keys.add(ev_key)
            since_s = round(max(dur0, self._track_alert_duration(ev_key, ts_w)), 1)
            active_alerts.append({
                "event_key": ev_key,
                "rule_id": ak,
                "severity": "critical",
                "what": f"MED. NOTFALL: {kind_de.upper()} (#{lp0.track_id})",
                "where": l_zone,
                "since_s": since_s,
                "enu_m": [round(l_enu[0], 1), round(l_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=ev_key,
                    event_key=ev_key,
                    rule_id=ak,
                    severity="critical",
                    title=f"Sanitätsdienst prüfen: {kind_de}",
                    reason=f"Track #{lp0.track_id} ({kind_de}) regungslos seit {since_s:.0f}s in {l_zone} — Zustand vor Ort prüfen.",
                    enu_m=l_enu,
                    metrics={"lying": len(qualified_lying), "posture": p_kind, "track_id": int(lp0.track_id), "since_s": since_s},
                    ts_wall=ts_w,
                )
            )
        elif not med_tracks and pose_counts and int(pose_counts.get("lying", 0)) > 0:
            # Rückwärtskompatibler Fallback für Legacy-Aufrufer mit reinem pose_counts-Dict
            risk = "KRITISCH"
            ak = "R_POSE_LYING"
            ev_key = f"{ak}:{hs_slug}"
            active_keys.add(ev_key)
            since_s = round(self._track_alert_duration(ev_key, ts_w), 1)
            active_alerts.append({
                "event_key": ev_key,
                "rule_id": ak,
                "severity": "critical",
                "what": f"LIEGENDE PERSON ({int(pose_counts['lying'])})",
                "where": hs_zone,
                "since_s": since_s,
                "enu_m": [round(hotspot_enu[0], 1), round(hotspot_enu[1], 1)],
            })
            proposals.append(
                AlertProposal(
                    proposal_id=ev_key,
                    event_key=ev_key,
                    rule_id=ak,
                    severity="critical",
                    title="Liegende Person im Sichtfeld",
                    reason=f"Situatives Skelett-Modell meldet {pose_counts['lying']} liegende Person(en) in {hs_zone}, seit {since_s:.0f}s.",
                    enu_m=hotspot_enu,
                    metrics={"lying": int(pose_counts["lying"]), "since_s": since_s},
                    ts_wall=ts_w,
                )
            )

        self._expire_stale_alerts(active_keys, ts_w)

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
