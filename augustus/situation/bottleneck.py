"""
Schicht 4 — Engpass- & Rettungsgassen-Monitor (`augustus/situation/bottleneck.py`)
==================================================================================
Überwacht definierte Engpass-Korridore (z. B. Durchgang zwischen Marktbuden) in ENU-Metern
und berechnet ALLE Kennzahlen vorab fertig für die Jev-Triage (Schicht 5):
  - Personendichte (Pers./m²) + Trend (/min)
  - Abflussgeschwindigkeit im Engpass vs. Zuflussgeschwindigkeit von hinten
  - Freie Restbreite für die Rettungsgasse (vs. 3,5 m Soll)
  - Staudauer (`blocked_duration_s`)
  - Datenalter (`data_age_s`, striktes Freshness-Gate `<= 3.0 s`)
  - Die 3 nächsten freien Einsatzkräfte inkl. Gehweg-Distanz & ETA
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from augustus.contracts import SpatialFrame
from augustus.sim.crowd_sim import DEFAULT_HOME_LAT, DEFAULT_HOME_LON, enu_to_gps

WALKING_DETOUR_FACTOR = 1.25
WALKING_SPEED_MPS = 1.6
MAX_FRESH_AGE_S = 3.0


@dataclass
class BottleneckZone:
    zone_id: str = "engpass_mitte"
    e_min: float = -2.6
    e_max: float = 2.6
    n_min: float = 15.0
    n_max: float = 22.5
    inflow_n_min: float = 9.0
    inflow_n_max: float = 15.0
    required_rescue_width_m: float = 3.5

    @property
    def width_m(self) -> float:
        return max(0.5, self.e_max - self.e_min)

    @property
    def length_m(self) -> float:
        return max(0.5, self.n_max - self.n_min)

    @property
    def area_m2(self) -> float:
        return self.width_m * self.length_m

    @property
    def center_enu(self) -> Tuple[float, float]:
        return (0.5 * (self.e_min + self.e_max), 0.5 * (self.n_min + self.n_max))

    def poly_enu(self) -> List[List[float]]:
        return [
            [self.e_min, self.n_min],
            [self.e_max, self.n_min],
            [self.e_max, self.n_max],
            [self.e_min, self.n_max],
        ]


@dataclass
class SecurityUnit:
    unit_id: str
    role: str
    e_m: float
    n_m: float
    status: str = "free"  # free | busy


class BottleneckMonitor:
    """Deterministischer Engpass-Analysator für Schicht 4 (vor Jev)."""

    def __init__(
        self,
        zone: Optional[BottleneckZone] = None,
        units: Optional[List[SecurityUnit]] = None,
        home_lat: float = DEFAULT_HOME_LAT,
        home_lon: float = DEFAULT_HOME_LON,
    ) -> None:
        self.zone = zone if zone is not None else BottleneckZone()
        self.units: List[SecurityUnit] = (
            list(units)
            if units is not None
            else [
                SecurityUnit("sec_1", "ordnungsdienst", -6.0, 12.5, "free"),
                SecurityUnit("sec_2", "ordnungsdienst", 7.5, 13.5, "free"),
                SecurityUnit("sec_3", "sanitaetsdienst", 0.5, 29.0, "free"),
            ]
        )
        self.home_lat = float(home_lat)
        self.home_lon = float(home_lon)
        self._density_hist: List[Tuple[float, float]] = []
        self._blocked_since: Optional[float] = None

    def reset(self) -> None:
        self._density_hist.clear()
        self._blocked_since = None

    def _estimate_free_width_m(self, e_positions: List[float]) -> float:
        """Schätzt die breiteste zusammenhängende freie Gasse (in Metern) quer durch den Engpass."""
        w = self.zone.width_m
        if not e_positions:
            return round(w, 2)
        bin_w = 0.5
        n_bins = max(2, int(math.ceil(w / bin_w)))
        occupied = [False] * n_bins
        for e in e_positions:
            idx = int(math.floor((e - self.zone.e_min) / bin_w))
            if 0 <= idx < n_bins:
                occupied[idx] = True
        max_free_run = 0
        cur_run = 0
        for occ in occupied:
            if not occ:
                cur_run += 1
                if cur_run > max_free_run:
                    max_free_run = cur_run
            else:
                cur_run = 0
        return round(min(w, max_free_run * bin_w), 2)

    def _nearest_free_units(self, target_e: float, target_n: float) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for u in self.units:
            if u.status != "free":
                continue
            euclid = math.hypot(u.e_m - target_e, u.n_m - target_n)
            walk_m = round(euclid * WALKING_DETOUR_FACTOR, 1)
            eta_s = round(walk_m / WALKING_SPEED_MPS, 1)
            out.append({
                "id": u.unit_id,
                "role": u.role,
                "walking_dist_m": walk_m,
                "eta_s": eta_s,
                "enu_m": [round(u.e_m, 1), round(u.n_m, 1)],
            })
        out.sort(key=lambda x: x["walking_dist_m"])
        return out[:3]

    def measure(self, spatial: SpatialFrame, now_wall: Optional[float] = None) -> Dict[str, Any]:
        """Berechnet alle Engpass-Metriken als fertige Zahlen (inkl. Freshness-Check)."""
        t = now_wall if now_wall is not None else time.time()
        data_age_s = round(max(0.0, t - float(spatial.ts_wall)), 2)
        is_stale = data_age_s > MAX_FRESH_AGE_S

        z = self.zone
        in_bn_e: List[float] = []
        bn_speeds: List[float] = []
        inflow_speeds: List[float] = []

        for p in spatial.persons:
            if p.state == "coasting" and p.missed_s > 1.2:
                continue
            if z.e_min <= p.e_m <= z.e_max and z.n_min <= p.n_m <= z.n_max:
                in_bn_e.append(p.e_m)
                bn_speeds.append(math.hypot(p.vx_ms, p.vy_ms))
            elif (z.e_min - 2.0) <= p.e_m <= (z.e_max + 2.0) and z.inflow_n_min <= p.n_m < z.inflow_n_max:
                inflow_speeds.append(max(0.0, p.vy_ms))

        veh_in_corridor = False
        for v in spatial.vehicles:
            venu = v.get("enu_m") or [0.0, 0.0]
            if z.e_min <= float(venu[0]) <= z.e_max and (z.inflow_n_min <= float(venu[1]) <= z.n_max):
                veh_in_corridor = True

        count_bn = len(in_bn_e)
        density_pm2 = round(count_bn / z.area_m2, 2)
        outflow_mps = round(sum(bn_speeds) / len(bn_speeds), 2) if bn_speeds else 0.0
        inflow_mps = round(sum(inflow_speeds) / len(inflow_speeds), 2) if inflow_speeds else 0.0
        free_width_m = self._estimate_free_width_m(in_bn_e)

        # Dichte-Trend (/min) über die letzten 15 s
        self._density_hist.append((t, density_pm2))
        cutoff = t - 15.0
        self._density_hist = [(ht, hd) for ht, hd in self._density_hist if ht >= cutoff][-30:]
        if len(self._density_hist) >= 2:
            dt_h = max(1.0, self._density_hist[-1][0] - self._density_hist[0][0])
            density_trend = round(((density_pm2 - self._density_hist[0][1]) / dt_h) * 60.0, 2)
        else:
            density_trend = 0.0

        # Deterministische Blockade-Definition:
        # 1) Fahrzeug im Korridor ODER
        # 2) Rettungsgasse < 3.5 m bei mind. 5 Personen im Engpass ODER
        # 3) Hohe Dichte (>= 2.8 Pers./m²) bei stockendem Abfluss (< 0.45 m/s)
        corridor_blocked = bool(
            veh_in_corridor
            or (count_bn >= 5 and free_width_m < z.required_rescue_width_m)
            or (density_pm2 >= 2.8 and outflow_mps < 0.45)
        )
        if corridor_blocked and not is_stale:
            if self._blocked_since is None:
                self._blocked_since = t
            blocked_duration_s = round(max(0.0, t - self._blocked_since), 1)
        else:
            self._blocked_since = None
            blocked_duration_s = 0.0

        ce, cn = z.center_enu
        lat, lon = enu_to_gps(ce, cn, self.home_lat, self.home_lon)
        nearest_units = self._nearest_free_units(ce, cn)

        return {
            "zone_id": z.zone_id,
            "poly_enu": z.poly_enu(),
            "center_enu": [round(ce, 2), round(cn, 2)],
            "gps": [lat, lon],
            "data_age_s": data_age_s,
            "is_stale": is_stale,
            "persons_in_bottleneck": count_bn,
            "density_pm2": density_pm2,
            "density_trend_per_min": density_trend,
            "outflow_mps": outflow_mps,
            "inflow_mps": inflow_mps,
            "free_corridor_width_m": free_width_m,
            "required_rescue_width_m": z.required_rescue_width_m,
            "vehicle_in_corridor": veh_in_corridor,
            "corridor_blocked": corridor_blocked,
            "blocked_duration_s": blocked_duration_s,
            "nearest_free_units": nearest_units,
        }
