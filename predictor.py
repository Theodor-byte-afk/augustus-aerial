#!/usr/bin/env python3
"""
Phase 3.1 – Skill-Vorhersage & Überraschungs-Messung (`predictor.py`):
Berechnet vor jedem Skill eine explizite Erwartung (`Expectation`: Zielposition, Toleranz,
Akkuverbrauch, Dauer, erwarteter Kartengewinn) und vergleicht sie danach mit dem Ist-Zustand.
Nur bei hoher Überraschung (`>= 0.30`) oder leerem Missionsplan wird das LLM geweckt!
"""

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Set, Tuple


@dataclass
class Expectation:
    skill: str
    end_enu: Tuple[float, float, float]
    pos_tol_m: float
    battery_used_pct: float
    duration_s: float
    expected_labels: Set[str] = field(default_factory=set)
    map_gain_m2: float = 0.0
    start_battery_pct: float = 100.0
    start_area_m2: float = 0.0
    start_collisions: int = 0


def _cur_enu(world: Any, telem: Dict[str, Any]) -> Tuple[float, float, float]:
    if world is not None:
        with world.lock:
            return (float(world.drone_enu[0]), float(world.drone_enu[1]), float(world.drone_enu[2]))
    return (0.0, 0.0, float(telem.get("rel_alt_m") or 0.0))


def _cur_area(world: Any) -> float:
    if world is None:
        return 0.0
    with world.lock:
        return round(len(world._grid) * (world.GRID_RES_M ** 2), 1)


def _predict_default(name: str, params: Dict[str, Any], world: Any, telem: Dict[str, Any]) -> Expectation:
    e, n, u = _cur_enu(world, telem)
    wind = float(telem.get("wind_mps") or 0.0)
    return Expectation(
        skill=name,
        end_enu=(e, n, u),
        pos_tol_m=round(3.0 + wind * 0.6, 1),
        battery_used_pct=2.5,
        duration_s=20.0,
        map_gain_m2=0.0,
        start_battery_pct=float(telem.get("battery_pct") or 100.0),
        start_area_m2=_cur_area(world),
        start_collisions=int(telem.get("airsim_collision_count") or 0),
    )


def _predict_explore(name: str, params: Dict[str, Any], world: Any, telem: Dict[str, Any]) -> Expectation:
    e, n, u = _cur_enu(world, telem)
    wps = int(params.get("max_waypoints", 3))
    alt = float(params.get("alt_m", 18.0))
    wind = float(telem.get("wind_mps") or 0.0)
    est_dist = wps * 12.0
    est_dur = wps * 14.0 + 6.0
    est_bat = round(est_dur * 0.08 + est_dist * 0.03, 2)
    return Expectation(
        skill=name,
        end_enu=(e, n, alt),
        pos_tol_m=round(18.0 + wps * 6.0 + wind * 1.2, 1),
        battery_used_pct=est_bat,
        duration_s=est_dur,
        map_gain_m2=round(wps * 65.0, 1),
        start_battery_pct=float(telem.get("battery_pct") or 100.0),
        start_area_m2=_cur_area(world),
        start_collisions=int(telem.get("airsim_collision_count") or 0),
    )


def _predict_panorama(name: str, params: Dict[str, Any], world: Any, telem: Dict[str, Any]) -> Expectation:
    e, n, u = _cur_enu(world, telem)
    turns = int(params.get("turns", 6))
    alt = float(params.get("cruise_alt_m", max(u, 4.5)))
    wind = float(telem.get("wind_mps") or 0.0)
    dur = turns * 3.0 + 4.0
    return Expectation(
        skill=name,
        end_enu=(e, n, alt),
        pos_tol_m=round(3.0 + wind * 0.8, 1),
        battery_used_pct=round(dur * 0.08, 2),
        duration_s=dur,
        map_gain_m2=80.0,
        start_battery_pct=float(telem.get("battery_pct") or 100.0),
        start_area_m2=_cur_area(world),
        start_collisions=int(telem.get("airsim_collision_count") or 0),
    )


def _predict_patrol(name: str, params: Dict[str, Any], world: Any, telem: Dict[str, Any]) -> Expectation:
    e, n, u = _cur_enu(world, telem)
    steps = int(params.get("steps", 5))
    alt = float(params.get("alt_m", max(u, 4.0)))
    hdg = math.radians(float(telem.get("heading_deg") or 0.0))
    step_m = 0.8 if telem.get("sim_realism", True) else 3.6
    dist = steps * step_m
    dur = steps * 2.6 + 3.0
    wind = float(telem.get("wind_mps") or 0.0)
    return Expectation(
        skill=name,
        end_enu=(round(e + dist * math.sin(hdg), 1), round(n + dist * math.cos(hdg), 1), alt),
        pos_tol_m=round(max(4.0, dist * 0.45) + wind * 0.8, 1),
        battery_used_pct=round(dur * 0.08 + dist * 0.03, 2),
        duration_s=dur,
        expected_labels={str(params["target_label"])} if params.get("target_label") else set(),
        map_gain_m2=35.0,
        start_battery_pct=float(telem.get("battery_pct") or 100.0),
        start_area_m2=_cur_area(world),
        start_collisions=int(telem.get("airsim_collision_count") or 0),
    )


def _predict_fly_over(name: str, params: Dict[str, Any], world: Any, telem: Dict[str, Any]) -> Expectation:
    e, n, _ = _cur_enu(world, telem)
    fwd = float(params.get("forward_m", 14.0)) or 14.0
    hdg = math.radians(float(telem.get("heading_deg") or 0.0))
    land = bool(params.get("land", True))
    end_z = 0.0 if land else float(params.get("over_alt_m", 28.0))
    dur = 32.0 if land else 18.0
    wind = float(telem.get("wind_mps") or 0.0)
    return Expectation(
        skill=name,
        end_enu=(round(e + fwd * math.sin(hdg), 1), round(n + fwd * math.cos(hdg), 1), end_z),
        pos_tol_m=round(8.0 + wind * 1.0, 1),
        battery_used_pct=round(dur * 0.08 + fwd * 0.03, 2),
        duration_s=dur,
        start_battery_pct=float(telem.get("battery_pct") or 100.0),
        start_area_m2=_cur_area(world),
        start_collisions=int(telem.get("airsim_collision_count") or 0),
    )


PREDICTORS: Dict[str, Callable[[str, Dict[str, Any], Any, Dict[str, Any]], Expectation]] = {
    "explore_unknown": _predict_explore,
    "panorama_scan": _predict_panorama,
    "patrol_corridor": _predict_patrol,
    "fly_over_and_land": _predict_fly_over,
}


class SkillPredictor:
    """Erstellt Erwartungen je Skill (kalibriert aus EpisodicMemory) und misst Überraschung 0..1."""

    def __init__(self, episodic_memory: Any = None) -> None:
        self.episodic_memory = episodic_memory

    def expect(self, skill: str, params: Dict[str, Any], world: Any, telem: Dict[str, Any]) -> Expectation:
        fn = PREDICTORS.get(str(skill).lower(), _predict_default)
        exp = fn(str(skill), dict(params or {}), world, telem)
        # Phase 4.1 Kalibrierung: gleitenden Mittelwert aus EpisodicMemory einbeziehen
        if self.episodic_memory is not None:
            try:
                st = self.episodic_memory.skill_stats(skill)
                if st.get("runs", 0) >= 3 and st.get("avg_battery_used", 0.0) > 0.1:
                    exp.battery_used_pct = round(0.5 * exp.battery_used_pct + 0.5 * float(st["avg_battery_used"]), 2)
                    exp.duration_s = round(0.5 * exp.duration_s + 0.5 * float(st.get("avg_duration_s", exp.duration_s)), 1)
            except Exception:
                pass
        return exp

    def surprise(
        self, exp: Expectation, result: Dict[str, Any], telem_end: Dict[str, Any], world: Any
    ) -> Tuple[float, str]:
        score = 0.0
        reasons = []

        if not result.get("ok"):
            score += 0.55
            reasons.append(f"Skill fehlgeschlagen ({str(result.get('summary', ''))[:60]})")

        new_cols = int(telem_end.get("airsim_collision_count") or 0) - exp.start_collisions
        if new_cols > 0 or telem_end.get("airsim_collided"):
            score += 0.65
            reasons.append(f"{max(1, new_cols)} Kollision(en)")

        end_e, end_n, end_u = _cur_enu(world, telem_end)
        pos_err = math.hypot(end_e - exp.end_enu[0], end_n - exp.end_enu[1])
        if pos_err > exp.pos_tol_m:
            excess = min(1.0, (pos_err - exp.pos_tol_m) / max(3.0, exp.pos_tol_m))
            score += 0.35 * excess
            reasons.append(f"Position {pos_err:.1f}m abweichend (Toleranz {exp.pos_tol_m:.1f}m)")

        bat_end = float(telem_end.get("battery_pct") if telem_end.get("battery_pct") is not None else exp.start_battery_pct)
        bat_used = max(0.0, exp.start_battery_pct - bat_end)
        if bat_used > exp.battery_used_pct + 2.5:
            score += min(0.35, (bat_used - exp.battery_used_pct) / 10.0)
            reasons.append(f"Akku {bat_used:.1f}% statt {exp.battery_used_pct:.1f}% verbraucht")

        if exp.map_gain_m2 > 20.0 and world is not None:
            gain = max(0.0, _cur_area(world) - exp.start_area_m2)
            if gain < exp.map_gain_m2 * 0.25:
                score += 0.20
                reasons.append(f"Kartengewinn gering (+{gain:.0f}m² vs. erwartet {exp.map_gain_m2:.0f}m²)")

        final_score = round(max(0.0, min(1.0, score)), 3)
        reason_txt = "; ".join(reasons) if reasons else "Im erwarteten Rahmen"
        return final_score, reason_txt
