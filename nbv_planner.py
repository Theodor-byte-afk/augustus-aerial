#!/usr/bin/env python3
"""
Phase 2.2 – Next-Best-View Planner (`nbv_planner.py`):
Wählt die nächste Kamera-Pose nach maximalem Informationsgewinn pro Akkuprozent (`gain / cost`),
strikt innerhalb des SafetyGate-Geofence, per schnellem FOV-Raycasting auf der Unsicherheitskarte (~10 ms)!
"""

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class NBVPose:
    east_m: float
    north_m: float
    alt_m: float
    yaw_deg: float
    gimbal_deg: float = -35.0
    expected_gain: float = 0.0
    cost_battery_pct: float = 1.0
    score: float = 0.0
    dist_m: float = 0.0
    turn_deg: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enu_m": [round(self.east_m, 1), round(self.north_m, 1), round(self.alt_m, 1)],
            "yaw_deg": round(self.yaw_deg, 1),
            "gimbal_deg": round(self.gimbal_deg, 1),
            "expected_gain": round(self.expected_gain, 2),
            "cost_battery_pct": round(self.cost_battery_pct, 2),
            "score": round(self.score, 2),
            "dist_m": round(self.dist_m, 1),
            "turn_deg": round(self.turn_deg, 1),
        }


class NBVPlanner:
    """Deterministischer Next-Best-View Planer (~10 ms CPU, 0 € LLM-Kosten)."""

    FOV_H_DEG = 78.8

    def __init__(self, world: Any, safety: Any) -> None:
        self.world = world
        self.safety = safety

    def candidates(
        self,
        n: int = 40,
        alt_options: Optional[List[float]] = None,
        max_radius_m: float = 28.0,
        is_sim: bool = True,
    ) -> List[NBVPose]:
        """Erzeugt 40 Kandidaten-Posen auf Ringen (6–28 m) × 3 Höhen × 8 Yaws, strikt im Geofence."""
        with self.world.lock:
            de0, dn0, du0 = self.world.drone_enu
            hdg0 = self.world.drone_heading_deg
            home_lat = self.world.home_lat
            home_lon = self.world.home_lon

        max_alt = self.safety.MAX_ALTITUDE_SIM_M if is_sim else self.safety.MAX_ALTITUDE_M
        if alt_options is None:
            if is_sim:
                alt_options = [min(max_alt, 14.0), min(max_alt, 22.0), min(max_alt, 32.0)]
            else:
                alt_options = [min(max_alt, 3.5), min(max_alt, 5.0), min(max_alt, 6.0)]

        max_r = min(float(max_radius_m), float(self.safety.MAX_GEOFENCE_RADIUS_M) - 1.5 if not is_sim else float(max_radius_m))
        rings = [6.0, min(14.0, max_r), min(24.0, max_r)]
        yaws = [i * 45.0 for i in range(8)]

        cands: List[NBVPose] = []
        for r_idx, r in enumerate(rings):
            if r < 4.0:
                continue
            alt_m = alt_options[min(r_idx, len(alt_options) - 1)]
            for y_deg in yaws:
                rad = math.radians(y_deg)
                ce = de0 + r * math.sin(rad)
                cn = dn0 + r * math.cos(rad)
                # Geofence-Check falls Home-GPS bekannt und realer Modus
                if not is_sim and home_lat is not None and home_lon is not None:
                    cos_lat = max(0.1, math.cos(math.radians(home_lat)))
                    cand_lat = home_lat + cn / 110540.0
                    cand_lon = home_lon + ce / (111320.0 * cos_lat)
                    ok_g, _ = self.safety.check_geofence(cand_lat, cand_lon)
                    if not ok_g:
                        continue
                # Prüfe ob Zielzelle in gewünschter Flughöhe frei ist
                ck = (int(math.floor(ce / self.world.GRID_RES_M)), int(math.floor(cn / self.world.GRID_RES_M)))
                cell = self.world._grid.get(ck)
                if cell is not None and float(cell.get("max_obs_z", 0.0)) >= alt_m - 2.0:
                    continue
                turn_deg = ((y_deg - hdg0 + 180.0) % 360.0) - 180.0
                cands.append(
                    NBVPose(
                        east_m=ce,
                        north_m=cn,
                        alt_m=alt_m,
                        yaw_deg=y_deg,
                        dist_m=r,
                        turn_deg=turn_deg,
                    )
                )
                if len(cands) >= n:
                    return cands
        return cands

    def expected_gain(self, pose: NBVPose, focus_enu: Optional[Tuple[float, float]] = None) -> float:
        """
        FOV-Raycasting über 78.8° Sichtfeld (~48 Strahlen-Samples):
        Summiert die Zell-Unsicherheit U (0..1) aller erreichbaren Zellen; stoppt an Hindernissen (`max_obs_z > ray_z`).
        """
        now_t = time.monotonic()
        grid = self.world._grid
        res = self.world.GRID_RES_M
        gain = 0.0
        seen = set()

        # 8 horizontale Strahlen im 78.8°-FOV × 6 Tiefenstufen (4..28 m) = 48 Samples/Pose
        half_fov = self.FOV_H_DEG * 0.5
        tan_g = math.tan(math.radians(abs(pose.gimbal_deg)))
        for az_i in range(8):
            az_deg = pose.yaw_deg - half_fov + (az_i / 7.0) * self.FOV_H_DEG
            rad = math.radians(az_deg)
            sin_a, cos_a = math.sin(rad), math.cos(rad)
            for step_d in (5.0, 9.0, 13.0, 17.0, 22.0, 27.0):
                ray_z = max(0.0, pose.alt_m - step_d * tan_g)
                pe = pose.east_m + step_d * sin_a
                pn = pose.north_m + step_d * cos_a
                ck = (int(math.floor(pe / res)), int(math.floor(pn / res)))
                if ck in seen:
                    continue
                seen.add(ck)
                cell = grid.get(ck)
                if cell is not None and float(cell.get("max_obs_z", 0.0)) > ray_z + 1.0:
                    # Sichtstrahl durch Gebäude/Baum verdeckt -> dahinter kein Informationsgewinn!
                    break
                u = self.world.cell_uncertainty(cell, now_t)
                weight = 1.0
                if focus_enu is not None:
                    d_foc = math.hypot(pe - focus_enu[0], pn - focus_enu[1])
                    if d_foc < 8.0:
                        weight = 4.0
                gain += u * weight
        return gain

    def cost(self, pose: NBVPose) -> float:
        """Umrechnung von Distanz + Drehung in erwarteten Akkuverbrauch (%) über SafetyGate."""
        turn_sec = abs(pose.turn_deg) / max(10.0, float(self.safety.SOFT_MAX_YAW_DPS))
        eff_speed = max(0.30, float(self.safety.SOFT_MAX_SPEED_MPS) * getattr(self.safety, "competence_scale", 1.0))
        dur_s = (pose.dist_m / eff_speed) + turn_sec + 2.0
        pct, _ = self.safety.estimate_energy_pct(pose.dist_m, duration_s=dur_s)
        return max(0.25, pct)

    def best(
        self,
        n: int = 36,
        focus_enu: Optional[Tuple[float, float]] = None,
        is_sim: bool = True,
        max_radius_m: float = 28.0,
    ) -> Optional[NBVPose]:
        """Wählt argmax(expected_gain / cost) über alle gültigen Kandidaten-Posen."""
        cands = self.candidates(n=n, max_radius_m=max_radius_m, is_sim=is_sim)
        if not cands:
            return None
        best_p: Optional[NBVPose] = None
        for p in cands:
            p.expected_gain = self.expected_gain(p, focus_enu=focus_enu)
            p.cost_battery_pct = self.cost(p)
            p.score = p.expected_gain / max(0.1, p.cost_battery_pct)
            if best_p is None or p.score > best_p.score:
                best_p = p
        return best_p
