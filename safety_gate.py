#!/usr/bin/env python3
"""
Layer 0 – Unveränderliches Sicherheitsnetz (safety_gate.py).
Prüft deterministisch jeden Flugbefehl vor MAVLink-Ausgabe:
- DESK_MODE-Sperre
- Mindestakku (>= 25%)
- Maximalhöhe (6.0 m) & Geofence-Radius (15.0 m um Startpunkt)
- GPS-Fix-Pflicht bei echten Luftbewegungen (verhindert Indoor-ATTI-Abdriften)
- Boden-Sperre (kein move_forward/turn_by am Boden unter 0.5 m)
- Harte Soft-Geschwindigkeitsklemmen (max 0.35 m/s, max 15 deg/s)
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class FlightLimits:
    """HN8/H10: Unveränderliches Flugprofil-Limit-Objekt für atomare Profilwechsel ohne Race-Condition."""
    name: str
    max_altitude_m: float
    max_altitude_hard_m: float
    max_geofence_m: float
    max_speed_mps: float
    max_vert_mps: float
    max_step_m: float
    max_yaw_dps: float


class SafetyGate:
    MIN_BATTERY_PCT = 25
    MIN_SKILL_BATTERY_RESERVE_PCT = 35  # Harter Akku-Reserve-Puffer nach geplantem Flächen-Skill + Rückflug
    EST_BATTERY_PCT_PER_SEC = 0.08      # Schweben: 0.08 %/s (~4.8 %/Min., ~20 Min. Mavic Pro Flugzeit)
    EST_BATTERY_PCT_PER_METER = 0.03    # Vorwärtsflug-Zusatz: +0.03 %/m
    MAX_ALTITUDE_SIM_M = 55.0  # In 3D-AirSim (AirSimNH & CityEnviron): bis 55 m für Hochhaus-/Dachanflüge!
    MIN_AIRBORNE_ALT_M = 0.5
    MIN_DESCENT_ULTRASONIC_M = 1.50     # Ultraschall-Untergrenze bei aktivem Sinkflug (nicht für Landung!)
    NO_DEPTH_MAX_SPEED_MPS = 0.50       # Bei fehlender frischer Tiefe (Stereo & KI > 0.3s) Tempo hart auf 0.5 m/s deckeln!
    SOFT_MAX_TURN_DEG = 35.0
    MIN_FORWARD_OBSTACLE_M = 2.2  # Automatische Depth-Anything-V2 / AirSim Hindernisbremse!

    # Umschaltbare Real-Flugprofile für die echte DJI Mavic Pro (unveränderliche FlightLimits!):
    FLIGHT_PROFILES: Dict[str, FlightLimits] = {
        "garden_safe": FlightLimits(
            name="garden_safe",
            max_altitude_m=6.0,
            max_altitude_hard_m=7.2,
            max_geofence_m=15.0,
            max_speed_mps=0.35,
            max_vert_mps=0.25,
            max_step_m=0.8,
            max_yaw_dps=15.0,
        ),
        "outdoor_free": FlightLimits(
            name="outdoor_free",
            max_altitude_m=25.0,
            max_altitude_hard_m=27.5,
            max_geofence_m=80.0,
            max_speed_mps=2.0,
            max_vert_mps=1.0,
            max_step_m=2.5,
            max_yaw_dps=25.0,
        ),
    }

    def __init__(self, flight_profile: str = "garden_safe") -> None:
        self.home_lat: Optional[float] = None
        self.home_lon: Optional[float] = None
        self.require_gps_for_air_moves: bool = True
        self.limits: FlightLimits = self.FLIGHT_PROFILES["garden_safe"]
        self.competence_scale: float = 1.0  # Darf Grenzen NUR verschärfen (0.25..1.0), niemals lockern!
        self.brake_margin_scale: float = 1.0  # >= 1.0 (z.B. 1.5 bei schwacher Tiefenkalibrierung)
        self.brake_events_count: int = 0
        self.set_flight_profile(flight_profile)

    # Atomare Read-Only-Properties (100% kompatibel zu bestehendem Code, niemals gemischte Grenzen!)
    @property
    def flight_profile(self) -> str:
        return self.limits.name

    @property
    def MAX_ALTITUDE_M(self) -> float:
        return self.limits.max_altitude_m

    @property
    def MAX_ALTITUDE_HARD_M(self) -> float:
        return self.limits.max_altitude_hard_m

    @property
    def MAX_GEOFENCE_RADIUS_M(self) -> float:
        return self.limits.max_geofence_m

    @property
    def SOFT_MAX_SPEED_MPS(self) -> float:
        return self.limits.max_speed_mps

    @property
    def SOFT_MAX_VERT_MPS(self) -> float:
        return self.limits.max_vert_mps

    @property
    def SOFT_MAX_STEP_M(self) -> float:
        return self.limits.max_step_m

    @property
    def SOFT_MAX_YAW_DPS(self) -> float:
        return self.limits.max_yaw_dps

    def apply_competence(self, speed_scale: float = 1.0, brake_scale: float = 1.0) -> None:
        """Kompetenz-Monitor (Phase 2.4): darf Grenzen ausschließlich verschärfen, niemals lockern."""
        self.competence_scale = max(0.25, min(1.0, float(speed_scale)))
        self.brake_margin_scale = max(1.0, min(2.5, float(brake_scale)))

    def set_flight_profile(self, name: str) -> str:
        key = str(name or "garden_safe").strip().lower()
        if key not in self.FLIGHT_PROFILES:
            key = "garden_safe"
        # Atomarer Zeiger-Tausch -> laufende 20-Hz-Schleifen sehen niemals halb-gewechselte Limits!
        self.limits = self.FLIGHT_PROFILES[key]
        return key

    def max_altitude_for(self, telem: Dict[str, Any]) -> float:
        """FIX-2: Gültige Maximalhöhe. Profilgrenze überall – nur CityEnviron (Hochhausdächer) darf bis MAX_ALTITUDE_SIM_M."""
        if telem.get("airsim_connected") and "city" in str(telem.get("sim_level") or "").lower():
            return self.MAX_ALTITUDE_SIM_M
        return self.limits.max_altitude_m

    def check_altitude_change(
        self,
        telem: Dict[str, Any],
        desk_mode: bool,
        flight_commands_enabled: bool,
        target_alt_m: float,
    ) -> Tuple[bool, float, str]:
        """FIX-2: SafetyGate für set_altitude (Sim & echt gleich). Sinken bleibt immer erlaubt, Steigen nur mit Akku."""
        if desk_mode:
            return False, 0.0, "BLOCKIERT: DESK_MODE ist aktiv (nur Gimbal, Tracking & Foto)."
        if not flight_commands_enabled:
            return False, 0.0, "BLOCKIERT: PC-Safety-Gate ist GESPERRT."
        cur = float(telem.get("rel_alt_m") or 0.0)
        if not telem.get("armed") or cur < self.MIN_AIRBORNE_ALT_M:
            return False, 0.0, "SAFETY_GATE BLOCKIERT: Drohne ist am Boden – set_altitude startet nicht, erst 'takeoff'."
        max_alt = self.max_altitude_for(telem)
        alt = max(1.5, min(max_alt, float(target_alt_m)))
        bat = telem.get("battery_pct")
        if alt > cur + 0.25 and bat is not None and bat < self.MIN_BATTERY_PCT:
            return False, 0.0, f"BLOCKIERT: Akku zu niedrig zum Steigen ({bat}%). Nur Sinken/Landen erlaubt."
        note = "" if abs(alt - float(target_alt_m)) < 0.05 else f" (auf Profilgrenze {max_alt:.0f} m begrenzt)"
        return True, alt, "OK" + note

    def get_profile_info(self) -> Dict[str, Any]:
        lim = self.limits
        return {
            "flight_profile": lim.name,
            "max_altitude_m": lim.max_altitude_m,
            "max_geofence_m": lim.max_geofence_m,
            "max_speed_mps": lim.max_speed_mps,
            "max_vert_mps": lim.max_vert_mps,
            "max_step_m": lim.max_step_m,
        }

    @staticmethod
    def has_valid_gps(lat: Optional[float], lon: Optional[float]) -> bool:
        if lat is None or lon is None:
            return False
        if math.isnan(lat) or math.isnan(lon):
            return False
        return abs(lat) > 0.001 or abs(lon) > 0.001

    @staticmethod
    def distance_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        r = 6371000.0
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp = math.radians(lat2 - lat1)
        dl = math.radians(lon2 - lon1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))

    def set_home(self, lat: Optional[float], lon: Optional[float]) -> bool:
        """Setzt den Geofence-Heimpunkt explizit (z.B. aus MAVLink HOME_POSITION)."""
        if self.has_valid_gps(lat, lon):
            self.home_lat = float(lat)
            self.home_lon = float(lon)
            return True
        return False

    def update_home_if_needed(self, lat: Optional[float], lon: Optional[float]) -> None:
        if self.home_lat is None and self.has_valid_gps(lat, lon):
            self.home_lat = float(lat)
            self.home_lon = float(lon)

    def get_min_forward_obstacle_m(
        self, speed_mps: Optional[float] = None, step_m: Optional[float] = None
    ) -> float:
        """
        Exakte Bremsweg-Formel (Phase 0.3):
        d_brake = v * t_lat (0.4s) + v^2 / (2 * a) (a=2.0 m/s^2) + d_margin (1.5m),
        skaliert mit competence.brake_margin_scale (>= 1.0) und mind. step_m + 0.8m.
        """
        v = abs(float(speed_mps)) if speed_mps is not None else float(self.SOFT_MAX_SPEED_MPS)
        t_lat = 0.4
        a_brake = 2.0
        d_margin = 1.5 * self.brake_margin_scale
        d_brake = v * t_lat + (v * v) / (2.0 * a_brake) + d_margin
        if step_m is not None:
            d_brake = max(d_brake, abs(float(step_m)) + 0.8)
        return round(max(float(self.MIN_FORWARD_OBSTACLE_M), d_brake), 2)

    def check_geofence(self, lat: Optional[float], lon: Optional[float]) -> Tuple[bool, str]:
        # FAIL-CLOSED: Ohne gesetzten Heimpunkt darf KEINE horizontale Bewegung freigegeben werden!
        if self.home_lat is None or self.home_lon is None:
            return (
                False,
                "SAFETY_GATE BLOCKIERT (NO_HOME): Kein Heimpunkt (Home-GPS) gesetzt — horizontale Bewegung gesperrt!",
            )
        if not self.has_valid_gps(lat, lon):
            return (
                False,
                "SAFETY_GATE BLOCKIERT (NO_HOME): Kein gültiger GPS-Fix für Geofence-Prüfung!",
            )
        dist = self.distance_meters(self.home_lat, self.home_lon, float(lat), float(lon))
        if dist > self.MAX_GEOFENCE_RADIUS_M:
            return (
                False,
                f"SAFETY_GATE BLOCKIERT: Geofence überschritten ({dist:.1f}m > {self.MAX_GEOFENCE_RADIUS_M:.0f}m).",
            )
        return True, "OK"

    def check_takeoff(
        self,
        telem: Dict[str, Any],
        desk_mode: bool,
        flight_commands_enabled: bool,
        altitude_m: float,
    ) -> Tuple[bool, float, str]:
        if desk_mode:
            return False, 0.0, "BLOCKIERT: DESK_MODE ist aktiv (nur Gimbal, Tracking & Foto)."
        if not flight_commands_enabled:
            return False, 0.0, "BLOCKIERT: PC-Safety-Gate ist GESPERRT."

        bat = telem.get("battery_pct")
        if bat is not None and bat < self.MIN_BATTERY_PCT:
            return False, 0.0, f"BLOCKIERT: Akku zu niedrig ({bat}% < {self.MIN_BATTERY_PCT}%)."

        max_alt = self.MAX_ALTITUDE_SIM_M if telem.get("airsim_connected") else self.MAX_ALTITUDE_M
        alt = max(1.2, min(max_alt, float(altitude_m)))
        self.update_home_if_needed(telem.get("lat"), telem.get("lon"))
        return True, alt, "OK"

    def check_air_motion(
        self,
        telem: Dict[str, Any],
        desk_mode: bool,
        flight_commands_enabled: bool,
        moving_forward: bool = False,
        speed_mps: Optional[float] = None,
        step_m: Optional[float] = None,
    ) -> Tuple[bool, str]:
        if desk_mode:
            return False, "BLOCKIERT: DESK_MODE ist aktiv (nur Gimbal, Tracking & Foto)."
        if not flight_commands_enabled:
            return False, "BLOCKIERT: PC-Safety-Gate ist GESPERRT."

        bat = telem.get("battery_pct")
        if bat is not None and bat < self.MIN_BATTERY_PCT:
            return False, f"BLOCKIERT: Akku zu niedrig ({bat}%)."

        connected = bool(telem.get("connected"))
        if connected:
            alt = float(telem.get("rel_alt_m") or 0.0)
            if alt < self.MIN_AIRBORNE_ALT_M:
                return (
                    False,
                    f"SAFETY_GATE BLOCKIERT: Drohne ist am Boden (Höhe {alt:.2f}m < {self.MIN_AIRBORNE_ALT_M}m). Erst starten!",
                )
            hard_max = (
                self.MAX_ALTITUDE_SIM_M + 1.5
                if telem.get("airsim_connected")
                else self.MAX_ALTITUDE_HARD_M
            )
            if alt > hard_max:
                return (
                    False,
                    f"SAFETY_GATE BLOCKIERT: Maximalhöhe erreicht ({alt:.1f}m > {hard_max:.1f}m). Nutze set_altitude zum Sinken!",
                )
            if self.require_gps_for_air_moves and not self.has_valid_gps(
                telem.get("lat"), telem.get("lon")
            ):
                return (
                    False,
                    "SAFETY_GATE BLOCKIERT: Kein GPS-Fix (Indoor/ATTI-Drift-Schutz). Nutze draußen mit GPS oder den Simulator!",
                )
            # Heimpunkt spätestens beim ersten gültigen GPS-Fix verankern (falls Start ohne GPS erfolgte!)
            self.update_home_if_needed(telem.get("lat"), telem.get("lon"))
            ok_geo, msg_geo = self.check_geofence(telem.get("lat"), telem.get("lon"))
            if not ok_geo:
                return False, msg_geo
            if moving_forward:
                front_d = telem.get("front_dist_m")
                min_obs = self.get_min_forward_obstacle_m(speed_mps=speed_mps, step_m=step_m)
                if front_d is not None and float(front_d) < min_obs:
                    return (
                        False,
                        f"SAFETY_GATE HINDERNISBREMSE: Hindernis voraus ({float(front_d):.2f}m < {min_obs:.2f}m). Erst drehen oder rückwärts!",
                    )

        return True, "OK"

    def check_live_motion_tick(
        self,
        telem: Dict[str, Any],
        desk_mode: bool,
        flight_commands_enabled: bool,
        forward_mps: float = 0.0,
        right_mps: float = 0.0,
        up_mps: float = 0.0,
        radar_8: Optional[Any] = None,
    ) -> Tuple[bool, str]:
        """20-Hz-Echtzeit-Sicherheitsprüfung innerhalb laufender Bewegungs- & Höhen-Schleifen (alle 50 ms)."""
        if desk_mode:
            return False, "NOT-HOVER: DESK_MODE während Flugbewegung aktiviert!"
        if not flight_commands_enabled:
            return False, "NOT-HOVER: PC-Safety-Gate während Flugbewegung gesperrt!"
        if not telem.get("connected"):
            return True, "OK"

        alt = float(telem.get("rel_alt_m") or 0.0)
        hard_max = (
            self.MAX_ALTITUDE_SIM_M + 1.5
            if telem.get("airsim_connected")
            else self.MAX_ALTITUDE_HARD_M
        )
        if up_mps > 0.0 and alt >= hard_max:
            self.brake_events_count += 1
            return False, f"NOT-HOVER: Harte Maximalhöhe erreicht ({alt:.2f}m >= {hard_max:.1f}m)!"

        if up_mps < 0.0:
            ultra = telem.get("downward_ultrasonic_m")
            if ultra is not None and float(ultra) < self.MIN_DESCENT_ULTRASONIC_M:
                self.brake_events_count += 1
                return False, f"NOT-HOVER: Boden/Hindernis unter Drohne ({float(ultra):.2f}m < {self.MIN_DESCENT_ULTRASONIC_M}m)!"

        if self.require_gps_for_air_moves:
            ok_geo, msg_geo = self.check_geofence(telem.get("lat"), telem.get("lon"))
            if not ok_geo:
                self.brake_events_count += 1
                return False, f"NOT-HOVER: {msg_geo}"

        if forward_mps > 0.0:
            front_d = telem.get("front_dist_m")
            live_min = self.get_min_forward_obstacle_m(speed_mps=forward_mps)
            if front_d is not None and float(front_d) < live_min:
                self.brake_events_count += 1
                return False, f"NOT-HOVER HINDERNISBREMSE (20Hz): Hindernis voraus bei {float(front_d):.2f}m < {live_min:.2f}m!"

        # Seitliche & rückwärtige Prüfung über world_model.radar_8 nach derselben Bremsweg-Formel!
        if radar_8 and (forward_mps < -0.05 or abs(right_mps) > 0.05):
            hdg = float(telem.get("heading_deg") or 0.0)
            rel_dir_deg = math.degrees(math.atan2(right_mps, forward_mps))
            world_dir = (hdg + rel_dir_deg + 360.0) % 360.0
            sec_idx = int(((world_dir % 360.0) + 22.5) // 45.0) % 8
            if 0 <= sec_idx < len(radar_8):
                sec = radar_8[sec_idx]
                sec_d = float(sec.get("dist_m", 40.0))
                dir_speed = math.hypot(forward_mps, right_mps)
                live_min = self.get_min_forward_obstacle_m(speed_mps=dir_speed)
                if sec_d < live_min:
                    self.brake_events_count += 1
                    return False, f"NOT-HOVER SEITEN-/RÜCKBREMSE (20Hz): Sektor {sec.get('sector')} bei {sec_d:.2f}m < {live_min:.2f}m!"

        return True, "OK"

    def estimate_energy_pct(self, distance_m: float, duration_s: Optional[float] = None) -> Tuple[float, float]:
        """Zeit- & streckenbasiertes Energie-Modell (0.08 %/s Schweben + 0.03 %/m Vorwärtsflug)."""
        eff_speed = max(0.25, float(self.SOFT_MAX_SPEED_MPS) * self.competence_scale)
        dur = float(duration_s) if duration_s is not None else (float(distance_m) / eff_speed + 15.0)
        drop = dur * self.EST_BATTERY_PCT_PER_SEC + float(distance_m) * self.EST_BATTERY_PCT_PER_METER
        return round(drop, 2), round(dur, 1)

    def check_skill_energy(
        self,
        telem: Dict[str, Any],
        planned_distance_m: float,
        return_home_m: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Prüft Strecke + echte Rückweg-Distanz zum Heimpunkt + Flugzeit gegen Akku-Reserve (35%)."""
        bat = telem.get("battery_pct")
        if bat is None:
            return True, "OK"
        # Echten Rückweg zum Heimpunkt berechnen statt fest 20 m!
        if return_home_m is None:
            if self.home_lat is not None and self.has_valid_gps(telem.get("lat"), telem.get("lon")):
                return_home_m = max(10.0, self.distance_meters(self.home_lat, self.home_lon, float(telem["lat"]), float(telem["lon"])) + float(planned_distance_m) * 0.35)
            else:
                return_home_m = 20.0
        total_m = max(0.0, float(planned_distance_m)) + max(0.0, float(return_home_m))
        est_drop_pct, est_sec = self.estimate_energy_pct(total_m)
        est_minutes = est_sec / 60.0
        projected_end_pct = round(float(bat) - est_drop_pct, 1)
        if projected_end_pct < self.MIN_SKILL_BATTERY_RESERVE_PCT:
            return (
                False,
                (
                    f"SAFETY_GATE BLOCKIERT (Energie-Check): Geplante Strecke {planned_distance_m:.0f}m + "
                    f"Rückflug {return_home_m:.0f}m (~{est_minutes:.1f} Min.) "
                    f"verbraucht ca. {est_drop_pct:.1f}% Akku (Restprognose {projected_end_pct:.1f}% < Reserve {self.MIN_SKILL_BATTERY_RESERVE_PCT}%). "
                    f"Verkleinere das Suchgebiet oder lande!"
                ),
            )
        return True, f"Energie-Check OK ({total_m:.0f}m / ~{est_minutes:.1f} Min., Restprognose ~{projected_end_pct:.0f}%)"

    def clamp_velocity(
        self,
        forward_mps: float,
        right_mps: float,
        up_mps: float,
        yaw_dps: float,
        has_fresh_depth: bool = True,
    ) -> Tuple[float, float, float, float]:
        eff_max = float(self.SOFT_MAX_SPEED_MPS) * self.competence_scale
        if not has_fresh_depth:
            eff_max = min(eff_max, self.NO_DEPTH_MAX_SPEED_MPS)
        vx = max(-eff_max, min(eff_max, float(forward_mps)))
        vy = max(-eff_max, min(eff_max, float(right_mps)))
        vz_ned = -max(-self.SOFT_MAX_VERT_MPS, min(self.SOFT_MAX_VERT_MPS, float(up_mps)))
        yaw_clamped = max(-self.SOFT_MAX_YAW_DPS, min(self.SOFT_MAX_YAW_DPS, float(yaw_dps)))
        return vx, vy, vz_ned, yaw_clamped
