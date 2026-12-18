"""
Crowd Safety & Anonymous Density/Flow Analyzer (Research Module)
================================================================
Datenschutzfreundliche Luftbild-Analyse für Großveranstaltungen & Festivals:
- Keine Gesichtserkennung, keine Personen-Identifikation, keine Bildspeicherung im Normalbetrieb.
- Ground-Plane-Projektion (alt_m, gimbal_pitch, heading, FOV) -> reale Bodenkoordinaten (E, N) in Metern.
- 2 × 2 m Dichte- & Fluss-Raster als Zeitreihe inkl. definierter Event-Zonen & Geofence.
- Wissenschaftliche Frühwarnmetriken (ohne LLM-Latenz!):
  1. Lokale Dichte (Personen/m²) & Dichte-Trend (P/m²/min)
  2. Helbing Crowd Pressure (Dichte × Geschwindigkeits-Varianz)
  3. Gegenstrom (Counter-Flow) an Engstellen
  4. Plötzliches Rennen / Auseinanderlaufen (Scattering / Running)
  5. Anonyme Gruppen-Warnung außerhalb der Event-Geofence-Zone
- Live-JSON-Ausgabe: dataset/crowd_safety.json (1 Hz) + dataset/crowd_alerts.jsonl (Events).
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple


def _point_in_rect(e: float, n: float, bounds: Tuple[float, float, float, float]) -> bool:
    e_min, e_max, n_min, n_max = bounds
    return e_min <= e <= e_max and n_min <= n <= n_max


class CrowdSafetyAnalyzer:
    """
    Rechnet erkannte Personen (aus YOLO + WorldModel3D) rein lokal und anonym in ein
    2×2 m Bodenraster um, berechnet Helbing-Metriken & löst deterministische Frühwarnungen aus.
    """

    CELL_SIZE_M = 2.0
    CELL_AREA_M2 = 4.0
    FOV_H_DEG = 78.8
    FOV_V_DEG = 49.0

    # Schwellenwerte (kalibrierbar: reale Festival-Norm 2.5/4.0 P/m²; für 36-Agenten-AirSim-Test über cell_warn_p_m2)
    WARN_DENSITY_P_M2 = 0.75    # 3 Personen in einer 2×2 m Zelle (4 m²) -> Stau-Warnung im Sim-Szenario
    CRIT_DENSITY_P_M2 = 1.25    # 5+ Personen in einer 2×2 m Zelle -> kritische Verdichtung
    REAL_FESTIVAL_CRIT_P_M2 = 4.0
    RUNNING_SPEED_MPS = 2.5     # > 2.5 m/s = Rennen / Fluchtbewegung
    ALERT_COOLDOWN_S = 6.0
    SAVE_INTERVAL_S = 1.0

    def __init__(
        self,
        out_path: str = "dataset/crowd_safety.json",
        alerts_log_path: str = "dataset/crowd_alerts.jsonl",
        on_alert: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.lock = threading.RLock()
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.alerts_log_path = Path(alerts_log_path)
        self.on_alert = on_alert

        self.enabled: bool = False
        self._last_save_ts: float = 0.0
        self._last_update_ts: float = 0.0
        self._alert_cooldowns: Dict[str, float] = {}

        # Definierte Event-Zonen in ENU (E = AirSim y, N = AirSim x) rund um die AirSimNH-Hauptstraße
        self.zones: Dict[str, Dict[str, Any]] = {
            "event_geofence": {
                "name": "Event-Korridor (Geofence)",
                "bounds_enu": (-5.5, 3.2, 4.0, 42.0),  # (e_min, e_max, n_min, n_max)
                "kind": "geofence",
            },
            "bottleneck_gate": {
                "name": "Engstelle (Absperrgitter)",
                "bounds_enu": (-4.5, 2.5, 19.0, 27.0),
                "kind": "bottleneck",
            },
            "stage_front": {
                "name": "Bühnen-Vorplatz",
                "bounds_enu": (-5.0, 3.0, 27.0, 40.0),
                "kind": "stage",
            },
            "south_entry": {
                "name": "Süd-Zugang / Fluchtweg",
                "bounds_enu": (-5.0, 3.0, 5.0, 15.0),
                "kind": "exit",
            },
        }

        # Zeitreihe für Trend- & Vorlaufzeit-Berechnung (letzte 60 Sekunden)
        self._history: Deque[Dict[str, Any]] = deque(maxlen=90)
        self._recent_alerts: Deque[Dict[str, Any]] = deque(maxlen=30)
        self._latest_report: Dict[str, Any] = self._empty_report()

    def _empty_report(self) -> Dict[str, Any]:
        return {
            "schema": "mavic_crowd_safety_v1",
            "enabled": self.enabled,
            "privacy_mode": "anonymous_local_only_no_faces",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_ts": round(time.time(), 2),
            "total_detected_persons": 0,
            "inside_geofence_count": 0,
            "outside_geofence_count": 0,
            "max_density_p_m2": 0.0,
            "mean_density_p_m2": 0.0,
            "density_trend_p_m2_per_min": 0.0,
            "max_crowd_pressure": 0.0,
            "counter_flow_ratio": 0.0,
            "scattering_index": 0.0,
            "mean_speed_mps": 0.0,
            "risk_level": "NORMAL",
            "zones": {},
            "heatmap_cells_2m": [],
            "active_alerts": [],
            "recent_alerts": [],
            "files": {
                "status_json": str(self.out_path),
                "alerts_jsonl": str(self.alerts_log_path),
            },
        }

    def set_enabled(self, enabled: bool) -> None:
        with self.lock:
            self.enabled = bool(enabled)
            if not self.enabled:
                self._history.clear()
                self._latest_report = self._empty_report()

    def reset(self) -> None:
        with self.lock:
            self._history.clear()
            self._recent_alerts.clear()
            self._alert_cooldowns.clear()
            self._latest_report = self._empty_report()

    @classmethod
    def project_to_ground_plane_enu(
        cls,
        offset_x: float,
        offset_y: float,
        drone_enu: Tuple[float, float, float],
        heading_deg: float,
        gimbal_pitch_deg: float,
        person_height_m: float = 1.2,
    ) -> Optional[Tuple[float, float]]:
        """
        Flache-Boden-Projektion (Ground Plane Homography):
        Projiziert einen Kamerapunkt (offset_x, offset_y in [-1, +1]) über Höhe, Gimbal-Nickwinkel
        und FOV direkt auf die Bodenebene (z = person_height_m/2) -> exakte m²-Fläche ohne Tiefenrauschen!
        """
        h_cam = float(drone_enu[2]) - (person_height_m * 0.5)
        if h_cam <= 1.2 or gimbal_pitch_deg > -8.0:
            return None
        tan_h = math.tan(math.radians(cls.FOV_H_DEG / 2.0))
        tan_v = math.tan(math.radians(cls.FOV_V_DEG / 2.0))

        # Strahl im Kamera-Frame: z_c = +1 vorwärts, x_c = +rechts, y_c = +unten
        x_c = float(offset_x) * tan_h
        y_c = float(offset_y) * tan_v
        z_c = 1.0

        # Drehung um Gimbal-Pitch (theta < 0 schaut nach unten)
        theta = math.radians(gimbal_pitch_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        fwd = z_c * cos_t + y_c * sin_t
        up = z_c * sin_t - y_c * cos_t
        right = x_c

        if up >= -0.06:
            return None  # Strahl zeigt über den Horizont
        t_hit = -h_cam / up
        if t_hit <= 0.5 or t_hit > 95.0:
            return None

        fwd_m = fwd * t_hit
        right_m = right * t_hit

        psi = math.radians(heading_deg)
        sin_p, cos_p = math.sin(psi), math.cos(psi)
        e = float(drone_enu[0]) + fwd_m * sin_p + right_m * cos_p
        n = float(drone_enu[1]) + fwd_m * cos_p - right_m * sin_p
        return round(e, 2), round(n, 2)

    def update(
        self,
        yolo_objects: List[Dict[str, Any]],
        world_landmarks: List[Dict[str, Any]],
        drone_enu: Tuple[float, float, float],
        heading_deg: float,
        gimbal_pitch_deg: float,
        live_pointcloud: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Aktualisiert das anonyme 2×2 m Crowd-Dichte- & Fluss-Raster aus aktuellen Live-Erkennungen.
        Kombiniert frische WorldModel3D-Personen mit exakter Ground-Plane-Projektion der Live-Detections.
        """
        now_mono = time.monotonic()
        now_wall = time.time()

        # 1) Anonyme Personen-Punkte (E, N, ve, vn, speed) einsammeln
        persons: List[Dict[str, Any]] = []
        seen_ids = set()

        # Primär: Live-YOLO-Detections mit exakter Ground-Plane-Projektion (behebt Tiefenrauschen bei Gruppen!)
        lm_by_id = {int(lm["id"]): lm for lm in world_landmarks if "id" in lm}
        for o in yolo_objects:
            lbl = str(o.get("label") or "").lower()
            if lbl not in ("person", "head", "bicycle_motorcycle"):
                continue
            oid = int(o.get("id", -1))
            # Fahrrad + Person am selben Punkt nicht doppelt zählen (falls < 0.9 m entfernt)
            gp = None
            if o.get("offset_x") is not None and o.get("offset_y") is not None:
                gp = self.project_to_ground_plane_enu(
                    float(o["offset_x"]),
                    float(o["offset_y"]),
                    drone_enu,
                    heading_deg,
                    gimbal_pitch_deg,
                )
            if gp is not None:
                pe, pn = gp
            elif o.get("enu_m"):
                pe, pn = float(o["enu_m"][0]), float(o["enu_m"][1])
            else:
                continue

            # Duplikat-Filter (z.B. person + bicycle_motorcycle auf demselben Radfahrer)
            if any(math.hypot(pe - p["e"], pn - p["n"]) < 0.75 for p in persons):
                continue

            lm = lm_by_id.get(oid, {})
            vel = lm.get("velocity_enu_ms") or [float(o.get("ve_ms", 0.0)), float(o.get("vn_ms", 0.0))]
            ve, vn = float(vel[0]), float(vel[1])
            spd = float(lm.get("speed_ms", o.get("speed_ms", math.hypot(ve, vn))))
            persons.append({"e": pe, "n": pn, "ve": ve, "vn": vn, "speed": spd})
            if oid >= 0:
                seen_ids.add(oid)

        # Ergänzend: sehr frische (< 2.5 s) WorldModel3D-Personen (überbrückt 1-Frame-Verdeckung)
        for lm in world_landmarks:
            lbl = str(lm.get("label") or "").lower()
            if lbl != "person":
                continue
            lid = int(lm.get("id", -1))
            if lid in seen_ids or float(lm.get("age_s", 99.0)) > 2.5:
                continue
            enu = lm.get("enu_m")
            if not enu:
                continue
            pe, pn = float(enu[0]), float(enu[1])
            if any(math.hypot(pe - p["e"], pn - p["n"]) < 0.85 for p in persons):
                continue
            vel = lm.get("velocity_enu_ms") or [0.0, 0.0]
            persons.append(
                {
                    "e": pe,
                    "n": pn,
                    "ve": float(vel[0]),
                    "vn": float(vel[1]),
                    "speed": float(lm.get("speed_ms", 0.0)),
                }
            )

        # Ergänzend: Live Persistente Per-Person 3D-PointCloud-Punkte inkl. Live-Geschwindigkeit!
        if live_pointcloud and live_pointcloud.get("person_points"):
            if len(live_pointcloud["person_points"]) >= len(persons):
                persons = []
            for pp in live_pointcloud["person_points"]:
                pe, pn = float(pp["enu_m"][0]), float(pp["enu_m"][1])
                vel_p = pp.get("velocity_enu_ms") or [0.0, 0.0]
                p_ve, p_vn = float(vel_p[0]), float(vel_p[1])
                p_spd = float(pp.get("speed_mps", math.hypot(p_ve, p_vn)))
                if not any(math.hypot(pe - p["e"], pn - p["n"]) < 0.40 for p in persons):
                    persons.append({"e": pe, "n": pn, "ve": p_ve, "vn": p_vn, "speed": p_spd})

        # 2) In 2×2 m Zellen aggregieren
        cells: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        geo_bounds = self.zones["event_geofence"]["bounds_enu"]
        inside_cnt = 0
        outside_pts: List[Dict[str, Any]] = []

        for p in persons:
            gx = int(math.floor(p["e"] / self.CELL_SIZE_M))
            gy = int(math.floor(p["n"] / self.CELL_SIZE_M))
            cells.setdefault((gx, gy), []).append(p)
            if _point_in_rect(p["e"], p["n"], geo_bounds):
                inside_cnt += 1
            else:
                outside_pts.append(p)

        # 3) Zell-Metriken: Dichte, Fluss, Helbing Crowd Pressure (Dichte × Varianz(v)), Gegenstrom
        heatmap_cells: List[Dict[str, Any]] = []
        max_density = 0.0
        max_pressure = 0.0
        counter_flow_pairs = 0
        total_moving_pairs = 0

        for (gx, gy), pts in cells.items():
            cnt = len(pts)
            dens = round(cnt / self.CELL_AREA_M2, 3)
            max_density = max(max_density, dens)

            m_ve = sum(p["ve"] for p in pts) / cnt
            m_vn = sum(p["vn"] for p in pts) / cnt
            # Geschwindigkeitsvarianz nach Helbing et al. (2007): Var(v) = E[||v - mean_v||²]
            var_v = sum((p["ve"] - m_ve) ** 2 + (p["vn"] - m_vn) ** 2 for p in pts) / max(1, cnt)
            pressure = round(dens * var_v, 3)
            max_pressure = max(max_pressure, pressure)

            # Lokaler Gegenstrom: Paare mit Skalarprodukt < -0.35 in der Zelle
            moving_pts = [p for p in pts if p["speed"] >= 0.6]
            cf_local = 0
            for i in range(len(moving_pts)):
                for j in range(i + 1, len(moving_pts)):
                    v1, v2 = moving_pts[i], moving_pts[j]
                    dot = (v1["ve"] * v2["ve"] + v1["vn"] * v2["vn"]) / max(0.01, v1["speed"] * v2["speed"])
                    total_moving_pairs += 1
                    if dot < -0.35:
                        counter_flow_pairs += 1
                        cf_local += 1

            ce = round((gx + 0.5) * self.CELL_SIZE_M, 2)
            cn = round((gy + 0.5) * self.CELL_SIZE_M, 2)
            heatmap_cells.append(
                {
                    "cell": [gx, gy],
                    "enu_m": [ce, cn],
                    "count": cnt,
                    "density_p_m2": dens,
                    "mean_vel_ms": [round(m_ve, 2), round(m_vn, 2)],
                    "crowd_pressure": pressure,
                    "counter_flow_hits": cf_local,
                }
            )

        # Globaler Gegenstrom + Scattering (Auseinanderlaufen / Rennen)
        moving_all = [p for p in persons if p["speed"] >= 0.6]
        if total_moving_pairs == 0 and len(moving_all) >= 2:
            # Auch zellübergreifend innerhalb 8 m (z.B. Engstellen-Eingang) Gegenstrom erkennen
            for i in range(len(moving_all)):
                for j in range(i + 1, len(moving_all)):
                    a, b = moving_all[i], moving_all[j]
                    if math.hypot(a["e"] - b["e"], a["n"] - b["n"]) <= 8.0:
                        dot = (a["ve"] * b["ve"] + a["vn"] * b["vn"]) / max(0.01, a["speed"] * b["speed"])
                        total_moving_pairs += 1
                        if dot < -0.35:
                            counter_flow_pairs += 1

        counter_flow_ratio = round(counter_flow_pairs / max(1, total_moving_pairs), 3)
        mean_speed = round(sum(p["speed"] for p in persons) / max(1, len(persons)), 2)
        running_cnt = sum(1 for p in persons if p["speed"] >= self.RUNNING_SPEED_MPS)

        # Scattering-Index: radiale Divergenz weg vom Massenschwerpunkt der Menge
        scattering_index = 0.0
        if len(moving_all) >= 3:
            bar_e = sum(p["e"] for p in moving_all) / len(moving_all)
            bar_n = sum(p["n"] for p in moving_all) / len(moving_all)
            outward = 0.0
            for p in moving_all:
                de, dn = p["e"] - bar_e, p["n"] - bar_n
                dist_c = math.hypot(de, dn)
                if dist_c >= 0.5:
                    outward += (de * p["ve"] + dn * p["vn"]) / dist_c
            scattering_index = round(max(0.0, outward / len(moving_all)), 2)

        # 4) Zonen-Auswertung
        zone_summary: Dict[str, Any] = {}
        for zkey, zdef in self.zones.items():
            b = zdef["bounds_enu"]
            z_pts = [p for p in persons if _point_in_rect(p["e"], p["n"], b)]
            area = max(1.0, (b[1] - b[0]) * (b[3] - b[2]))
            z_cells = [c for c in heatmap_cells if _point_in_rect(c["enu_m"][0], c["enu_m"][1], b)]
            z_max_d = max((c["density_p_m2"] for c in z_cells), default=0.0)
            zone_summary[zkey] = {
                "name": zdef["name"],
                "kind": zdef["kind"],
                "bounds_enu": list(b),
                "count": len(z_pts),
                "avg_density_p_m2": round(len(z_pts) / area, 3),
                "peak_density_p_m2": round(z_max_d, 3),
                "mean_speed_mps": round(sum(p["speed"] for p in z_pts) / max(1, len(z_pts)), 2),
            }

        # 5) Zeitreihe & Dichte-Trend (P/m² pro Minute über letzte 8–12 Sekunden)
        with self.lock:
            self._history.append(
                {
                    "ts": now_mono,
                    "wall_ts": round(now_wall, 1),
                    "total": len(persons),
                    "max_density": max_density,
                    "max_pressure": max_pressure,
                    "counter_flow": counter_flow_ratio,
                }
            )
            density_trend = 0.0
            if len(self._history) >= 4:
                oldest = None
                for h in self._history:
                    if (now_mono - h["ts"]) <= 12.0:
                        oldest = h
                        break
                if oldest is not None and (now_mono - oldest["ts"]) >= 2.5:
                    dt_min = (now_mono - oldest["ts"]) / 60.0
                    density_trend = round((max_density - oldest["max_density"]) / dt_min, 2)

            # 6) Deterministische Frühwarn-Regeln (OHNE LLM-Latenz!)
            active_alerts: List[Dict[str, Any]] = []
            risk_level = "NORMAL"

            if max_density >= self.CRIT_DENSITY_P_M2:
                risk_level = "CRITICAL"
                top_cell = max(heatmap_cells, key=lambda c: c["density_p_m2"])
                active_alerts.append(
                    self._build_alert(
                        "CRITICAL_DENSITY",
                        "CRITICAL",
                        f"Kritische Personen-Verdichtung ({max_density:.2f} P/m², Trend {density_trend:+.1f}/min) bei ENU {top_cell['enu_m']}.",
                        top_cell["enu_m"],
                        {"density_p_m2": max_density, "trend_per_min": density_trend},
                    )
                )
            elif max_density >= self.WARN_DENSITY_P_M2 or (max_density >= 0.5 and density_trend >= 1.5):
                risk_level = "WARNING"
                top_cell = max(heatmap_cells, key=lambda c: c["density_p_m2"]) if heatmap_cells else {"enu_m": [0, 0]}
                active_alerts.append(
                    self._build_alert(
                        "RISING_DENSITY",
                        "WARNING",
                        f"Steigende Dichte an Engstelle ({max_density:.2f} P/m², Trend {density_trend:+.1f}/min) bei ENU {top_cell['enu_m']}.",
                        top_cell["enu_m"],
                        {"density_p_m2": max_density, "trend_per_min": density_trend},
                    )
                )

            if max_pressure >= 0.85:
                risk_level = "CRITICAL" if max_pressure >= 1.8 else ("WARNING" if risk_level == "NORMAL" else risk_level)
                top_p = max(heatmap_cells, key=lambda c: c["crowd_pressure"])
                active_alerts.append(
                    self._build_alert(
                        "CROWD_PRESSURE",
                        "CRITICAL" if max_pressure >= 1.8 else "WARNING",
                        f"Helbing Crowd-Pressure erhöht ({max_pressure:.2f} m²/s²·P/m²) — Turbulenz-Risiko bei ENU {top_p['enu_m']}.",
                        top_p["enu_m"],
                        {"crowd_pressure": max_pressure},
                    )
                )

            if counter_flow_ratio >= 0.25 and len(moving_all) >= 3:
                if risk_level == "NORMAL":
                    risk_level = "WARNING"
                bn_center = [-1.0, 23.0]
                active_alerts.append(
                    self._build_alert(
                        "COUNTER_FLOW",
                        "WARNING",
                        f"Gegenstrom erkannt ({int(counter_flow_ratio * 100)} % gegenläufige Bewegungen) — Staugefahr an Engstelle.",
                        bn_center,
                        {"counter_flow_ratio": counter_flow_ratio},
                    )
                )

            if scattering_index >= 1.2 or running_cnt >= 3:
                risk_level = "CRITICAL"
                c_pos = [
                    round(sum(p["e"] for p in moving_all) / max(1, len(moving_all)), 2),
                    round(sum(p["n"] for p in moving_all) / max(1, len(moving_all)), 2),
                ] if moving_all else [0.0, 0.0]
                active_alerts.append(
                    self._build_alert(
                        "SCATTER_OR_RUNNING",
                        "CRITICAL",
                        f"Plötzliches Rennen/Auseinanderlaufen erkannt (Scattering={scattering_index:.2f} m/s, {running_cnt} rennende Personen) bei ENU {c_pos}.",
                        c_pos,
                        {"scattering_index": scattering_index, "running_count": running_cnt},
                    )
                )

            if len(outside_pts) >= 3:
                if risk_level == "NORMAL":
                    risk_level = "WARNING"
                oe = round(sum(p["e"] for p in outside_pts) / len(outside_pts), 2)
                on = round(sum(p["n"] for p in outside_pts) / len(outside_pts), 2)
                active_alerts.append(
                    self._build_alert(
                        "OUTSIDE_GEOFENCE_GROUP",
                        "WARNING",
                        f"Anonyme Gruppe ({len(outside_pts)} Personen) außerhalb der Event-Geofence-Zone bei ENU [{oe}, {on}].",
                        [oe, on],
                        {"group_size": len(outside_pts)},
                    )
                )

            # Neue Alerts mit Cooldown protokollieren & ins Cockpit melden
            fired_new: List[Dict[str, Any]] = []
            for al in active_alerts:
                key = al["type"]
                if (now_mono - self._alert_cooldowns.get(key, 0.0)) >= self.ALERT_COOLDOWN_S:
                    self._alert_cooldowns[key] = now_mono
                    self._recent_alerts.append(al)
                    fired_new.append(al)
                    self._append_alert_jsonl(al)

            mean_d = round(sum(c["density_p_m2"] for c in heatmap_cells) / max(1, len(heatmap_cells)), 3)
            report = {
                "schema": "mavic_crowd_safety_v1",
                "enabled": self.enabled,
                "privacy_mode": "anonymous_local_only_no_faces",
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "updated_ts": round(now_wall, 2),
                "total_detected_persons": len(persons),
                "inside_geofence_count": inside_cnt,
                "outside_geofence_count": len(outside_pts),
                "max_density_p_m2": round(max_density, 3),
                "mean_density_p_m2": mean_d,
                "density_trend_p_m2_per_min": density_trend,
                "max_crowd_pressure": round(max_pressure, 3),
                "counter_flow_ratio": counter_flow_ratio,
                "scattering_index": scattering_index,
                "mean_speed_mps": mean_speed,
                "risk_level": risk_level,
                "zones": zone_summary,
                "heatmap_cells_2m": heatmap_cells,
                "active_alerts": active_alerts,
                "recent_alerts": list(self._recent_alerts)[-10:],
                "files": {
                    "status_json": str(self.out_path),
                    "alerts_jsonl": str(self.alerts_log_path),
                },
            }
            self._latest_report = report
            self._last_update_ts = now_mono

            need_save = (now_mono - self._last_save_ts) >= self.SAVE_INTERVAL_S
            if need_save:
                self._last_save_ts = now_mono

        if need_save:
            threading.Thread(target=self._save_status_json, args=(report,), name="CrowdSave", daemon=True).start()

        if self.on_alert is not None:
            for al in fired_new:
                try:
                    self.on_alert(al)
                except Exception:
                    pass

        return report

    @staticmethod
    def _build_alert(
        alert_type: str,
        severity: str,
        message: str,
        enu_2d: List[float],
        metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "ts": round(time.time(), 2),
            "time": time.strftime("%H:%M:%S"),
            "type": alert_type,
            "severity": severity,
            "enu_m": enu_2d,
            "message": message,
            "metrics": metrics,
        }

    def _save_status_json(self, payload: Dict[str, Any]) -> None:
        try:
            tmp = self.out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.out_path)
        except Exception:
            pass

    def _append_alert_jsonl(self, alert: Dict[str, Any]) -> None:
        try:
            with self.alerts_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(alert, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def get_report(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self._latest_report)
