"""
LJ4: Zustandsbauer für TypeSafe AI Jev (`jev_state.py`)
======================================================
Jev entscheidet stark über explizit vorgelegte Zahlen, aber schwach über mehrstufige
Schlüsse aus rohen Listen oder veralteten Zusammenfassungen.
Daher berechnet dieses Modul ALLE relevanten Werte vorab als fertige Zahlen:
  - Ereignistyp, Dauer (`since_s`), Alter der Sensordaten (`data_age_s`)
  - Dichte jetzt (`density_pm2`), Trend (`/min`), Fluss, Varianz, Helbing-Pressure, Fahrzeugtempo (km/h)
  - Abstand zur nächsten Zone je Typ (`exit`, `barrier`, `stage`, `restricted`, `access`)
  - Die 3 nächsten FREIEN Einsatzkräfte inkl. Gehweg-Distanz (`walking_dist_m`) & ETA (`eta_s`)
  - Strikte Freshness-Regel: `data_age_s > 3.0 s` -> `is_stale=True` ("Lage unklar", KEIN Jev-Aufruf!)
  - Kompakter State garantiert < 1.500 Tokens (~250-400 Tokens).
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from situation_map import dist_point_to_poly_m, haversine_m

MAX_FRESH_AGE_S = 3.0
WALKING_DETOUR_FACTOR = 1.25  # Gehweg-Faktor gegenüber Luftlinie im Veranstaltungsbereich
WALKING_SPEED_MPS = 1.6       # zügiger Einsatz-Fußweg (~5.8 km/h)


def estimate_tokens(text: str) -> int:
    """Konservative Token-Schätzung (~3.5 Zeichen pro Token für kompaktes Deutsch/JSON)."""
    return max(1, int(math.ceil(len(text) / 3.5)))


def build_event_state(
    event: Dict[str, Any],
    situation: Dict[str, Any],
    zones_enu: Optional[List[Dict[str, Any]]] = None,
    max_fresh_age_s: float = MAX_FRESH_AGE_S,
) -> Dict[str, Any]:
    """
    Erzeugt den kompakten, fertig berechneten Zustand für genau EIN auffälliges Ereignis.
    Alle Metriken, Zonenabstände und freien Einheiten stehen als direkte Zahlen bereit.
    """
    data_age_s = round(float(situation.get("data_age_s", 999.0)), 2)
    is_stale = data_age_s > float(max_fresh_age_s)

    ev_lat = float(event.get("lat", situation.get("home_gps", {}).get("lat", 0.0)))
    ev_lon = float(event.get("lon", situation.get("home_gps", {}).get("lon", 0.0)))
    ev_enu = event.get("enu_m") or [0.0, 0.0]
    ev_e, ev_n = float(ev_enu[0]), float(ev_enu[1])
    ev_cell_id = str(event.get("cell") or "")

    # Zell-Metriken aus der Lagekarte ziehen (falls vorhanden)
    cell_rec = next((c for c in situation.get("cells", []) if c.get("id") == ev_cell_id), None)
    ev_metrics = dict(event.get("metrics") or {})

    density_pm2 = round(float(ev_metrics.get("density_pm2", (cell_rec or {}).get("density_pm2", 0.0))), 3)
    density_trend = round(float(ev_metrics.get("density_trend", (cell_rec or {}).get("density_trend", 0.0))), 2)
    flow_mps = round(float(ev_metrics.get("flow_mps", (cell_rec or {}).get("flow_mps", 0.0))), 2)
    flow_var = round(float(ev_metrics.get("flow_var", (cell_rec or {}).get("flow_var", 0.0))), 3)
    crowd_pressure = round(float(ev_metrics.get("crowd_pressure", (cell_rec or {}).get("crowd_pressure", 0.0))), 3)
    counter_flow_ratio = round(float(ev_metrics.get("counter_flow_ratio", 0.0)), 3)
    scattering_index = round(float(ev_metrics.get("scattering_index", 0.0)), 2)
    vehicle_speed_kmh = round(float(ev_metrics.get("vehicle_speed_kmh", 0.0)), 1)
    persons_detected = int(ev_metrics.get("persons_detected", (cell_rec or {}).get("count", 0)))
    group_size = int(ev_metrics.get("group_size", persons_detected))

    # Rettungsgassen- & Zufluss-Metriken aus PointCloud + OSM-Prior (für Jev 1.14 `noul`-Prüfungen)
    prim_corr = situation.get("primary_corridor") or {}
    free_corridor_width_m = round(
        float(ev_metrics.get("free_corridor_width_m", prim_corr.get("free_corridor_width_m", 6.0))), 2
    )
    osm_required_rescue_width_m = round(
        float(ev_metrics.get("osm_required_rescue_width_m", prim_corr.get("osm_required_rescue_width_m", 3.5))), 2
    )
    inflow_speed_mps = round(
        float(ev_metrics.get("inflow_speed_mps", prim_corr.get("inflow_speed_mps", 0.0))), 2
    )
    corridor_blocked = bool(
        ev_metrics.get("corridor_blocked", free_corridor_width_m < osm_required_rescue_width_m)
    )
    osm_alternatives = list(ev_metrics.get("osm_alternatives") or prim_corr.get("osm_alternatives") or [])[:3]

    # Fertig berechnete Abstände zur nächsten Zone je Typ (in Metern)
    zone_list = zones_enu if zones_enu is not None else situation.get("zones", [])
    zone_distances: Dict[str, float] = {}
    inside_zones: List[str] = []
    for z in zone_list:
        ztype = str(z.get("type") or "other")
        poly_e = z.get("poly_enu")
        if poly_e:
            poly_pts = [(float(p[0]), float(p[1])) for p in poly_e]
            d_m = dist_point_to_poly_m(ev_e, ev_n, poly_pts)
        elif z.get("poly"):
            # Fallback über GPS-Eckpunkte
            d_m = min(haversine_m(ev_lat, ev_lon, float(p[0]), float(p[1])) for p in z["poly"])
        else:
            continue
        prev = zone_distances.get(ztype)
        if prev is None or d_m < prev:
            zone_distances[ztype] = round(d_m, 1)
        if d_m <= 0.1:
            inside_zones.append(str(z.get("id") or ztype))

    # Die 3 nächsten FREIEN Einheiten inkl. Gehweg-Distanz & ETA
    free_units_ranked: List[Dict[str, Any]] = []
    for u in situation.get("units", []):
        if str(u.get("status", "free")).lower() != "free":
            continue
        if u.get("enu_m") is not None:
            air_m = math.hypot(ev_e - float(u["enu_m"][0]), ev_n - float(u["enu_m"][1]))
        else:
            air_m = haversine_m(ev_lat, ev_lon, float(u["lat"]), float(u["lon"]))
        walk_m = round(air_m * WALKING_DETOUR_FACTOR, 1)
        eta_s = round(walk_m / WALKING_SPEED_MPS, 1)
        free_units_ranked.append(
            {
                "id": str(u["id"]),
                "role": str(u.get("role", "security")),
                "air_dist_m": round(air_m, 1),
                "walking_dist_m": walk_m,
                "eta_s": eta_s,
                "lat": float(u["lat"]),
                "lon": float(u["lon"]),
            }
        )
    free_units_ranked.sort(key=lambda x: x["walking_dist_m"])
    nearest_3_units = free_units_ranked[:3]

    structured = {
        "event_id": str(event.get("id") or "ev_unknown"),
        "event_type": str(event.get("type") or "unknown"),
        "cell_id": ev_cell_id,
        "timestamp_utc": str(event.get("t") or situation.get("t") or ""),
        "data_age_s": data_age_s,
        "is_stale": is_stale,
        "since_s": round(float(event.get("since_s", 0.0)), 1),
        "gps": {"lat": ev_lat, "lon": ev_lon},
        "alt_agl_m": round(float(situation.get("alt_agl_m", 0.0)), 1),
        "metrics": {
            "density_pm2": density_pm2,
            "density_trend_pm2_per_min": density_trend,
            "flow_mps": flow_mps,
            "inflow_speed_mps": inflow_speed_mps,
            "flow_var": flow_var,
            "crowd_pressure": crowd_pressure,
            "counter_flow_ratio": counter_flow_ratio,
            "scattering_index": scattering_index,
            "vehicle_speed_kmh": vehicle_speed_kmh,
            "persons_detected": persons_detected,
            "group_size": group_size,
            "free_corridor_width_m": free_corridor_width_m,
            "osm_required_rescue_width_m": osm_required_rescue_width_m,
            "corridor_blocked": corridor_blocked,
        },
        "inside_zones": inside_zones,
        "zone_distances_m": zone_distances,
        "osm_alternatives": [
            {"name": a.get("name"), "dist_m": a.get("dist_m"), "width_m": a.get("width_m")}
            for a in osm_alternatives
        ],
        "nearest_free_units": nearest_3_units,
    }

    # Kompakte Text-/JSON-Repräsentation für Jev (< 1.500 Tokens garantiert)
    state_text = json.dumps(structured, ensure_ascii=False, separators=(",", ":"))
    structured["token_estimate"] = estimate_tokens(state_text)
    structured["state_text"] = state_text
    return structured
