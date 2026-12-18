#!/usr/bin/env python3
"""
OpenStreetMap (OSM) Polygon-/Linien-Geo-Prior + DEM-Geländehöhe (`osm_prior.py`).

Upgrades gegenüber Centroid-Version:
- Lädt per Overpass `out geom;` **exakte Gebäude-Polygonkanten**, **Stromleitungs-Linienzüge**
  (`power=line/minor_line`), **Masten**, **Straßen** und **Wasserflächen** im lokalen ENU-System.
- Berechnet die **exakte Punkt-zu-Segment-Distanz** zu jeder Gebäudewand und jedem
  Stromleitungs-Abschnitt (kein gefährlicher Mittelpunkt-Fehler bei langen Gebäuden/Leitungen!).
- Lädt optional die **Geländehöhe (DEM / SRTM)** rund um den Startpunkt (Open-Meteo Elevation API)
  und speichert alles lokal als **Offline-Cache** unter `dataset/osm_cache/` für den Feldflug.
- Für `AirSimNH` (47.641468, -122.140165) liefert das Modul echte synthetische Gebäude-Polygone
  und Freileitungs-Segmente, sodass exakt dieselbe Geometrie-Engine 1:1 im Simulator getestet wird.
"""

import json
import logging
import math
import threading
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _latlon_to_enu(lat: float, lon: float, home_lat: float, home_lon: float) -> Tuple[float, float]:
    cos_lat = math.cos(math.radians(home_lat))
    e = (lon - home_lon) * 111320.0 * cos_lat
    n = (lat - home_lat) * 110540.0
    return round(e, 2), round(n, 2)


def _point_to_segment_closest(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> Tuple[float, float, float]:
    """
    Exakter nächster Punkt (cx, cy) und euklidische Distanz von (px, py)
    zum Liniensegment AB (Gebäudewand oder Stromleitung).
    """
    abx, aby = bx - ax, by - ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-8:
        return ax, ay, math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab2))
    cx = ax + t * abx
    cy = ay + t * aby
    return cx, cy, math.hypot(px - cx, py - cy)


def _polyline_closest(px: float, py: float, pts: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    if not pts:
        return px, py, 9999.0
    if len(pts) == 1:
        return pts[0][0], pts[0][1], math.hypot(px - pts[0][0], py - pts[0][1])
    best_d = 9999.0
    best_x, best_y = pts[0]
    for i in range(len(pts) - 1):
        cx, cy, d = _point_to_segment_closest(px, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        if d < best_d:
            best_d, best_x, best_y = d, cx, cy
    return best_x, best_y, best_d


class OSMPrior:
    """Offline-gecachter OpenStreetMap Polygon-/Segment-Prior + DEM-Geländehöhe in ENU-Metern."""

    OVERPASS_URL = "https://overpass-api.de/api/interpreter"
    ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"

    def __init__(self, cache_dir: str = "dataset/osm_cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.loaded_home: Optional[Tuple[float, float]] = None
        self.source: str = "unloaded"
        self.sim_level: str = "auto"  # "AirSimNH" | "CityEnviron" | "auto"
        self.home_elevation_m: Optional[float] = None
        # Features: {kind, name, points_enu: [(e, n), ...], is_polygon, height_m}
        self.features: List[Dict[str, Any]] = []
        self._fetching = False

    def set_sim_level(self, level: str) -> None:
        """Setzt das aktive AirSim-Level ('AirSimNH' vs. 'CityEnviron'), um falsche NH-Geisterhäuser zu verhindern."""
        lvl = str(level or "auto").strip()
        if not lvl:
            return
        with self.lock:
            if lvl == self.sim_level:
                return
            self.sim_level = lvl
            # Falls vorher AirSim-Default-Home geladen war, sofort neu auswerten
            if self.loaded_home is not None and self._is_airsim_default_home(*self.loaded_home):
                self.loaded_home = None
                self.features = []
                self.source = "unloaded"

    def ensure_loaded_async(self, home_lat: float, home_lon: float, radius_m: int = 450) -> None:
        with self.lock:
            if self.loaded_home is not None:
                d_lat = abs(home_lat - self.loaded_home[0]) * 110540.0
                d_lon = abs(home_lon - self.loaded_home[1]) * 111320.0 * math.cos(math.radians(home_lat))
                if math.hypot(d_lat, d_lon) < 150.0:
                    return
            if self._fetching:
                return
            self._fetching = True
        threading.Thread(
            target=self._load_worker, args=(float(home_lat), float(home_lon), int(radius_m)), daemon=True
        ).start()

    def _is_airsim_default_home(self, lat: float, lon: float) -> bool:
        return abs(lat - 47.641468) < 0.005 and abs(lon - (-122.140165)) < 0.005

    @staticmethod
    def _rect_poly(cx: float, cy: float, w: float, h: float) -> List[Tuple[float, float]]:
        hw, hh = w * 0.5, h * 0.5
        return [
            (cx - hw, cy - hh),
            (cx + hw, cy - hh),
            (cx + hw, cy + hh),
            (cx - hw, cy + hh),
            (cx - hw, cy - hh),
        ]

    def _build_airsim_nh_prior(self) -> List[Dict[str, Any]]:
        """Synthetisches Polygon- & Linien-Layout für AirSimNH (exakte Kanten & Freileitungen)."""
        feats: List[Dict[str, Any]] = [
            {
                "kind": "road",
                "name": "NH_Main_NS",
                "points_enu": [(0.0, -120.0), (0.0, 120.0)],
                "is_polygon": False,
                "height_m": 0.0,
                "width_m": 8.5,
                "required_rescue_width_m": 3.5,
            },
            {
                "kind": "road",
                "name": "NH_Cross_EW",
                "points_enu": [(-120.0, 0.0), (120.0, 0.0)],
                "is_polygon": False,
                "height_m": 0.0,
                "width_m": 8.0,
                "required_rescue_width_m": 3.5,
            },
            {
                "kind": "road",
                "name": "NH_East_Escape_Corridor",
                "points_enu": [(10.5, 5.0), (10.5, 40.0)],
                "is_polygon": False,
                "height_m": 0.0,
                "width_m": 6.5,
                "required_rescue_width_m": 3.5,
            },
            # Durchgehende Stromleitung entlang der Ostseite der Straße (Test für Segment-Kollisionswarnung!)
            {"kind": "power_line", "name": "NH_UtilityLine_E", "points_enu": [(12.0, -90.0), (12.0, -15.0), (12.0, 15.0), (12.0, 90.0)], "is_polygon": False, "height_m": 9.5},
        ]
        # Wohnhäuser als echte 14m × 12m Gebäude-Polygone
        for e_side in (-24.0, 24.0):
            for n_pos in (-60.0, -30.0, 30.0, 60.0):
                feats.append(
                    {
                        "kind": "building",
                        "name": f"house_{int(e_side)}_{int(n_pos)}",
                        "points_enu": self._rect_poly(e_side, n_pos, 14.0, 12.0),
                        "is_polygon": True,
                        "height_m": 8.5,
                    }
                )
        for n_pos in (-45.0, -15.0, 15.0, 45.0):
            feats.append(
                {
                    "kind": "power_pole",
                    "name": f"pole_{int(n_pos)}",
                    "points_enu": [(12.0, float(n_pos))],
                    "is_polygon": False,
                    "height_m": 9.5,
                }
            )
        return feats

    def _fetch_home_elevation(self, lat: float, lon: float) -> Optional[float]:
        cache_f = self.cache_dir / f"dem_{lat:.4f}_{lon:.4f}.json"
        if cache_f.exists():
            try:
                return float(json.loads(cache_f.read_text(encoding="utf-8")).get("elevation_m"))
            except Exception:
                pass
        try:
            url = f"{self.ELEVATION_URL}?latitude={lat:.5f}&longitude={lon:.5f}"
            req = urllib.request.Request(url, headers={"User-Agent": "MavicPro-DroneHarness/1.0"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                d = json.loads(resp.read().decode("utf-8"))
                elevs = d.get("elevation") or []
                if elevs:
                    val = round(float(elevs[0]), 1)
                    cache_f.write_text(json.dumps({"lat": lat, "lon": lon, "elevation_m": val}), encoding="utf-8")
                    return val
        except Exception:
            pass
        return None

    def _load_worker(self, home_lat: float, home_lon: float, radius_m: int) -> None:
        try:
            if self._is_airsim_default_home(home_lat, home_lon):
                with self.lock:
                    lvl = self.sim_level
                if lvl == "AirSimNH":
                    feats = self._build_airsim_nh_prior()
                    with self.lock:
                        self.features = feats
                        self.loaded_home = (home_lat, home_lon)
                        self.home_elevation_m = 122.0
                        self.source = "airsim_nh_polygon_geojson"
                else:
                    # In CityEnviron (oder solange Level unbekannt) KEINE synthetischen Vorstadt-Häuser aus AirSimNH laden!
                    with self.lock:
                        self.features = []
                        self.loaded_home = (home_lat, home_lon)
                        self.home_elevation_m = 122.0
                        self.source = f"{lvl.lower()}_visual_3d_only"
                return

            key = f"osm_geom_{home_lat:.4f}_{home_lon:.4f}_{radius_m}m.json"
            cache_file = self.cache_dir / key
            raw_data = None
            src = "offline_cache"
            if cache_file.exists():
                try:
                    raw_data = json.loads(cache_file.read_text(encoding="utf-8"))
                except Exception:
                    raw_data = None

            if raw_data is None:
                query = f"""
                [out:json][timeout:14];
                (
                  way["building"](around:{radius_m},{home_lat},{home_lon});
                  way["highway"](around:{radius_m},{home_lat},{home_lon});
                  way["power"~"line|minor_line|cable"](around:{radius_m},{home_lat},{home_lon});
                  node["power"~"pole|tower"](around:{radius_m},{home_lat},{home_lon});
                  way["natural"="water"](around:{radius_m},{home_lat},{home_lon});
                );
                out geom 220;
                """
                data = urllib.parse.urlencode({"data": query}).encode("utf-8")
                req = urllib.request.Request(
                    self.OVERPASS_URL,
                    data=data,
                    headers={"User-Agent": "MavicPro-DroneHarness/1.0"},
                )
                with urllib.request.urlopen(req, timeout=16) as resp:
                    raw_data = json.loads(resp.read().decode("utf-8"))
                cache_file.write_text(json.dumps(raw_data, ensure_ascii=False), encoding="utf-8")
                src = "overpass_geom_live"

            elev_m = self._fetch_home_elevation(home_lat, home_lon)

            feats: List[Dict[str, Any]] = []
            for el in (raw_data or {}).get("elements", []):
                tags = el.get("tags") or {}
                pts_enu: List[Tuple[float, float]] = []
                geom = el.get("geometry")
                if isinstance(geom, list) and len(geom) >= 2:
                    for g in geom:
                        if "lat" in g and "lon" in g:
                            pts_enu.append(_latlon_to_enu(float(g["lat"]), float(g["lon"]), home_lat, home_lon))
                elif "lat" in el and "lon" in el:
                    pts_enu.append(_latlon_to_enu(float(el["lat"]), float(el["lon"]), home_lat, home_lon))
                elif isinstance(el.get("center"), dict):
                    c = el["center"]
                    pts_enu.append(_latlon_to_enu(float(c["lat"]), float(c["lon"]), home_lat, home_lon))
                if not pts_enu:
                    continue

                is_poly = len(pts_enu) >= 4 and pts_enu[0] == pts_enu[-1]
                if "power" in tags:
                    kind = "power_line" if ("line" in str(tags["power"]) or "cable" in str(tags["power"])) else "power_pole"
                    h_m = 16.0 if kind == "power_line" else 11.0
                elif "building" in tags:
                    kind = "building"
                    try:
                        h_m = float(str(tags.get("height", "")).replace("m", "").strip())
                    except Exception:
                        levels = float(tags.get("building:levels", 2) or 2)
                        h_m = round(levels * 3.2 + 2.0, 1)
                elif "highway" in tags:
                    kind = "road"
                    h_m = 0.0
                elif tags.get("natural") == "water":
                    kind = "water"
                    h_m = 0.0
                else:
                    continue

                feat_rec: Dict[str, Any] = {
                    "kind": kind,
                    "name": str(tags.get("name") or tags.get("highway") or kind)[:32],
                    "points_enu": pts_enu,
                    "is_polygon": is_poly,
                    "height_m": h_m,
                }
                if kind == "road":
                    hw = str(tags.get("highway") or "").lower()
                    raw_w = str(tags.get("width") or "").replace("m", "").strip()
                    try:
                        w_m = float(raw_w) if raw_w else 0.0
                    except Exception:
                        w_m = 0.0
                    if w_m <= 0.5:
                        if hw in ("primary", "secondary", "trunk"):
                            w_m = 9.0
                        elif hw in ("tertiary", "residential", "unclassified", "service"):
                            w_m = 7.5
                        elif hw in ("pedestrian", "living_street"):
                            w_m = 6.5
                        else:
                            w_m = 4.5
                    feat_rec["width_m"] = round(w_m, 1)
                    feat_rec["required_rescue_width_m"] = 3.5
                feats.append(feat_rec)
            with self.lock:
                self.features = feats
                self.loaded_home = (home_lat, home_lon)
                self.home_elevation_m = elev_m
                self.source = src
            logger.info(
                "OSMPrior (Polygon/Segment) geladen (%s): %d Features, DEM=%.1fm",
                src,
                len(feats),
                elev_m or 0.0,
            )
        except Exception as exc:
            logger.warning("OSMPrior Abruf fehlgeschlagen (Offline-Betrieb aktiv): %s", exc)
        finally:
            with self.lock:
                self._fetching = False

    def get_sector_hazards(
        self,
        drone_e: float,
        drone_n: float,
        home_lat: float,
        home_lon: float,
        max_range_m: float = 45.0,
    ) -> Dict[int, Dict[str, Any]]:
        """
        Gibt pro Kompass-Sektor (0..7) das exakte nächste vertikale OSM-Hindernis
        über Punkt-zu-Segment-Abstand (Gebäudewand oder Stromleitungs-Abschnitt!) zurück.
        """
        self.ensure_loaded_async(home_lat, home_lon)
        hits: Dict[int, Dict[str, Any]] = {}
        with self.lock:
            feats = list(self.features)

        for f in feats:
            if f["kind"] not in ("building", "power_line", "power_pole"):
                continue
            cx, cy, dist = _polyline_closest(drone_e, drone_n, f["points_enu"])
            if dist < 0.5 or dist > max_range_m:
                continue
            de = cx - drone_e
            dn = cy - drone_n
            bearing = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
            sec_idx = int(((bearing % 360.0) + 22.5) // 45.0) % 8
            if sec_idx not in hits or dist < hits[sec_idx]["dist_m"]:
                hits[sec_idx] = {
                    "dist_m": round(dist, 1),
                    "height_m": f["height_m"],
                    "kind": f["kind"],
                    "name": f["name"],
                    "closest_enu": [round(cx, 1), round(cy, 1)],
                }
        return hits

    def get_nearby_summary(
        self, drone_e: float, drone_n: float, home_lat: Optional[float], home_lon: Optional[float], radius_m: float = 80.0
    ) -> Dict[str, Any]:
        if home_lat is not None and home_lon is not None:
            self.ensure_loaded_async(home_lat, home_lon)
        with self.lock:
            src = self.source
            elev = self.home_elevation_m
            feats = list(self.features)

        nearby = []
        for f in feats:
            cx, cy, dist = _polyline_closest(drone_e, drone_n, f["points_enu"])
            if dist <= radius_m:
                bearing = round((math.degrees(math.atan2(cx - drone_e, cy - drone_n)) + 360.0) % 360.0, 0)
                nearby.append(
                    {
                        "kind": f["kind"],
                        "name": f["name"],
                        "edge_dist_m": round(dist, 1),
                        "bearing_deg": bearing,
                        "height_m": f["height_m"],
                        "geom_type": "polygon" if f.get("is_polygon") else ("polyline" if len(f["points_enu"]) > 1 else "point"),
                    }
                )
        nearby.sort(key=lambda x: x["edge_dist_m"])
        return {
            "ok": True,
            "source": src,
            "home_elevation_m": elev,
            "total_cached": len(feats),
            "nearby_count": len(nearby),
            "nearby": nearby[:14],
        }

    def get_road_corridor_info(
        self,
        e: float,
        n: float,
        home_lat: Optional[float] = None,
        home_lon: Optional[float] = None,
        default_width_m: float = 8.0,
        required_rescue_width_m: float = 3.5,
    ) -> Dict[str, Any]:
        """
        Liefert für einen Punkt (e, n) die nächste OSM-Straße (Breite, geforderte
        Rettungsgassenbreite nach DIN 14090 = 3.5 m) sowie umliegende Ausweich-/Parallelwege
        für Jev-State (LJ4) und DeepSeek-Entlastungsplanung (System 2).
        """
        if home_lat is not None and home_lon is not None:
            self.ensure_loaded_async(home_lat, home_lon)
        with self.lock:
            src = self.source
            feats = list(self.features)

        roads: List[Dict[str, Any]] = []
        for f in feats:
            if f.get("kind") != "road":
                continue
            cx, cy, dist = _polyline_closest(e, n, f["points_enu"])
            bearing = round((math.degrees(math.atan2(cx - e, cy - n)) + 360.0) % 360.0, 0)
            roads.append(
                {
                    "name": f["name"],
                    "dist_m": round(dist, 1),
                    "bearing_deg": bearing,
                    "width_m": round(float(f.get("width_m", default_width_m)), 1),
                    "required_rescue_width_m": round(
                        float(f.get("required_rescue_width_m", required_rescue_width_m)), 1
                    ),
                    "closest_enu": [round(cx, 1), round(cy, 1)],
                }
            )
        roads.sort(key=lambda r: r["dist_m"])
        primary = roads[0] if roads else None
        alternatives = [r for r in roads[1:4] if r["dist_m"] <= 85.0]
        return {
            "source": src,
            "road_name": primary["name"] if primary else "default_corridor",
            "total_width_m": primary["width_m"] if primary else round(float(default_width_m), 1),
            "required_rescue_width_m": (
                primary["required_rescue_width_m"] if primary else round(float(required_rescue_width_m), 1)
            ),
            "alternatives": alternatives,
        }
