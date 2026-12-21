"""
Schicht 3/4 — Einsatzort-Konfiguration (`augustus/spatial/site_config.py`)
==========================================================================
Lädt Einsatzort-spezifische Daten (GPS-Ursprung, Fußgängerzonen-Polygone, Schwellwerte)
aus einer JSON-Datei (z. B. `sites/default_site.json` oder `AUGUSTUS_SITE_CONFIG`),
damit keine festen Ortskoordinaten im Programmcode stehen.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def point_in_polygon(x: float, y: float, polygon: List[Tuple[float, float]]) -> bool:
    """Standard-Ray-Casting-Test: liegt der 2D-Punkt `(x, y)` im Polygon?"""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


@dataclass
class ZonePolygon:
    zone_id: str
    name: str
    polygon_enu: List[Tuple[float, float]] = field(default_factory=list)

    def contains(self, e_m: float, n_m: float) -> bool:
        return point_in_polygon(float(e_m), float(n_m), self.polygon_enu)


@dataclass
class SiteConfig:
    site_id: str = "default_site"
    name: str = "Standard-Einsatzort"
    home_gps: Tuple[float, float] = (51.049329, 13.738144)
    pedestrian_zones: List[ZonePolygon] = field(default_factory=list)
    thresholds: Dict[str, float] = field(default_factory=dict)

    def match_pedestrian_zone(self, e_m: float, n_m: float) -> Optional[ZonePolygon]:
        for z in self.pedestrian_zones:
            if z.contains(e_m, n_m):
                return z
        return None

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "SiteConfig":
        env_p = os.getenv("AUGUSTUS_SITE_CONFIG", "").strip()
        cand = Path(path) if path is not None else (Path(env_p) if env_p else Path("sites/default_site.json"))
        if not cand.exists():
            return cls()
        try:
            raw: Dict[str, Any] = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            return cls()
        zones: List[ZonePolygon] = []
        for zd in raw.get("pedestrian_zones") or []:
            pts = [(float(p[0]), float(p[1])) for p in (zd.get("polygon_enu") or []) if len(p) >= 2]
            if len(pts) >= 3:
                zones.append(ZonePolygon(zone_id=str(zd.get("zone_id") or "zone"), name=str(zd.get("name") or "Zone"), polygon_enu=pts))
        hg = raw.get("home_gps") or [51.049329, 13.738144]
        thr = {k: float(v) for k, v in (raw.get("thresholds") or {}).items()}
        return cls(
            site_id=str(raw.get("site_id") or "site"),
            name=str(raw.get("name") or "Einsatzort"),
            home_gps=(float(hg[0]), float(hg[1])),
            pedestrian_zones=zones,
            thresholds=thr,
        )
