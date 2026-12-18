"""
3D-PointCloud-Überwachung für Weihnachtsmärkte, Fußballstadien & Großveranstaltungen
====================================================================================
Verarbeitet gelabelte 3D-Punktwolken (.ply aus augustus_simdata.py ODER live aus
Depth+YOLO-Projektion) im metrischen 3D-Raum (NED/ENU):
  - Schnelles 3D-Voxel-Downsampling (0.25 m)
  - 3D-Connected-Component-Clustering für Personen- & Fahrzeug-Cluster (ohne sklearn!)
  - Metrische 2×2 m 3D-Personendichte (P/m²) direkt aus der Punktwolke
  - Zufahrtsschutz-Prüfung (Fahrzeug < 12 m vor Fußgänger-/Marktzone oder innerhalb Geofence!)
  - Datenschutzfreundlich: rein anonyme 3D-Geometrie, keine Gesichtserkennung, JSON-Report.

CLI-Aufruf (z. B. direkt auf generierten .ply-Dateien):
  python pointcloud_crowd_monitor.py --ply dataset/augustus_events_sim/pointclouds/sim_weihn_000000.ply
  python pointcloud_crowd_monitor.py --dir dataset/augustus_events_sim/pointclouds --out dataset/pointcloud_eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Gleiches Klassenschema wie augustus_simdata.py / augustus_crowd_train.py (+1 in PLY da 0 = Hintergrund)
PLY_LABEL_NAMES = {
    0: "background",
    1: "person",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "bus",
    7: "motorcycle",
    8: "head",
}
VEHICLE_LABELS = {3, 4, 5, 6, 7}
PERSON_LABELS = {1, 8}


def load_augustus_ply(path: Path) -> Dict[str, np.ndarray]:
    """Liest binäre .ply-Punktwolken aus augustus_simdata.py (x, y, z, r, g, b, label, instance)."""
    raw = path.read_bytes()
    hdr_bytes, body = raw.split(b"end_header\n", 1)
    hdr = hdr_bytes.decode("ascii", errors="ignore")
    m = re.search(r"element vertex (\d+)", hdr)
    if not m:
        raise ValueError(f"Ungültiger PLY-Header in {path}")
    n = int(m.group(1))
    has_rgb = "property uchar red" in hdr
    has_label = "property uchar label" in hdr
    has_inst = "property ushort instance" in hdr

    dt: List[Tuple[str, str]] = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if has_rgb:
        dt += [("r", "u1"), ("g", "u1"), ("b", "u1")]
    if has_label:
        dt.append(("label", "u1"))
    if has_inst:
        dt.append(("inst", "<u2"))

    rec = np.frombuffer(body, dtype=dt, count=n)
    xyz = np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float32)
    out: Dict[str, np.ndarray] = {"xyz": xyz}
    if has_rgb:
        out["rgb"] = np.stack([rec["r"], rec["g"], rec["b"]], axis=1)
    out["label"] = rec["label"].copy() if has_label else np.zeros(n, dtype=np.uint8)
    out["inst"] = rec["inst"].copy() if has_inst else np.zeros(n, dtype=np.uint16)
    return out


def voxel_cluster_3d(
    xyz: np.ndarray,
    voxel_m: float = 0.45,
    min_points: int = 8,
    max_cluster_xy_m: float = 8.0,
) -> List[Dict[str, Any]]:
    """
    Reines NumPy-3D-Voxel-Clustering (26-Nachbarschaft im 3D-Gitter) ohne externe ML-Libs.
    Liefert pro Cluster: 3D-Schwerpunkt, Ausdehnung (dx, dy, dz), Punktanzahl & geschätzte Personenzahl.
    """
    if len(xyz) < min_points:
        return []
    vox = np.floor(xyz / voxel_m).astype(np.int32)
    # Voxel -> Punkt-Indizes abbilden
    vox_map: Dict[Tuple[int, int, int], List[int]] = {}
    for idx, v in enumerate(vox):
        key = (int(v[0]), int(v[1]), int(v[2]))
        vox_map.setdefault(key, []).append(idx)

    visited = set()
    clusters: List[Dict[str, Any]] = []
    neighbors = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    for start_v in vox_map:
        if start_v in visited:
            continue
        q: deque = deque([start_v])
        visited.add(start_v)
        pt_idxs: List[int] = []
        while q:
            cur = q.popleft()
            pt_idxs.extend(vox_map[cur])
            cx, cy, cz = cur
            for dx, dy, dz in neighbors:
                nb = (cx + dx, cy + dy, cz + dz)
                if nb in vox_map and nb not in visited:
                    visited.add(nb)
                    q.append(nb)

        if len(pt_idxs) < min_points:
            continue
        pts = xyz[pt_idxs]
        p_min = pts.min(axis=0)
        p_max = pts.max(axis=0)
        span = p_max - p_min
        if float(max(span[0], span[1])) > max_cluster_xy_m:
            # Große zusammenhängende Menschengruppe -> Fläche für Personenzahl-Schätzung nutzen
            area_xy = max(0.5, float(span[0] * span[1]))
            est_count = max(1, int(round(area_xy / 0.85)))
        else:
            est_count = max(1, int(round(max(1.0, float(span[0] * span[1]) / 0.9))))

        center = pts.mean(axis=0)
        clusters.append(
            {
                "center_ned": [round(float(center[0]), 2), round(float(center[1]), 2), round(float(center[2]), 2)],
                "size_m": [round(float(span[0]), 2), round(float(span[1]), 2), round(float(span[2]), 2)],
                "points": len(pt_idxs),
                "est_persons": est_count,
            }
        )
    return clusters


class PointCloudCrowdMonitor:
    """
    3D-Punktwolken-Überwachung für Weihnachtsmärkte, Fußballstadien & Großveranstaltungen.
    Prüft 3D-Personendichte (2×2 m), Zufahrtsschutz (Fahrzeuge nahe/in Fußgängerzone) & Geofence.
    """

    def __init__(
        self,
        pedestrian_zone_ned: Tuple[float, float, float, float] = (5.0, 32.0, -5.0, 3.0),
        vehicle_buffer_m: float = 10.0,
    ) -> None:
        # NED-Bounds (x_min, x_max, y_min, y_max) der geschützten Fußgänger-/Marktzone
        self.pedestrian_zone_ned = pedestrian_zone_ned
        self.vehicle_buffer_m = float(vehicle_buffer_m)

    def _dist_to_zone(self, x: float, y: float) -> float:
        x0, x1, y0, y1 = self.pedestrian_zone_ned
        dx = max(x0 - x, 0.0, x - x1)
        dy = max(y0 - y, 0.0, y - y1)
        return round(math.hypot(dx, dy), 2)

    def analyze_pointcloud(self, pc: Dict[str, np.ndarray], source_name: str = "live") -> Dict[str, Any]:
        xyz = pc["xyz"]
        labels = pc["label"]
        total_pts = int(len(xyz))

        # 1) Personen-Punkte (label in {1, 8}) clustern + 2×2 m 3D-Dichte-Heatmap berechnen
        p_mask = np.isin(labels, list(PERSON_LABELS))
        p_xyz = xyz[p_mask]
        person_clusters = voxel_cluster_3d(p_xyz, voxel_m=0.55, min_points=10, max_cluster_xy_m=15.0)
        est_persons_total = sum(c["est_persons"] for c in person_clusters)

        # 2×2 m Zellraster direkt aus 3D-Personenpunkten (0.25 m Sub-Voxel je Zelle -> robuste Dichte!)
        cells_2m: Dict[Tuple[int, int], set] = {}
        if len(p_xyz) > 0:
            gx = np.floor(p_xyz[:, 0] / 2.0).astype(np.int32)
            gy = np.floor(p_xyz[:, 1] / 2.0).astype(np.int32)
            sub_x = np.floor(p_xyz[:, 0] / 0.55).astype(np.int32)
            sub_y = np.floor(p_xyz[:, 1] / 0.55).astype(np.int32)
            for i in range(len(p_xyz)):
                cells_2m.setdefault((int(gx[i]), int(gy[i])), set()).add((int(sub_x[i]), int(sub_y[i])))

        heatmap_2m = []
        max_dens = 0.0
        for (cx_i, cy_i), sub_cells in cells_2m.items():
            # Jeder belegte 0.55m-Sub-Voxel ≈ 0.55–0.7 Personen (bei Draufsicht/Schrägsicht)
            est_p = max(1, int(round(len(sub_cells) * 0.65)))
            dens = round(est_p / 4.0, 2)
            max_dens = max(max_dens, dens)
            heatmap_2m.append(
                {
                    "cell_ned": [cx_i, cy_i],
                    "center_ned": [round((cx_i + 0.5) * 2.0, 1), round((cy_i + 0.5) * 2.0, 1)],
                    "est_persons": est_p,
                    "density_p_m2": dens,
                }
            )
        heatmap_2m.sort(key=lambda c: -c["density_p_m2"])

        # 2) Fahrzeug-Punkte (Zufahrtsschutz für Weihnachtsmarkt / Stadion!)
        v_mask = np.isin(labels, list(VEHICLE_LABELS))
        v_xyz = xyz[v_mask]
        v_labels = labels[v_mask]
        veh_clusters = voxel_cluster_3d(v_xyz, voxel_m=0.85, min_points=18, max_cluster_xy_m=14.0)

        alerts: List[Dict[str, Any]] = []
        risk = "NORMAL"

        for vc in veh_clusters:
            vx, vy, _vz = vc["center_ned"]
            d_zone = self._dist_to_zone(vx, vy)
            vc["dist_to_pedestrian_zone_m"] = d_zone
            if d_zone <= 0.1:
                risk = "CRITICAL"
                alerts.append(
                    {
                        "type": "VEHICLE_IN_PEDESTRIAN_ZONE",
                        "severity": "CRITICAL",
                        "center_ned": vc["center_ned"],
                        "message": f"3D-Zufahrtsschutz: Fahrzeug-Cluster direkt IN der geschützten Fußgängerzone bei NED ({vx}, {vy})!",
                    }
                )
            elif d_zone <= self.vehicle_buffer_m:
                if risk == "NORMAL":
                    risk = "WARNING"
                alerts.append(
                    {
                        "type": "VEHICLE_NEAR_ACCESS",
                        "severity": "WARNING",
                        "center_ned": vc["center_ned"],
                        "dist_m": d_zone,
                        "message": f"3D-Zufahrtsschutz: Fahrzeug-Cluster nur {d_zone:.1f} m vor der Absperrung/Marktzone.",
                    }
                )

        if max_dens >= 2.5:
            risk = "CRITICAL" if max_dens >= 4.0 else ("WARNING" if risk == "NORMAL" else risk)
            top = heatmap_2m[0]
            alerts.append(
                {
                    "type": "POINTCLOUD_HIGH_DENSITY",
                    "severity": "CRITICAL" if max_dens >= 4.0 else "WARNING",
                    "center_ned": top["center_ned"],
                    "density_p_m2": max_dens,
                    "message": f"3D-Punktwolke: Hohe Personendichte ({max_dens:.2f} P/m²) bei NED {top['center_ned']}.",
                }
            )

        # Klassen-Punktstatistik
        vals, cnts = np.unique(labels, return_counts=True)
        class_pts = {PLY_LABEL_NAMES.get(int(v), str(v)): int(c) for v, c in zip(vals, cnts)}

        return {
            "schema": "mavic_pointcloud_crowd_v1",
            "source": source_name,
            "analyzed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_points": total_pts,
            "person_points": int(p_mask.sum()),
            "vehicle_points": int(v_mask.sum()),
            "class_point_counts": class_pts,
            "person_cluster_count": len(person_clusters),
            "est_persons_3d": est_persons_total,
            "vehicle_cluster_count": len(veh_clusters),
            "max_density_p_m2": max_dens,
            "risk_level": risk,
            "alerts": alerts,
            "top_density_cells_2m": heatmap_2m[:8],
            "vehicle_clusters": veh_clusters[:8],
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="3D-PointCloud-Überwachung auf .ply-Punktwolken")
    ap.add_argument("--ply", type=Path, help="Einzelne .ply-Datei auswerten")
    ap.add_argument("--dir", type=Path, help="Ordner mit .ply-Dateien batch-auswerten")
    ap.add_argument("--out", type=Path, default=None, help="Optional: JSON-Report speichern")
    args = ap.parse_args()

    mon = PointCloudCrowdMonitor()
    results = []
    if args.ply:
        pc = load_augustus_ply(args.ply)
        results.append(mon.analyze_pointcloud(pc, source_name=args.ply.name))
    elif args.dir:
        for p in sorted(args.dir.glob("*.ply")):
            pc = load_augustus_ply(p)
            results.append(mon.analyze_pointcloud(pc, source_name=p.name))
    else:
        ap.error("Bitte --ply oder --dir angeben.")

    summary = {
        "files_analyzed": len(results),
        "total_alerts": sum(len(r["alerts"]) for r in results),
        "max_density_seen_p_m2": max((r["max_density_p_m2"] for r in results), default=0.0),
        "max_persons_3d_seen": max((r["est_persons_3d"] for r in results), default=0),
        "reports": results,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Report gespeichert: {args.out}")
    print(
        f"Ausgewertet: {summary['files_analyzed']} Punktwolken | "
        f"Max. 3D-Personen: {summary['max_persons_3d_seen']} | "
        f"Max. 3D-Dichte: {summary['max_density_seen_p_m2']:.2f} P/m² | "
        f"Alarme: {summary['total_alerts']}"
    )


if __name__ == "__main__":
    main()
