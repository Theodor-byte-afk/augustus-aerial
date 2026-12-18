#!/usr/bin/env python3
"""
Augustus Aerial – Multi-Szenario-Generator für Weihnachtsmarkt, Fußballstadion & Demo
======================================================================================
Spawnt nacheinander drei realistische Großveranstaltungs-Szenen direkt in AirSimNH
und ruft Claudes `augustus_simdata.py` auf, um pixel-exakte Trainingsdaten zu erzeugen:
  - YOLO-Boxen (`det/`) & YOLO-Segmentierungspolygone (`seg/`), 8 Klassen
  - Gelabelte 3D-Punktwolken (`pointclouds/*.ply`) in Welt-NED mit Farbe, Klasse & Instanz-ID
  - Metadaten (`meta.jsonl`) inkl. Tageszeit, Wetter, Pose & Objektzahlen

Szenarien:
  1. weihnachtsmarkt : Buden-Reihen, Zäune, Schnee/Nebel, Dämmerung/Nacht (17–23h), 45 Besucher, Zufahrtsschutz
  2. stadion_zugang  : Einlass-Schleusen, Fan-Busse, Polizei, Rettungswagen, 52 Personen, Tag/Regen/Nebel
  3. demo_korridor   : Kreuzungs-Korridor, Engstelle + Seitengruppen, 48 Personen, gemischtes Wetter

Aufruf:
  python training/generate_event_pointcloud_dataset.py --out dataset/augustus_events_sim --per-scene 80
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import airsim


def _cleanup_prefix(c: airsim.MultirotorClient, prefixes: Tuple[str, ...] = ("EvScene_", "Crowd", "Dyn")) -> int:
    removed = 0
    for p in prefixes:
        try:
            objs = c.simListSceneObjects(f"{p}.*")
        except Exception:
            objs = []
        for o in objs:
            try:
                if c.simDestroyObject(o):
                    removed += 1
            except Exception:
                pass
    return removed


def _spawn_scene(c: airsim.MultirotorClient, scene: str, seed: int) -> Tuple[Tuple[float, float], List[str]]:
    """Spawnt realistische Props + Menschenmenge + Einsatz-/Zufahrtsfahrzeuge für die jeweilige Szene."""
    rng = random.Random(seed)
    scale = airsim.Vector3r(1.0, 1.0, 1.0)
    spawned: List[str] = []

    def _add(name: str, asset: str, x: float, y: float, z: float, yaw_deg: float) -> None:
        r = c.simSpawnObject(
            name,
            asset,
            airsim.Pose(airsim.Vector3r(x, y, z), airsim.to_quaternion(0.0, 0.0, math.radians(yaw_deg))),
            scale,
            physics_enabled=False,
        )
        if r:
            spawned.append(str(r))

    center = (18.0, -1.0)

    if scene == "weihnachtsmarkt":
        # Marktbuden-Gasse + Tische + Absperrungen + Zufahrtsschutz (Polizei/Rettungswagen/Bus)
        for i, bx in enumerate([8.0, 14.5, 21.0, 27.5]):
            _add(f"EvScene_StallW_{i}", "Car_Porch_Prefab_01", bx, -5.8, 0.2, 0.0)
            _add(f"EvScene_StallE_{i}", "Car_Porch_Prefab_01", bx, 3.8, 0.2, 180.0)
            _add(f"EvScene_Table_{i}", "table_01", bx, -3.5 if i % 2 == 0 else 1.6, 0.2, 0.0)
        for i, fx in enumerate([4.5, 32.0]):
            _add(f"EvScene_FenceL_{i}", "Fence_01", fx, -3.2, 0.2, 0.0)
            _add(f"EvScene_FenceR_{i}", "Fence_01", fx, 1.2, 0.2, 0.0)
        # Zufahrtsschutz & Einsatzfahrzeuge
        _add("EvScene_Police_1", "Vehicle_Police_ISM", 2.0, -1.8, 0.2, 65.0)
        _add("EvScene_Amb_1", "Ambulance_Truck_FixedTransforms", 35.5, 0.8, 0.2, 180.0)
        _add("EvScene_SUV_1", "009_SUV_ISM_NewMat", -4.0, 0.5, 0.2, 0.0)
        _add("EvScene_Hatch_1", "006_Hatchback_ISM_NewMat", 40.0, -2.5, 0.2, 180.0)
        # 45 Marktbesucher (Cluster vor Buden + enger Mittelgang)
        for i in range(45):
            if i < 30:
                x = rng.uniform(7.5, 29.0)
                y = rng.uniform(-3.6, 1.9)
            elif i < 40:
                # Verdichtung am Glühweinstand / Eingang
                x = rng.gauss(16.0, 2.2)
                y = rng.gauss(-1.0, 1.1)
            else:
                # Zugangsgruppe am Rand
                x = rng.uniform(2.5, 7.0)
                y = rng.uniform(-3.5, 2.0)
            _add(f"EvScene_Crowd_{i:02d}", "BicycleMan", x, y, 0.2, rng.uniform(-180.0, 180.0))

    elif scene == "stadion_zugang":
        # Stadion-Einlassschleusen + Fan-Busse + Einsatzfahrzeuge + 52 Fans
        for i, fx in enumerate([16.0, 19.0, 22.0, 25.0]):
            _add(f"EvScene_GateW_{i}", "Fence_01", fx, -4.4, 0.2, 90.0)
            _add(f"EvScene_GateE_{i}", "Fence_01", fx, 2.3, 0.2, 90.0)
        _add("EvScene_Bus_1", "Schoolbus_Small_FixedTransforms", 36.0, 0.6, 0.2, 180.0)
        _add("EvScene_Bus_2", "Schoolbus_Small_FixedTransforms", -3.0, -2.6, 0.2, 0.0)
        _add("EvScene_Police_1", "Vehicle_Police_ISM", 31.0, -3.2, 0.2, 165.0)
        _add("EvScene_Police_2", "Vehicle_Police_ISM", 6.0, 2.2, 0.2, 15.0)
        _add("EvScene_Amb_1", "Ambulance_Truck_FixedTransforms", 32.5, 2.5, 0.2, 180.0)
        _add("EvScene_Truck_1", "boxtruck_WithHeadlights_boxtruck_fixedtransforms_LOD0", 2.0, -14.0, 0.2, 90.0)
        for i in range(52):
            if i < 34:
                # Dichte Engstelle vor den Einlass-Schleusen
                x = rng.gauss(18.5, 4.2)
                y = rng.uniform(-3.8, 1.8)
            else:
                # Zuströmende Fans vom Bus-Parkplatz
                x = rng.uniform(7.0, 31.0)
                y = rng.uniform(-4.0, 2.0)
            _add(f"EvScene_Crowd_{i:02d}", "BicycleMan", max(6.5, min(33.0, x)), y, 0.2, rng.uniform(-35.0, 35.0))

    else:  # demo_korridor (zentrale 4-Wege-Kreuzung + Hauptzug + Seitengruppe)
        center = (8.0, -1.0)
        for i, fy in enumerate([-6.5, 4.5]):
            _add(f"EvScene_CrossFence_{i}", "Fence_01", 12.0, fy, 0.2, 0.0)
        _add("EvScene_Police_1", "Vehicle_Police_ISM", 26.0, -2.5, 0.2, 180.0)
        _add("EvScene_Police_2", "Vehicle_Police_ISM", -10.0, 0.6, 0.2, 0.0)
        _add("EvScene_Amb_1", "Ambulance_Truck_FixedTransforms", -1.2, 16.0, 0.2, -90.0)
        _add("EvScene_Car_1", "Car_01", 2.2, -16.0, 0.2, 0.0)
        _add("EvScene_SUV_1", "009_SUV_ISM_NewMat", 22.0, 1.5, 0.2, 180.0)
        for i in range(48):
            if i < 38:
                # Haupt-Versammlungszug über die zentrale Kreuzung
                x = rng.uniform(-4.0, 22.0)
                y = rng.uniform(-3.8, 1.8)
            else:
                # Seitengruppe außerhalb der Hauptzone (Geofence-Testdaten!)
                x = rng.uniform(-2.0, 3.0)
                y = rng.uniform(6.0, 14.0)
            _add(f"EvScene_Crowd_{i:02d}", "BicycleMan", x, y, 0.2, rng.uniform(-180.0, 180.0))

    return center, spawned


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-Szenario YOLO + 3D-PointCloud Datengenerator in AirSimNH")
    ap.add_argument("--out", default="dataset/augustus_events_sim")
    ap.add_argument("--per-scene", type=int, default=80, help="Frames pro Szenario (x3 Szenarien)")
    ap.add_argument("--pc-every", type=int, default=4, help="3D-Punktwolke (.ply) jedes N-te Bild")
    ap.add_argument("--vehicle", default="MavicSim")
    ap.add_argument("--camera", default="front_center")
    args = ap.parse_args()

    out_dir = Path(args.out)
    classmap = Path(__file__).resolve().parent / "classmap_airsimnh.json"
    simdata_py = Path(__file__).resolve().parent / "augustus_simdata.py"

    c = airsim.MultirotorClient()
    c.confirmConnection()
    c.enableApiControl(True, args.vehicle)

    scenes = [
        ("weihnachtsmarkt", [17, 19, 21, 23], 101),
        ("stadion_zugang", [10, 13, 15, 17, 20], 202),
        ("demo_korridor", [9, 12, 15, 18, 21], 303),
    ]

    try:
        for s_name, hours, seed in scenes:
            print(f"\n=== SZENE: {s_name} ({args.per_scene} Frames) ===", flush=True)
            _cleanup_prefix(c)
            center, spawned = _spawn_scene(c, s_name, seed)
            print(f"Gespawnt: {len(spawned)} 3D-Objekte rund um Zentrum {center}", flush=True)
            # Drohne auf Event-Zentrum setzen -> augustus_simdata nutzt das als Home-Punkt für --focus-center!
            c.simSetVehiclePose(
                airsim.Pose(airsim.Vector3r(center[0], center[1], -18.0), airsim.to_quaternion(0.0, 0.0, 0.0)),
                True,
                args.vehicle,
            )
            cmd = [
                sys.executable,
                str(simdata_py),
                "--out", str(out_dir),
                "--frames", str(args.per_scene),
                "--radius", "28",
                "--alt", "11", "38",
                "--pitch", "-88", "-32",
                "--hours", *[str(h) for h in hours],
                "--env-every", "10",
                "--pc-every", str(args.pc_every),
                "--pc-stride", "3",
                "--camera", args.camera,
                "--vehicle", args.vehicle,
                "--classmap", str(classmap),
                "--tag", s_name[:5],
                "--seed", str(seed),
                "--settle", "0.12",
                "--focus-center",
            ]
            subprocess.run(cmd, check=True)
    finally:
        _cleanup_prefix(c)
        c.simEnableWeather(False)

    # Statistik ausgeben
    meta_p = out_dir / "meta.jsonl"
    if meta_p.exists():
        metas = [json.loads(l) for l in meta_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        totals = {}
        for m in metas:
            for k, v in m.get("counts", {}).items():
                totals[k] = totals.get(k, 0) + v
        plys = list((out_dir / "pointclouds").glob("*.ply"))
        print(f"\n=== FERTIG: {len(metas)} Bilder, {len(plys)} gelabelte 3D-Punktwolken (.ply) ===")
        print("Gesamt-Instanzen:", {k: v for k, v in totals.items() if v > 0})


if __name__ == "__main__":
    main()
