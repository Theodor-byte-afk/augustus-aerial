#!/usr/bin/env python3
"""
Prüft alle realen Unreal-Mesh-/Objektnamen in AirSimNH (`simListSceneObjects`)
und verifiziert gleichzeitig die neuen Mavic-Pro-Digital-Twin-Sensoren
(`FrontStereoRangefinder` & `DownwardUltrasonic`).
"""

import re
import time
from collections import Counter

import airsim

from taxonomy import AIRSIM_NH_REGEX_RULES


def main() -> None:
    client = airsim.MultirotorClient()
    for _ in range(15):
        try:
            client.confirmConnection()
            break
        except Exception:
            time.sleep(1.0)

    # 1) Digital Twin Sensoren prüfen
    for name in ("FrontStereoRangefinder", "DownwardUltrasonic"):
        try:
            d = client.getDistanceSensorData(distance_sensor_name=name, vehicle_name="MavicSim")
            print(f"Sensor {name}: dist={d.distance:.2f} m (min={d.min_distance}, max={d.max_distance})")
        except Exception as exc:
            print(f"Sensor {name}: FEHLER {exc}")

    # 2) Kameraauflösung prüfen (muss 1280x720 sein!)
    imgs = client.simGetImages(
        [airsim.ImageRequest("front_center", airsim.ImageType.Scene, False, False)],
        vehicle_name="MavicSim",
    )
    if imgs:
        print(f"Kamera front_center: {imgs[0].width}x{imgs[0].height}")

    # 3) Alle Szene-Objektnamen auslesen & gegen Taxonomie-Regex testen
    objs = client.simListSceneObjects(".*")
    print(f"Gesamt-Objekte in AirSimNH: {len(objs)}")
    matched = Counter()
    unmatched_prefixes = Counter()
    for name in objs:
        cls_hit = None
        for pat, cls_name in AIRSIM_NH_REGEX_RULES:
            if re.match(pat, name, flags=re.IGNORECASE):
                cls_hit = cls_name
        if cls_hit:
            matched[cls_hit] += 1
        else:
            prefix = re.split(r"[\d_]+", name)[0] or name[:16]
            unmatched_prefixes[prefix] += 1

    print("\n--- Gemappte Klassen in AirSimNH ---")
    for k, v in matched.most_common():
        print(f"  {k:20s}: {v}")
    print("\n--- Top-20 nicht gemappte Präfixe (zur Verfeinerung) ---")
    for k, v in unmatched_prefixes.most_common(20):
        print(f"  {k:24s}: {v}")


if __name__ == "__main__":
    main()
