#!/usr/bin/env python3
"""
Feingranulare 20-Klassen Luftbild-Taxonomie (WP 1, 3 Gruppen) — Single Source of Truth
für Auto-Labeling (`generate_synth_dataset.py`), VisDrone-Konvertierung und P2-Seg-Training.
"""

from typing import Dict, List, Tuple

AERIAL_CLASSES: List[str] = [
    # Gruppe 1: Dynamische Objekte (0..7 — 100% abwärtskompatibel zu v5/AirSim)
    "person",
    "car",
    "van",
    "truck",
    "tractor_machinery",
    "bicycle_motorcycle",
    "wildlife_large",
    "wildlife_small",
    # Gruppe 2: Vertikale Kern-Hindernisse (8..14 — 100% abwärtskompatibel)
    "building_roof",
    "building_wall",
    "power_pole",
    "pylon",
    "fence_wall",
    "tree_single",
    "forest_edge",
    # Gruppe 3: Begehbare & befahrbare Kernflächen (15..19 — 100% abwärtskompatibel)
    "road_paved",
    "dirt_track",
    "open_field",
    "water_body",
    "terrain_anomaly",
    # Gruppe 4: Feingranulare Architektur-, Infrastruktur- & Luftbild-Klassen (20..37 — v6)
    "window",
    "door",
    "swimming_pool",
    "bush_hedge",
    "bald_tree",
    "gravel_surface",
    "courtyard_plaza",
    "power_line",
    "landing_pad",
    "obstacle_generic",
    "boat_ship",
    "drone_uav",
    "bridge",
    "storage_tank",
    "sports_field",
    "aircraft_heli",
    "roundabout",
    "harbor_dock",
]

CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(AERIAL_CLASSES)}

# AirSim Segmentation ObjectIDs (1..20 -> Klasse 0..19; ID 0 = Hintergrund/Himmel)
CLASS_TO_SEG_ID: Dict[str, int] = {name: i + 1 for i, name in enumerate(AERIAL_CLASSES)}
SEG_ID_TO_CLASS_ID: Dict[int, int] = {i + 1: i for i in range(len(AERIAL_CLASSES))}

# Standard-Regex-Mapping für AirSimNH Unreal StaticMesh-/Actor-Namen (Reihenfolge: erst grob, dann spezifisch!)
AIRSIM_NH_REGEX_RULES: List[Tuple[str, str]] = [
    # Flächen
    (r".*(landscape|terrain|ground|grass|lawn|field|meadow|yard|garden|thickweeds).*", "open_field"),
    (r".*(road|asphalt|street|driveway|sidewalk|pavement|curb|crosswalk|parking|intersection).*", "road_paved"),
    (r".*(dirt|gravel|trail|mud|path).*", "dirt_track"),
    (r".*(water|lake|pond|pool|river).*", "water_body"),
    (r".*(rock|boulder|debris|crater|pile|stump|garbage).*", "terrain_anomaly"),
    # Vertikale Hindernisse
    (r".*(house|building|apartment|office|garage|porch|shed|chimney|wall|brick|siding|window|door|cladding|shutters|veranda|stairs|drain).*", "building_wall"),
    (r".*(roof|shingle|gable|gutter|awning|vent).*", "building_roof"),
    (r".*(fence|hedge|gate|railing|wall_garden|brickwall|banister|barrier).*", "fence_wall"),
    (r".*(tree|birch|oak|pine|maple|spruce|fir|cypress|palm|bush|shrub|foliage|planter).*", "tree_single"),
    (r".*(forest|woods|treeline).*", "forest_edge"),
    (r".*(pole|lamp|street_light|streetlight|utility|post|sign|mailbox|hydrant|power|^sl_).*", "power_pole"),
    (r".*(pylon|tower|mast|antenna).*", "pylon"),
    # Dynamische Objekte
    (r".*(car|sedan|suv|coupe|hatchback|vehicle|jeep|taxi|police).*", "car"),
    (r".*(van|minivan|camper|rv).*", "van"),
    (r".*(truck|pickup|lorry|trailer|bus).*", "truck"),
    (r".*(tractor|excavator|mower|forklift).*", "tractor_machinery"),
    (r".*(bike|bicycle|motorcycle|scooter|moped).*", "bicycle_motorcycle"),
    (r".*(person|pedestrian|human|man|woman|walker|character).*", "person"),
    (r".*(deer|horse|cow|elk|bear|animal_large).*", "wildlife_large"),
    (r".*(dog|cat|bird|fox|rabbit|squirrel|animal_small).*", "wildlife_small"),
]

# VisDrone-2019-DET Klassen-ID -> unsere 20-Klassen-ID
# VisDrone: 1:pedestrian, 2:people, 3:bicycle, 4:car, 5:van, 6:truck, 7:tricycle, 8:awning-tricycle, 9:bus, 10:motor
VISDRONE_TO_AERIAL: Dict[int, int] = {
    1: CLASS_TO_ID["person"],
    2: CLASS_TO_ID["person"],
    3: CLASS_TO_ID["bicycle_motorcycle"],
    4: CLASS_TO_ID["car"],
    5: CLASS_TO_ID["van"],
    6: CLASS_TO_ID["truck"],
    7: CLASS_TO_ID["bicycle_motorcycle"],
    8: CLASS_TO_ID["bicycle_motorcycle"],
    9: CLASS_TO_ID["truck"],
    10: CLASS_TO_ID["bicycle_motorcycle"],
}
