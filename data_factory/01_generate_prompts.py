"""Augustus Aerial - Structured Aerial Crowd, Head-PointCloud & PTZ-Pose Prompt Generator.

Generates deterministic, diverse, photorealistic SDXL prompt batches tailored
for Augustus Aerial's 3-model stack:
  - preset 'crowd_scene'     : Model 1 (YOLO-p2-seg scene/crowd/barriers/vehicles) + general aerial crowds
  - preset 'head_pointcloud' : Model 2 (YOLO11-p2 Head Detector for 3D per-person pointcloud)
  - preset 'pose_ptz_zoom'   : Model 3 (Situational YOLO-Pose / RTMPose on 8-15m PTZ zoom crops)

100% local & offline by default.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BASE_DIR / "prompts" / "batch_prompts.json"

CAMERA_PREFIX_AERIAL = (
    "raw unedited aerial drone photograph captured on DJI Mavic Pro 1/2.3-inch CMOS sensor, "
    "28mm equivalent wide-angle lens, natural dynamic range, subtle digital sharpness, "
    "documentary surveillance realism, authentic European architecture and clothing, "
    "no cinematic color grading"
)

CAMERA_PREFIX_PTZ_ZOOM = (
    "raw unedited elevated 4K PTZ security camera telephoto zoom still, "
    "mounted at 8 to 14 meters height, sharp natural focus on full human bodies and limbs, "
    "documentary surveillance realism, authentic European winter and event clothing, "
    "natural street lighting, no cinematic bokeh, no color grading"
)

NEGATIVE_PROMPT = (
    "3d render, CGI, unreal engine, video game, cartoon, anime, illustration, painting, "
    "oil painting, plastic skin, overly glossy, bokeh blur, tilt-shift miniature, "
    "fisheye distortion, watermark, text overlay, HUD, UI elements, timestamp text, "
    "bounding boxes, lowres, jpeg artifacts, deformed limbs, extra arms, extra legs, "
    "floating people, duplicate cloned faces, surreal, sci-fi, fantasy"
)

SCENARIOS_CROWD_SCENE: list[dict[str, Any]] = [
    {
        "id": "christmas_market_bottleneck",
        "label": "Weihnachtsmarkt Engstelle & Stau",
        "yolo_focus": ["head", "person", "barrier", "stall", "rescue_corridor"],
        "prompt": (
            "crowded German Christmas market in a historic cobblestone town square, "
            "rows of wooden market stalls with warm string lights and pine garlands, "
            "dense winter crowd in dark coats, jackets and beanies tightly packed "
            "in a narrow pedestrian bottleneck between two wooden booth rows, "
            "visible heads and shoulders from above"
        ),
    },
    {
        "id": "christmas_market_vehicle_approach",
        "label": "Weihnachtsmarkt Zufahrt & Fahrzeug-Fruehwarnung",
        "yolo_focus": ["car", "van", "truck", "person", "head", "barrier"],
        "prompt": (
            "approach street leading directly to a German Christmas market entrance, "
            "concrete security bollards and yellow metal crowd barriers across the road, "
            "a white delivery van and dark passenger car driving on the asphalt road "
            "toward the pedestrian zone where visitors in winter jackets are walking near the entrance"
        ),
    },
    {
        "id": "festival_stage_dense_crowd",
        "label": "Festival Hauptbuehne dichte Menge",
        "yolo_focus": ["head", "person", "barrier", "stage"],
        "prompt": (
            "wide aerial overview of a large outdoor music festival ground in front of an open-air stage, "
            "vast densely packed crowd of hundreds of small pedestrians standing shoulder to shoulder, "
            "hundreds of tiny distinct heads filling the open ground from high above, "
            "thin dark metal stage barrier line visible far below"
        ),
    },
    {
        "id": "blocked_emergency_exit",
        "label": "Blockierter Notausgang & Fluchtweg",
        "yolo_focus": ["head", "person", "barrier", "emergency_exit", "rescue_corridor"],
        "prompt": (
            "wide aerial view of a busy outdoor city event plaza surrounded by temporary metal event fences "
            "and a narrow emergency exit corridor between two barriers, "
            "dense crowd of dozens of pedestrians in jackets bottlenecked directly in front of the open gate, "
            "partially blocking the narrow paved escape pathway seen clearly from above"
        ),
    },
    {
        "id": "medical_lying_person_helper_circle",
        "label": "Medizinischer Notfall (Liegende Person + Helferkreis)",
        "yolo_focus": ["person", "lying_person", "head", "paramedic"],
        "prompt": (
            "busy European public plaza during an outdoor event, one person lying flat "
            "on the dark wet paving stones in the middle of a cleared small circular gap "
            "while three bystanders kneel and crouch beside them as a helper circle, "
            "surrounding pedestrians stopping and parting around the scene"
        ),
    },
    {
        "id": "counterflow_passage",
        "label": "Gegenstrom an Engpass / Ausgang",
        "yolo_focus": ["head", "person", "barrier", "rescue_corridor"],
        "prompt": (
            "narrow urban pedestrian passage flanked by stone buildings and metal crowd barriers, "
            "two dense opposing streams of people walking in opposite directions creating "
            "compression and congestion in the center of the corridor, clear asphalt margins"
        ),
    },
    {
        "id": "stadium_entry_queue",
        "label": "Stadion-Vorplatz Einlass & Einsatzkraefte",
        "yolo_focus": ["head", "person", "car", "van", "barrier"],
        "prompt": (
            "concrete forecourt outside a German football stadium before kickoff, "
            "dense queues of fans in dark jackets and scarves funneling through metal "
            "entry chutes, stewards in orange high-visibility vests, two parked police vans "
            "along the perimeter access lane"
        ),
    },
    {
        "id": "calm_normal_plaza",
        "label": "Normallage / Hard Negative (ruhiger Platz, freie Rettungsgasse)",
        "yolo_focus": ["head", "person", "car", "rescue_corridor"],
        "prompt": (
            "European inner-city pedestrian square during a calm public market day, "
            "sparse to moderate groups of pedestrians walking comfortably with generous "
            "space between people, wide unobstructed 4-meter central emergency access lane "
            "clearly visible across the stone pavement, calm everyday atmosphere"
        ),
    },
]

SCENARIOS_HEAD_POINTCLOUD: list[dict[str, Any]] = [
    {
        "id": "heads_winter_beanies_market",
        "label": "Koepfe Wintermuetzen & Kapuzen (Weihnachtsmarkt)",
        "yolo_focus": ["head", "person"],
        "prompt": (
            "overhead aerial view of 80 to 150 pedestrians walking across a German cobblestone square "
            "between wooden market booths, people wearing dark winter coats, wool beanies, hoods and caps, "
            "clearly distinguishable individual heads and shoulders from steep angle"
        ),
    },
    {
        "id": "heads_dense_festival_pit",
        "label": "Sehr dichte Kopf-Menge (Festival)",
        "yolo_focus": ["head"],
        "prompt": (
            "steep downward aerial view of a tightly packed outdoor concert crowd of hundreds of people "
            "standing close together on gravel and asphalt, varied hair colors, caps and jackets, "
            "every individual head cleanly visible from high above"
        ),
    },
    {
        "id": "heads_sparse_groups_plaza",
        "label": "Lockere Gruppen & Einzelpersonen (Referenz-Abstaende)",
        "yolo_focus": ["head", "person"],
        "prompt": (
            "clean steep aerial view of a wide German pedestrian plaza with 25 to 50 scattered pedestrians "
            "walking individually and in small clusters of 3 to 5 people across grey stone paving tiles, "
            "clear spacing between heads and visible ground around each person"
        ),
    },
    {
        "id": "heads_rain_umbrellas_partial",
        "label": "Regen, Schirme & Teilverdeckung (Hard Case)",
        "yolo_focus": ["head", "person"],
        "prompt": (
            "steep elevated aerial view of a crowded European city street in light rain, "
            "about half of the pedestrians holding dark umbrellas while the rest walk in hooded raincoats "
            "with visible heads, glistening wet cobblestones reflecting warm streetlights"
        ),
    },
    {
        "id": "heads_narrow_corridor_flow",
        "label": "Koepfe in schmaler Gasse / Absperrung",
        "yolo_focus": ["head", "person", "barrier"],
        "prompt": (
            "steep aerial drone photograph looking straight down onto a 6-meter wide event walkway "
            "bounded by steel crowd barriers, steady stream of 60 pedestrians walking shoulder to shoulder "
            "through the corridor, crisp head contours against dark asphalt"
        ),
    },
    {
        "id": "heads_mixed_vehicles_pedestrians",
        "label": "Koepfe neben Einsatzfahrzeugen & Absperrungen",
        "yolo_focus": ["head", "person", "car", "van"],
        "prompt": (
            "steep elevated aerial view of a European event entrance road where 40 pedestrians walk "
            "alongside parked white utility vans, emergency vehicles and concrete bollards, "
            "clear contrast between small pedestrian heads and vehicle roofs"
        ),
    },
]

SCENARIOS_POSE_PTZ_ZOOM: list[dict[str, Any]] = [
    {
        "id": "pose_lying_person_pavement",
        "label": "Liegende Person auf Pflaster (Notfall)",
        "yolo_focus": ["person", "lying_person", "pose_keypoints"],
        "prompt": (
            "clear telephoto surveillance view of an unconscious person lying flat on their side "
            "on dark cobblestone pavement during an outdoor European event, full body, head, torso, "
            "arms and legs clearly visible on the ground, several pedestrians walking past 3 meters away "
            "in winter coats"
        ),
    },
    {
        "id": "pose_helper_circle_crouching",
        "label": "Helferkreis hockend/kniend um liegende Person",
        "yolo_focus": ["person", "lying_person", "crouching_helper", "pose_keypoints"],
        "prompt": (
            "elevated telephoto camera view of one person lying flat on a public plaza pavement "
            "while two bystanders kneel and crouch directly beside them checking on them and a third "
            "person stands nearby holding a phone to call emergency services, full human postures and "
            "limbs clearly visible in a small open gap in the winter crowd"
        ),
    },
    {
        "id": "pose_slumped_collapsed_barrier",
        "label": "Zusammengesunkene Person an Absperrung / Wand",
        "yolo_focus": ["person", "slumped_person", "pose_keypoints"],
        "prompt": (
            "elevated security zoom view of a person slumped down sitting heavily on the wet curb "
            "leaning hunched forward against a metal crowd barrier with head dropped between knees, "
            "full seated hunched posture clearly visible, evening market visitors walking nearby"
        ),
    },
    {
        "id": "pose_scuffle_confrontation",
        "label": "Gerangel / koerperliche Auseinandersetzung + Ringbildung",
        "yolo_focus": ["person", "scuffle", "pose_keypoints"],
        "prompt": (
            "elevated security camera zoom view of a physical altercation between two men in dark winter "
            "jackets grabbing and pushing each other with raised arms in an outdoor pedestrian square, "
            "a third person stepping between them trying to separate them while surrounding bystanders "
            "step back forming a small ring, crisp full-body limbs and stances"
        ),
    },
    {
        "id": "pose_running_panic_flight",
        "label": "Ploetzliches Rennen / Fluchtbewegung",
        "yolo_focus": ["person", "running_person", "pose_keypoints"],
        "prompt": (
            "elevated telephoto surveillance view of 8 to 12 pedestrians suddenly running fast in the same "
            "direction across a wide European cobblestone street, clear running strides, leaning torsos "
            "and bent swinging arms fully visible, urgent crowd dispersal movement"
        ),
    },
    {
        "id": "pose_normal_standing_walking",
        "label": "Normallage Stehen/Gehen/Sitzen (Hard Negative)",
        "yolo_focus": ["person", "pose_keypoints"],
        "prompt": (
            "elevated telephoto surveillance view of 10 ordinary pedestrians in European winter jackets "
            "standing calmly chatting in small groups, walking casually across cobblestones, and two people "
            "sitting normally on a wooden bench near a market stall, relaxed everyday body postures"
        ),
    },
]

VIEWPOINTS_AERIAL: list[dict[str, str]] = [
    {
        "id": "drone_high_oblique",
        "desc": "high oblique drone camera from 40 meters altitude looking down at 65 degree angle",
    },
    {
        "id": "drone_mid_oblique",
        "desc": "elevated drone camera from 22 meters altitude looking down at 50 degree angle, crisp head details",
    },
    {
        "id": "drone_nadir",
        "desc": "near top-down vertical aerial drone view from 30 meters altitude looking straight down at 85 degrees",
    },
    {
        "id": "mast_fixed_4k",
        "desc": "high-mounted fixed 4K surveillance mast camera at 12 meters height angled downward at 35 degrees",
    },
]

VIEWPOINTS_HEAD_STEEP: list[dict[str, str]] = [
    {
        "id": "steep_20m_60deg",
        "desc": "aerial drone camera at 20 meters altitude tilted downward at 60 degrees, razor-sharp individual heads",
    },
    {
        "id": "steep_30m_70deg",
        "desc": "aerial drone camera at 30 meters altitude tilted downward at 70 degrees, clear top-of-head silhouettes",
    },
    {
        "id": "nadir_25m_85deg",
        "desc": "vertical top-down nadir drone view from 25 meters altitude looking straight down at 85 degrees",
    },
    {
        "id": "nadir_40m_80deg",
        "desc": "high top-down drone view from 40 meters altitude at 80 degree angle covering wide crowd area",
    },
]

VIEWPOINTS_PTZ_ZOOM: list[dict[str, str]] = [
    {
        "id": "ptz_8m_25deg",
        "desc": "elevated PTZ camera zoom crop from 8 meters distance looking down at 25 degree angle, large clear full-body figures",
    },
    {
        "id": "ptz_11m_32deg",
        "desc": "elevated 4K PTZ zoom view from 11 meters distance looking down at 32 degree angle, crisp arms legs and head pose",
    },
    {
        "id": "ptz_14m_38deg",
        "desc": "mast-mounted security PTZ telephoto crop from 14 meters distance angled downward at 38 degrees",
    },
    {
        "id": "drone_zoom_15m_40deg",
        "desc": "low-hovering drone telephoto zoom frame from 15 meters distance at 40 degree downward angle",
    },
]

LIGHTING_WEATHER: list[dict[str, str]] = [
    {
        "id": "night_warm_lights",
        "desc": "winter night lighting, warm amber sodium streetlights and fairy lights, realistic slight high-ISO sensor grain",
    },
    {
        "id": "night_wet_rain",
        "desc": "rainy night, wet glistening cobblestones reflecting warm streetlamps and vehicle headlights, light rain streaks",
    },
    {
        "id": "dusk_blue_hour",
        "desc": "cold blue-hour dusk twilight, dim ambient sky with glowing market lights and headlights switching on",
    },
    {
        "id": "overcast_day",
        "desc": "flat overcast European winter daylight, soft diffused shadows, cool natural colors, muted contrast",
    },
    {
        "id": "bright_sun_shadows",
        "desc": "crisp late afternoon sunlight casting long distinct pedestrian shadows across the pavement",
    },
    {
        "id": "light_haze_fog",
        "desc": "evening light mist and mild haze softly diffusing floodlights and distant structures",
    },
]

PRESETS: dict[str, dict[str, Any]] = {
    "crowd_scene": {
        "prefix": CAMERA_PREFIX_AERIAL,
        "scenarios": SCENARIOS_CROWD_SCENE,
        "viewpoints": VIEWPOINTS_AERIAL,
    },
    "head_pointcloud": {
        "prefix": CAMERA_PREFIX_AERIAL,
        "scenarios": SCENARIOS_HEAD_POINTCLOUD,
        "viewpoints": VIEWPOINTS_HEAD_STEEP,
    },
    "pose_ptz_zoom": {
        "prefix": CAMERA_PREFIX_PTZ_ZOOM,
        "scenarios": SCENARIOS_POSE_PTZ_ZOOM,
        "viewpoints": VIEWPOINTS_PTZ_ZOOM,
    },
}

# Backwards compatibility aliases
SCENARIOS = SCENARIOS_CROWD_SCENE
VIEWPOINTS = VIEWPOINTS_AERIAL


def build_prompt_batch(
    count: int,
    seed: int = 42,
    preset: str = "crowd_scene",
    scenarios_filter: list[str] | None = None,
    width: int = 1024,
    height: int = 576,
) -> list[dict[str, Any]]:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(PRESETS)}")

    cfg = PRESETS[preset]
    prefix: str = cfg["prefix"]
    scenarios_pool: list[dict[str, Any]] = cfg["scenarios"]
    viewpoints_pool: list[dict[str, str]] = cfg["viewpoints"]

    rng = random.Random(seed)
    active_scenarios = [
        s for s in scenarios_pool if not scenarios_filter or s["id"] in scenarios_filter
    ]
    if not active_scenarios:
        raise ValueError(f"No matching scenarios for filter: {scenarios_filter}")

    combos = list(itertools.product(active_scenarios, viewpoints_pool, LIGHTING_WEATHER))
    rng.shuffle(combos)

    ordered: list[tuple[dict[str, Any], dict[str, str], dict[str, str]]] = []
    by_scen: dict[str, list[tuple[dict[str, Any], dict[str, str], dict[str, str]]]] = {
        s["id"]: [] for s in active_scenarios
    }
    for c in combos:
        by_scen[c[0]["id"]].append(c)

    idx = 0
    while len(ordered) < count:
        added_any = False
        for s in active_scenarios:
            pool = by_scen[s["id"]]
            if not pool:
                continue
            ordered.append(pool[idx % len(pool)])
            added_any = True
            if len(ordered) >= count:
                break
        if not added_any:
            break
        idx += 1

    id_prefix = "aug" if preset == "crowd_scene" else ("head" if preset == "head_pointcloud" else "pose")
    entries: list[dict[str, Any]] = []
    for i, (scen, vp, lw) in enumerate(ordered):
        img_seed = rng.randint(100_000, 2_147_000_000)
        positive = f"{prefix}, {vp['desc']}, {scen['prompt']}, {lw['desc']}"
        entries.append(
            {
                "id": f"{id_prefix}_{i:04d}_{scen['id']}_{vp['id']}_{lw['id']}",
                "index": i,
                "preset": preset,
                "scenario_id": scen["id"],
                "scenario_label": scen["label"],
                "viewpoint_id": vp["id"],
                "lighting_id": lw["id"],
                "yolo_focus": scen["yolo_focus"],
                "seed": img_seed,
                "width": width,
                "height": height,
                "positive_prompt": positive,
                "negative_prompt": NEGATIVE_PROMPT,
            }
        )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate structured Augustus Aerial SDXL training prompt batches."
    )
    parser.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        default="crowd_scene",
        help="Target model preset: crowd_scene (Model 1), head_pointcloud (Model 2), pose_ptz_zoom (Model 3).",
    )
    parser.add_argument("--count", type=int, default=48, help="Number of prompts to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--width", type=int, default=1024, help="Image width (1024 recommended for 16:9).")
    parser.add_argument("--height", type=int, default=576, help="Image height (576 = 16:9 Mavic aspect).")
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional scenario IDs to include.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSON file path.")
    args = parser.parse_args()

    batch = build_prompt_batch(
        count=args.count,
        seed=args.seed,
        preset=args.preset,
        scenarios_filter=args.scenarios,
        width=args.width,
        height=args.height,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.1",
        "project": "Augustus Aerial Data Factory",
        "preset": args.preset,
        "count": len(batch),
        "seed": args.seed,
        "resolution": [args.width, args.height],
        "items": batch,
    }
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Generated {len(batch)} '{args.preset}' prompts -> {args.out}")
    scen_counts: dict[str, int] = {}
    for item in batch:
        scen_counts[item["scenario_id"]] = scen_counts.get(item["scenario_id"], 0) + 1
    for sid, cnt in sorted(scen_counts.items()):
        print(f"  - {sid}: {cnt}")


if __name__ == "__main__":
    main()
