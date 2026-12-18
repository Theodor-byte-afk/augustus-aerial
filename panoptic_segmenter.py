#!/usr/bin/env python3
"""
Panoptic Dense Scene Segmenter (`panoptic_segmenter.py`) auf AMD DirectML GPU.

- Korrigiertes ADE20K-Mapping:
  * Pflanzen/Sträucher/Hecken (`plant`, `flower`) -> `vegetation` (NICHT mehr `fence_wall`!)
  * Rasen/Erde/Felder (`grass`, `earth`, `field`, `hill`) -> `open_field`
  * `fence_wall` strikt NUR noch für echte Zäune & Geländer (`fence`, `railing`)
  * Konturen unter `1500 px²` (bezogen auf 1280×720) werden verworfen!
- Trennung Fläche vs. Objekt:
  * Flächen (`road_paved`, `open_field`, `vegetation`, `fence_wall`, `dirt_track`, `water_body`)
    liefern eine dichte `aerial_map` fürs stationäre **0,5 m 2D-Belegungsgitter** in `world_model_3d.py`
    (KEINE flackernden Objekt-Tracker-IDs mehr!).
  * Nur echte diskrete Groß-Hindernisse (`building_wall`, `tree_single`, `power_pole`, `pylon`)
    werden als diskrete 3D-Landmarks an den World-Space-Tracker übergeben.
"""

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from depth_estimator import DML_GPU_LOCK

try:
    import onnxruntime as ort
except Exception:
    ort = None  # type: ignore

logger = logging.getLogger("panoptic_segmenter")

# ADE20K (0..149) -> saubere Luftbild-Taxonomie (ID 2 = sky wird bewusst IGNORIERT!)
ADE20K_TO_AERIAL: Dict[int, str] = {
    # Begehbare & befahrbare Flächen -> 2D-Semantik-Belegungsgitter (0.5 m)
    6: "road_paved",       # road
    11: "road_paved",      # sidewalk
    54: "road_paved",      # runway
    61: "road_paved",      # bridge
    52: "dirt_track",      # path
    91: "dirt_track",      # dirt track
    46: "dirt_track",      # sand
    9: "open_field",       # grass
    13: "open_field",      # earth / ground
    29: "open_field",      # field
    68: "open_field",      # hill
    17: "vegetation",      # plant / bush / hedge (NICHT fence_wall!)
    66: "vegetation",      # flower / shrub
    21: "water_body",      # water
    26: "water_body",      # sea
    60: "water_body",      # river
    109: "water_body",     # swimming pool
    128: "water_body",     # lake
    34: "terrain_anomaly", # rock
    16: "terrain_anomaly", # mountain
    # Echte Zäune/Geländer (ausschließlich echte Zäune -> 2D-Belegungsgitter)
    32: "fence_wall",      # fence
    38: "fence_wall",      # railing
    # Diskrete 3D-Großhindernisse -> persistente World-Space 3D-Landmarks (mit Dach-Zielpunkt bei building_wall!)
    4: "tree_single",      # tree
    72: "tree_single",     # palm
    0: "building_wall",    # wall
    1: "building_wall",    # building
    25: "building_wall",   # house
    48: "building_wall",   # skyscraper
    79: "building_wall",   # hovel / shed
    86: "building_wall",   # awning
    84: "pylon",           # tower
    87: "power_pole",      # streetlight
    93: "power_pole",      # pole
    43: "power_pole",      # signboard
    136: "power_pole",     # traffic light
    # Dynamische Klassen (primär über YOLO11s-seg)
    12: "person",
    20: "car",
    80: "truck",
    83: "truck",
    102: "van",
    116: "bicycle_motorcycle",
    127: "bicycle_motorcycle",
    126: "wildlife_large",
}

CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "road_paved": (175, 145, 95),
    "dirt_track": (85, 145, 185),
    "open_field": (65, 175, 90),
    "vegetation": (50, 200, 125),
    "water_body": (235, 175, 45),
    "terrain_anomaly": (75, 125, 175),
    "tree_single": (40, 225, 105),
    "forest_edge": (35, 190, 95),
    "fence_wall": (80, 190, 225),
    "building_wall": (80, 125, 245),
    "building_roof": (65, 95, 235),
    "power_pole": (230, 85, 245),
    "pylon": (210, 60, 255),
    "car": (255, 195, 55),
    "van": (255, 175, 55),
    "truck": (245, 145, 55),
    "person": (60, 245, 150),
    "bicycle_motorcycle": (120, 235, 255),
    "wildlife_large": (60, 180, 255),
    "wildlife_small": (90, 210, 255),
}

# NUR diese diskreten Groß-Hindernisse werden als 3D-Objekt-Landmarks extrahiert (Flächen gehen ins 2D-Grid!)
DISCRETE_OBSTACLE_CLASSES = {"building_wall", "tree_single", "power_pole", "pylon"}


class PanopticSegmenter:
    """DirectML-GPU SegFormer-B0 ADE20K -> 2D-Semantik-Grid (Flächen) + diskrete Groß-Hindernisse."""

    DEFAULT_MODEL = Path("local_llm/models/segformer_b0_ade20k/segformer_b0_ade_512.onnx")
    INPUT_SIZE = 512
    MIN_CONTOUR_PX_1280 = 1500.0  # Alle Konturen unter 1500 px² (bei 1280×720) verwerfen!

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path) if model_path else self.DEFAULT_MODEL
        self.lock = threading.Lock()
        self._sess: Any = None
        self._inp_name: str = "pixel_values"
        self.ready: bool = False
        self.provider: str = "CPU"
        self.last_latency_ms: int = 0

        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

        self.aerial_list: List[str] = ["_ignore_"] + sorted(set(ADE20K_TO_AERIAL.values()))
        self._name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(self.aerial_list)}
        self._ade_lut = np.zeros(256, dtype=np.uint8)
        for ade_id, name in ADE20K_TO_AERIAL.items():
            self._ade_lut[ade_id] = self._name_to_idx[name]

        self._color_lut = np.zeros((len(self.aerial_list), 3), dtype=np.uint8)
        for i, name in enumerate(self.aerial_list):
            if i > 0:
                self._color_lut[i] = CLASS_COLORS_BGR.get(name, (160, 160, 160))

        self._load_model()

    def _load_model(self) -> None:
        if ort is None or not self.model_path.exists():
            logger.warning("PanopticSegmenter: Modell %s fehlt.", self.model_path)
            return
        avail = ort.get_available_providers()
        providers = (
            ["DmlExecutionProvider", "CPUExecutionProvider"]
            if "DmlExecutionProvider" in avail
            else ["CPUExecutionProvider"]
        )
        try:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if "DmlExecutionProvider" in providers:
                opts.enable_mem_pattern = False
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            with DML_GPU_LOCK:
                self._sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
            self._inp_name = self._sess.get_inputs()[0].name
            self.provider = "DirectML-GPU" if "DmlExecutionProvider" in self._sess.get_providers() else "CPU"
            self.ready = True
            logger.info("PanopticSegmenter geladen (%s, %s).", self.model_path.name, self.provider)
        except Exception as exc:
            logger.error("PanopticSegmenter Ladefehler: %s", exc)
            self.ready = False

    def segment_frame(
        self, bgr: np.ndarray, max_obstacles: int = 8
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[Dict[str, Any]]]:
        """
        Liefert:
          1) `color_mask_bgr` (128×128 BGR): sanftes Live-Overlay (alles außer Himmel)
          2) `aerial_map` (128×128 uint8): Klassen-Indexkarte fürs stationäre 0,5m-2D-Belegungsgitter
          3) `discrete_obstacles`: NUR echte Groß-Hindernisse (`building_wall`, `tree_single`,
             `power_pole`, `pylon`) mit Fläche >= 1500 px² (KEINE flackernden Flächen-IDs!).
        """
        if not self.ready or self._sess is None or bgr is None:
            return None, None, []
        t0 = time.monotonic()
        sz = self.INPUT_SIZE
        rgb = cv2.cvtColor(cv2.resize(bgr, (sz, sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.ascontiguousarray(((rgb.transpose(2, 0, 1) - self._mean) / self._std)[None, ...])

        with self.lock, DML_GPU_LOCK:
            logits = self._sess.run(None, {self._inp_name: inp})[0][0]  # (150, 128, 128)

        self.last_latency_ms = int((time.monotonic() - t0) * 1000)

        ade_map = np.argmax(logits, axis=0).astype(np.uint8)
        aerial_map = self._ade_lut[ade_map]
        color_mask_bgr = self._color_lut[aerial_map]

        mh, mw = aerial_map.shape[:2]
        total_px = float(mh * mw)
        # 1500 px² bezogen auf 1280×720 (~0.163% der Bildfläche -> ~27 px auf 128×128; für Häuser/Bäume mind. 1.2%)
        min_px_1500 = total_px * (self.MIN_CONTOUR_PX_1280 / (1280.0 * 720.0))

        obstacles: List[Dict[str, Any]] = []
        for cls_idx in np.unique(aerial_map):
            ci = int(cls_idx)
            if ci == 0:
                continue
            label = self.aerial_list[ci]
            if label not in DISCRETE_OBSTACLE_CLASSES:
                continue

            bin_m = (aerial_map == ci).astype(np.uint8) * 255
            if label not in ("power_pole", "pylon"):
                bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

            cnts, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue

            min_area = min_px_1500 if label in ("power_pole", "pylon") else max(min_px_1500, total_px * 0.015)
            for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
                area = float(cv2.contourArea(cnt))
                if area < min_area:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                x1n, y1n = float(x) / mw, float(y) / mh
                x2n, y2n = float(x + bw) / mw, float(y + bh) / mh
                cxn, cyn = (x1n + x2n) * 0.5, (y1n + y2n) * 0.5

                inst_m = np.zeros((mh, mw), dtype=np.uint8)
                cv2.drawContours(inst_m, [cnt], -1, 255, thickness=-1)

                eps = 0.015 * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
                poly_norm = None
                if len(approx) >= 3:
                    poly_norm = np.stack([approx[:, 0] / float(mw), approx[:, 1] / float(mh)], axis=1).astype(np.float32)

                ys, xs = np.where(inst_m > 0)
                if len(ys) >= 4:
                    y_cut = np.percentile(ys, 92)
                    bottom_u = float(np.median(xs[ys >= y_cut])) / float(mw)
                    bottom_v = float(np.max(ys)) / float(mh)
                else:
                    bottom_u, bottom_v = cxn, y2n

                obstacles.append(
                    {
                        "label": label,
                        "conf": 0.90,
                        "source": "panoptic",
                        "area_frac": round(area / total_px, 3),
                        "bbox_norm": (round(x1n, 4), round(y1n, 4), round(x2n, 4), round(y2n, 4)),
                        "offset_x": round((cxn - 0.5) * 2.0, 2),
                        "offset_y": round((cyn - 0.5) * 2.0, 2),
                        "box_w": round(x2n - x1n, 3),
                        "box_h": round(y2n - y1n, 3),
                        "bottom_u": round(bottom_u, 4),
                        "bottom_v": round(bottom_v, 4),
                        "mask_u8": inst_m,
                        "poly_norm": poly_norm,
                    }
                )

        obstacles.sort(key=lambda r: -r["area_frac"])
        return color_mask_bgr, aerial_map, obstacles[:max_obstacles]
