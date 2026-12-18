#!/usr/bin/env python3
"""
Layer 0.5: DirectML-GPU Instance Segmentation (`YOLO11s-seg` / `YOLO11s-p2-seg` ONNX)
+ Erodierte Masken-Tiefen-Fusion + 3D-Weltmodell + On-Demand SAHI + 10-20 Hz Regler.

100 % Sim-to-Real-Parität:
- Arbeitet identisch auf dem `1280×720` RGB-Stream von AirSimNH UND von der echten
  DJI Mavic Pro über RosettaDrone (UDP 5600 H.264).
- Läuft nativ auf der AMD RX 5700 XT via `onnxruntime-directml` (~16 ms / ~60 FPS).
- Bevorzugt automatisch unser trainiertes 20-Klassen-Luftbildmodell
  `local_llm/models/yolo_seg/yolo11s-p2-seg.onnx`, sonst `yolo11s-seg.onnx`,
  sonst PyTorch-Fallback `yolo11n.pt`.
"""

import ast
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from camera_model import load_pose_config
from crowd_physics import CrowdPhysicsEngine, ShadowPrivacyGuard
from depth_estimator import DML_GPU_LOCK, DepthEstimator
from live_pointcloud import LivePersonPointCloudExtractor
from panoptic_segmenter import CLASS_COLORS_BGR, PanopticSegmenter
from situational_pose import SituationalPoseAnalyzer
from terrain_mapper import TerrainMapper

try:
    import onnxruntime as ort
except Exception:
    ort = None  # type: ignore

logger = logging.getLogger("vision_tracker")

# Outdoor-Luftbild-Whitelist für das 80-Klassen-COCO-Basismodell (`yolo11s-seg.onnx`):
# Filtert Indoor-/Fassaden-Halluzinationen (`train`, `airplane`, `bed`, `clock`, `toilet`,
# `couch`, `tv`, `frisbee`, `surfboard` ...) sauber heraus, bevor sie im 3D-Radar landen!
# Sobald unser eigenes 20-Klassen-Modell (`yolo11s-p2-seg.onnx`) aktiv ist, greift kein COCO-Filter.
COCO_OUTDOOR_AERIAL_WHITELIST = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "backpack",
    "umbrella",
}

COCO_LABEL_REMAP = {
    "motorcycle": "bicycle_motorcycle",
    "bicycle": "bicycle_motorcycle",
    "bus": "truck",
    "horse": "wildlife_large",
    "cow": "wildlife_large",
    "sheep": "wildlife_large",
    "dog": "wildlife_small",
    "cat": "wildlife_small",
    "bird": "wildlife_small",
}


class _SimpleMaskTracker:
    """Leichtgewichtiger, deterministischer IoU+Zentroid-Tracker (ByteTrack-Prinzip ohne PyTorch-Overhead)."""

    def __init__(self, max_age_sec: float = 1.8, iou_thresh: float = 0.25) -> None:
        self.max_age_sec = max_age_sec
        self.iou_thresh = iou_thresh
        self._next_id = 1
        self._tracks: Dict[int, Dict[str, Any]] = {}

    @staticmethod
    def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
        ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / (aa + ab - inter)

    def assign_ids(self, dets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        now = time.monotonic()
        # Abgelaufene Tracks löschen
        self._tracks = {tid: t for tid, t in self._tracks.items() if now - t["ts"] <= self.max_age_sec}
        used_tracks = set()

        for d in dets:
            bbox = d["bbox_norm"]
            label = d["label"]
            best_tid = None
            best_score = 0.0
            for tid, tr in self._tracks.items():
                if tid in used_tracks or tr["label"] != label:
                    continue
                iou = self._iou(bbox, tr["bbox"])
                if iou >= self.iou_thresh and iou > best_score:
                    best_score = iou
                    best_tid = tid
            if best_tid is None:
                # Zweiter Pass: Zentroid-Distanz für schnelle Bewegungen/Kameraschwenks
                cx = (bbox[0] + bbox[2]) * 0.5
                cy = (bbox[1] + bbox[3]) * 0.5
                best_dist = 0.14
                for tid, tr in self._tracks.items():
                    if tid in used_tracks or tr["label"] != label:
                        continue
                    tcx = (tr["bbox"][0] + tr["bbox"][2]) * 0.5
                    tcy = (tr["bbox"][1] + tr["bbox"][3]) * 0.5
                    dist = math.hypot(cx - tcx, cy - tcy)
                    if dist < best_dist:
                        best_dist = dist
                        best_tid = tid
            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1
            used_tracks.add(best_tid)
            self._tracks[best_tid] = {"bbox": bbox, "label": label, "ts": now}
            d["id"] = best_tid
        return dets


class _DirectMLYoloSeg:
    """Ultralytics YOLO11-seg / YOLO11-p2-seg ONNX-Inferenz auf AMD DirectML GPU."""

    def __init__(self, onnx_path: Path) -> None:
        self.onnx_path = onnx_path
        self.lock = threading.Lock()
        self.names: Dict[int, str] = {}
        self.imgsz: int = 640
        self.provider: str = "CPU"

        avail = ort.get_available_providers() if ort is not None else []
        providers = (
            ["DmlExecutionProvider", "CPUExecutionProvider"]
            if "DmlExecutionProvider" in avail
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in providers:
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        with DML_GPU_LOCK:
            self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        self.inp_name = self.sess.get_inputs()[0].name
        in_shape = self.sess.get_inputs()[0].shape
        if len(in_shape) == 4 and isinstance(in_shape[2], int) and in_shape[2] > 0:
            self.imgsz = int(in_shape[2])
        self.provider = "DirectML-GPU" if "DmlExecutionProvider" in self.sess.get_providers() else "CPU"

        # Klassennamen aus ONNX-Metadaten lesen (Ultralytics speichert `names` automatisch)
        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        if "names" in meta:
            try:
                parsed = ast.literal_eval(meta["names"])
                if isinstance(parsed, dict):
                    self.names = {int(k): str(v) for k, v in parsed.items()}
                elif isinstance(parsed, list):
                    self.names = {i: str(v) for i, v in enumerate(parsed)}
            except Exception:
                pass
        if not self.names:
            sidecar = onnx_path.with_suffix(".json")
            if sidecar.exists():
                try:
                    import json as _json
                    sc_data = _json.loads(sidecar.read_text(encoding="utf-8"))
                    if isinstance(sc_data.get("classes"), list):
                        self.names = {i: str(v) for i, v in enumerate(sc_data["classes"])}
                except Exception:
                    pass
        if not self.names:
            self.names = {i: f"cls_{i}" for i in range(100)}
        # Erkenne Standard-80-Klassen-COCO vs. eigenes Luftbild-/Crowd-Modell
        self.is_coco_model: bool = len(self.names) >= 70

    @staticmethod
    def _letterbox(img: np.ndarray, new_size: int) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h, w = img.shape[:2]
        r = min(new_size / float(h), new_size / float(w))
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = (new_size - nw) // 2, (new_size - nh) // 2
        out = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
        out[dh : dh + nh, dw : dw + nw] = resized
        return out, r, (dw, dh)

    def predict(
        self, bgr: np.ndarray, conf_thresh: float = 0.25, iou_thresh: float = 0.45, max_det: int = 120
    ) -> List[Dict[str, Any]]:
        """Führt Instanz-Segmentierung durch und liefert Boxen + binäre Masken (160×160 Raum)."""
        oh, ow = bgr.shape[:2]
        lb, ratio, (pad_x, pad_y) = self._letterbox(bgr, self.imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])

        with self.lock, DML_GPU_LOCK:
            outs = self.sess.run(None, {self.inp_name: inp})

        # Ultralytics YOLO11-seg Outputs:
        # outs[0]: (1, 4 + nc + nm, N_anchors), outs[1]: (1, nm, mh, mw)
        pred = outs[0][0].T  # (N, 4 + nc + nm)
        protos = outs[1][0] if len(outs) > 1 else None  # (nm, mh, mw)
        nm = protos.shape[0] if protos is not None else 0
        nc = pred.shape[1] - 4 - nm
        if nc <= 0:
            return []

        cls_scores = pred[:, 4 : 4 + nc]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_scores)), cls_ids]
        keep = confs >= conf_thresh
        if not np.any(keep):
            return []

        pred = pred[keep]
        cls_ids = cls_ids[keep]
        confs = confs[keep]

        # xywh -> xyxy im Letterbox-Raum
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5
        x2 = cx + bw * 0.5
        y2 = cy + bh * 0.5

        # Klassen-getrenntes NMS: verhindert, dass `head`, `person` und `car`/`truck` sich gegenseitig unterdrücken!
        kept_indices: List[int] = []
        for cid in np.unique(cls_ids):
            cls_mask = np.where(cls_ids == cid)[0]
            boxes_c = [
                [float(x1[idx]), float(y1[idx]), float(bw[idx]), float(bh[idx])]
                for idx in cls_mask
            ]
            confs_c = [float(confs[idx]) for idx in cls_mask]
            nms_c = cv2.dnn.NMSBoxes(boxes_c, confs_c, conf_thresh, iou_thresh)
            if len(nms_c) > 0:
                for sub_i in np.array(nms_c).reshape(-1):
                    kept_indices.append(int(cls_mask[int(sub_i)]))
        if not kept_indices:
            return []
        kept_indices.sort(key=lambda idx: -float(confs[idx]))
        idxs = np.array(kept_indices[:max_det], dtype=np.int32)

        mh, mw = (protos.shape[1], protos.shape[2]) if protos is not None else (0, 0)
        protos_flat = protos.reshape(nm, -1) if protos is not None else None
        scale_m_x = mw / float(self.imgsz) if protos is not None else 1.0
        scale_m_y = mh / float(self.imgsz) if protos is not None else 1.0

        VISDRONE_LABEL_REMAP = {
            "pedestrian": "person",
            "people": "person",
            "motor": "motorcycle",
            "tricycle": "bicycle",
            "awning-tricycle": "bicycle",
        }
        results: List[Dict[str, Any]] = []
        for i in idxs:
            raw_label = self.names.get(int(cls_ids[i]), f"cls_{int(cls_ids[i])}")
            raw_label = VISDRONE_LABEL_REMAP.get(str(raw_label).lower(), raw_label)
            if self.is_coco_model:
                if raw_label not in COCO_OUTDOOR_AERIAL_WHITELIST:
                    continue
                raw_label = COCO_LABEL_REMAP.get(raw_label, raw_label)
            bx1 = float(max(0.0, min(float(ow), (float(x1[i]) - pad_x) / ratio)))
            by1 = float(max(0.0, min(float(oh), (float(y1[i]) - pad_y) / ratio)))
            bx2 = float(max(0.0, min(float(ow), (float(x2[i]) - pad_x) / ratio)))
            by2 = float(max(0.0, min(float(oh), (float(y2[i]) - pad_y) / ratio)))
            if bx2 - bx1 < 3 or by2 - by1 < 3:
                continue

            mask_crop_u8 = None
            poly_norm = None
            bottom_u = ((bx1 + bx2) * 0.5) / float(ow)
            bottom_v = by2 / float(oh)

            if protos_flat is not None and nm > 0:
                coeff = pred[i, 4 + nc : 4 + nc + nm]
                raw_m = 1.0 / (1.0 + np.exp(-np.clip(coeff @ protos_flat, -20.0, 20.0)))
                m_2d = raw_m.reshape(mh, mw)
                # Letterbox-Padding aus Maske herausschneiden -> Original-Seitenverhältnis
                mx1 = max(0, int(round(pad_x * scale_m_x)))
                my1 = max(0, int(round(pad_y * scale_m_y)))
                mx2 = min(mw, int(round((self.imgsz - pad_x) * scale_m_x)))
                my2 = min(mh, int(round((self.imgsz - pad_y) * scale_m_y)))
                m_valid = m_2d[my1:my2, mx1:mx2]
                if m_valid.size > 0:
                    vh, vw = m_valid.shape[:2]
                    # Auf BBox zuschneiden, damit keine fremden Objekte in der Maske sind
                    rx1 = max(0, int(round((bx1 / ow) * vw)))
                    ry1 = max(0, int(round((by1 / oh) * vh)))
                    rx2 = min(vw, max(rx1 + 1, int(round((bx2 / ow) * vw))))
                    ry2 = min(vh, max(ry1 + 1, int(round((by2 / oh) * vh))))
                    m_bin = np.zeros((vh, vw), dtype=np.uint8)
                    m_bin[ry1:ry2, rx1:rx2] = (m_valid[ry1:ry2, rx1:rx2] >= 0.48).astype(np.uint8) * 255
                    mask_crop_u8 = m_bin

                    # Größte Kontur -> Polygon + unterster Maskenpunkt (Bodenkontakt für 3D-ENU!)
                    cnts, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if cnts:
                        largest = max(cnts, key=cv2.contourArea)
                        if cv2.contourArea(largest) >= 4.0:
                            eps = 0.015 * cv2.arcLength(largest, True)
                            approx = cv2.approxPolyDP(largest, eps, True).reshape(-1, 2)
                            poly_norm = np.stack(
                                [approx[:, 0] / float(max(1, vw)), approx[:, 1] / float(max(1, vh))], axis=1
                            ).astype(np.float32)
                            # Unterster Maskenpunkt (95%-Perzentil der y-Koordinaten -> robust gegen Einzelpixel)
                            ys, xs = np.where(m_bin > 0)
                            if len(ys) >= 4:
                                y_cut = np.percentile(ys, 92)
                                bot_xs = xs[ys >= y_cut]
                                bottom_u = float(np.median(bot_xs)) / float(max(1, vw))
                                bottom_v = float(np.max(ys)) / float(max(1, vh))

            x1n, y1n, x2n, y2n = bx1 / ow, by1 / oh, bx2 / ow, by2 / oh
            cxn, cyn = (x1n + x2n) * 0.5, (y1n + y2n) * 0.5
            results.append(
                {
                    "label": raw_label,
                    "conf": round(float(confs[i]), 2),
                    "bbox_px": (int(bx1), int(by1), int(bx2), int(by2)),
                    "bbox_norm": (round(x1n, 4), round(y1n, 4), round(x2n, 4), round(y2n, 4)),
                    "offset_x": round((cxn - 0.5) * 2.0, 2),
                    "offset_y": round((cyn - 0.5) * 2.0, 2),
                    "box_w": round(x2n - x1n, 3),
                    "box_h": round(y2n - y1n, 3),
                    "bottom_u": round(bottom_u, 4),
                    "bottom_v": round(bottom_v, 4),
                    "mask_u8": mask_crop_u8,
                    "poly_norm": poly_norm,
                }
            )
        return results


_NIGHT_GAMMA_LUT = np.array(
    [min(255, int(((i / 255.0) ** (1.0 / 1.45)) * 255.0)) for i in range(256)],
    dtype=np.uint8,
)


def _apply_night_boost(bgr: np.ndarray) -> np.ndarray:
    """Schneller Gamma-1.45 + LAB-CLAHE Nacht-Boost (~2 ms auf 720p) für VisDrone bei Dunkelheit (+62 % Personen)."""
    if bgr is None or bgr.size == 0 or float(np.mean(bgr[::8, ::8])) >= 115.0:
        return bgr
    g = cv2.LUT(bgr, _NIGHT_GAMMA_LUT)
    lab = cv2.cvtColor(g, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def _extract_seg_polys_norm(
    aerial_map: Optional[np.ndarray],
    aerial_list: Optional[List[str]],
    depth_map: Optional[np.ndarray] = None,
) -> List[Tuple[np.ndarray, Tuple[int, int, int], str, Tuple[float, float]]]:
    """Extrahiert normalisierte Gebäude-/Buden-/Baum-Konturen im KI-Thread (< 3 ms) für 0-Overhead-Display."""
    if aerial_map is None or not aerial_list:
        return []
    ah, aw = aerial_map.shape[:2]
    if ah < 8 or aw < 8:
        return []
    dm_s = cv2.resize(depth_map.astype(np.float32), (aw, ah), interpolation=cv2.INTER_LINEAR) if depth_map is not None else None
    out: List[Tuple[np.ndarray, Tuple[int, int, int], str, Tuple[float, float]]] = []
    specs = (
        ("building_wall", (70, 185, 255), "GEBAEUDE", 0.006, 5),
        ("tree_single", (90, 210, 110), "BAUM", 0.004, 4),
        ("fence_wall", (150, 150, 240), "ABSPERRUNG", 0.004, 3),
    )
    area_tot = float(aw * ah)
    for cls_nm, col_bgr, tag_base, min_frac, max_c in specs:
        cids = [i for i, n in enumerate(aerial_list) if str(n) == cls_nm]
        if not cids:
            continue
        mask = np.isin(aerial_map, cids).astype(np.uint8) * 255
        if int(np.count_nonzero(mask)) < int(area_tot * min_frac):
            continue
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:max_c]
        for cnt in cnts:
            ca = cv2.contourArea(cnt)
            if ca < area_tot * min_frac:
                continue
            eps = 0.015 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2).astype(np.float32)
            if approx.shape[0] < 3:
                continue
            pts_norm = np.stack([approx[:, 0] / float(aw), approx[:, 1] / float(ah)], axis=1)
            x, y, bw, bh = cv2.boundingRect(cnt)
            lbl = tag_base
            if dm_s is not None:
                c_mask = np.zeros((ah, aw), dtype=np.uint8)
                cv2.drawContours(c_mask, [cnt], -1, 1, -1)
                d_vals = dm_s[c_mask > 0]
                if d_vals.size > 0:
                    d_med = float(np.median(d_vals))
                    if cls_nm == "building_wall" and d_med < 22.0 and bh < ah * 0.35:
                        lbl = f"BUDE {d_med:.0f}m"
                    else:
                        lbl = f"{tag_base} {d_med:.0f}m"
            out.append((pts_norm, col_bgr, lbl, ((x + bw * 0.5) / float(aw), max(0.06, (y + bh * 0.25) / float(ah)))))
    return out


class VisionTracker:
    """Layer 0.5: DirectML VisDrone-YOLO11 / YOLO-seg + Mask-Depth Fusion + 3D World Model + SAHI."""

    VISDRONE_YOLO11S_1280 = Path("local_llm/models/visdrone_yolo/visdrone_yolo11s_1280.onnx")
    VISDRONE_YOLO11M_1280 = Path("local_llm/models/visdrone_yolo/visdrone_yolo11m_1280.onnx")
    AUGUSTUS_CROWD_1280 = Path("local_llm/models/augustus_crowd/augustus_crowd_1280.onnx")
    CUSTOM_P2_SEG = Path("local_llm/models/yolo_seg/yolo11s-p2-seg.onnx")
    DEFAULT_SEG = Path("local_llm/models/yolo_seg/yolo11s-seg.onnx")

    def __init__(
        self,
        state: Any,
        drone: Any,
        model_name: str = "yolo11n.pt",
        depth_estimator: Any = None,
        world_model: Any = None,
        hard_miner: Any = None,
    ) -> None:
        self.state = state
        self.drone = drone
        self.model_name = model_name
        self.depth_estimator = depth_estimator
        self.world_model = world_model
        self.hard_miner = hard_miner

        self._onnx_seg: Optional[_DirectMLYoloSeg] = None
        self._panoptic: Optional[PanopticSegmenter] = None
        self._cached_panoptic_mask: Optional[np.ndarray] = None
        self._cached_aerial_map: Optional[np.ndarray] = None
        self._cached_panoptic_obstacles: List[Dict[str, Any]] = []
        self._panoptic_frame_counter: int = 0
        self._pc_extractor = LivePersonPointCloudExtractor()
        self.terrain = TerrainMapper(cell_m=2.0)   # persistente Geländekarte (feste Kamera)
        self._last_pc_result: Dict[str, Any] = {}
        self._pose_m3 = SituationalPoseAnalyzer(conf_thresh=0.16)
        self._pose_frame_counter: int = 0
        self._last_pose_result: Dict[str, Any] = dict(self._pose_m3.last_result)
        self.crowd_physics = CrowdPhysicsEngine()
        self.privacy_guard = ShadowPrivacyGuard(enabled=False)
        self.heatmap_overlay_enabled: bool = True
        self._tracker = _SimpleMaskTracker()
        self.active_engine: str = "init"

        self._thread: Optional[threading.Thread] = None
        self._webcam: Optional[cv2.VideoCapture] = None
        self._video_cap: Optional[cv2.VideoCapture] = None
        self._video_path: Optional[Path] = None
        self._video_opened_path: Optional[Path] = None
        self._video_frame_idx: int = 0
        self._video_total_frames: int = 0
        self._video_fps: float = 25.0
        self._video_last_read_mono: float = 0.0
        self._sim_base_img: Optional[np.ndarray] = None
        self.last_gimbal_update = 0.0
        self.last_yaw_update = 0.0
        self.last_target_seen_ts = 0.0
        # AP5: 8s Hold statt 3s (ermöglicht 3D-ENU-Wiedereinfang beim Überflug!)
        self.target_lost_hold_sec = 8.0
        self._last_jpeg_seq: int = 0
        self._last_overlay_ts: float = 0.0
        # AP5: Nicht-blockierender Stell-Thread ("neuester Befehl gewinnt") -> YOLO steht bei Gimbal/Yaw nie still!
        self._act_lock = threading.Lock()
        self._act_ev = threading.Event()
        self._pending_gimbal: Optional[float] = None
        self._pending_yaw: Optional[float] = None
        self._act_thread: Optional[threading.Thread] = None

        # Entkoppelte Echtzeit-Pipeline:
        # - `_display_thread` liest Kamera/Video flüssig mit 25–30 FPS und zeichnet das neueste KI-Overlay ohne zu warten!
        # - `_thread` (KI-Worker) holt sich immer das frischeste native 4K-Frame für M1/M2/M3/Depth/SegFormer!
        self._cap_lock = threading.Lock()
        self._cap_cond = threading.Condition(self._cap_lock)
        self._latest_hd_frame: Optional[np.ndarray] = None
        self._latest_work_frame: Optional[np.ndarray] = None
        self._latest_mode: str = "sim"
        self._latest_frame_seq: int = 0
        self._display_fps: float = 0.0
        self._ai_fps: float = 0.0
        self._overlay_lock = threading.Lock()
        self._overlay_snap: Dict[str, Any] = {
            "detected": [],
            "active_id": None,
            "track_id": None,
            "depth_map": None,
            "pc_draw": {},
            "pose_draw": {},
        }
        self._display_thread: Optional[threading.Thread] = None

    def get_yolo_models_status(self) -> Dict[str, Any]:
        """Liefert den Live-Status aller 3 YOLO-Modelle (M1 Crowd, M2 Head-PointCloud, M3 PTZ-Pose)."""
        pc = self._last_pc_result or {}
        pose = self._last_pose_result or {}
        hy = getattr(self._pc_extractor, "head_yolo", None)
        return {
            "m1": {
                "name": "M1 VisDrone-YOLO11 (1280px)",
                "active": self._onnx_seg is not None,
                "engine": self.active_engine,
                "version": "VisDrone-YOLO11s pretrained",
                "count": len(getattr(self.state, "yolo_objects", []) or []),
            },
            "m2": {
                "name": "M2 Head-PointCloud (Dual 480+960 + P2PNet)",
                "active": bool(hy is not None and hy.available),
                "engine": getattr(hy, "model_label", "none"),
                "version": "Dual-Scale + P2PNet-VisDrone",
                "count": int(pc.get("person_count", 0)),
            },
            "m3": {
                "name": "M3 PTZ-Pose & Haltung (960px)",
                "active": bool(self._pose_m3 is not None and self._pose_m3.available),
                "engine": pose.get("model", "augustus_m3_pose_960"),
                "version": "v1 (92.5% Box / 73% Kpt mAP50)",
                "count": int(pose.get("count", 0)),
                "counts": pose.get("counts", {}),
                "alerts": pose.get("alerts", []),
                "ms": pose.get("ms", 0.0),
            },
        }

    def request_gimbal(self, pitch_deg: float) -> None:
        """AP5: Nicht-blockierender Gimbal-Befehl (neuester Wert überschreibt ältere)."""
        with self._act_lock:
            self._pending_gimbal = max(-90.0, min(15.0, float(pitch_deg)))
        self._act_ev.set()

    def request_yaw(self, delta_deg: float) -> None:
        """AP5: Nicht-blockierender Gier-Befehl (neuester Wert überschreibt ältere)."""
        with self._act_lock:
            self._pending_yaw = max(-25.0, min(25.0, float(delta_deg)))
        self._act_ev.set()

    def _actuator_loop(self) -> None:
        """AP5: Eigener Stell-Thread für Tracking-Gimbal (`smooth=False`) & Yaw, ohne Vision-FPS zu blockieren."""
        while self.state.running:
            self._act_ev.wait(timeout=0.25)
            self._act_ev.clear()
            with self._act_lock:
                g_cmd = self._pending_gimbal
                y_cmd = self._pending_yaw
                self._pending_gimbal = None
                self._pending_yaw = None
            if g_cmd is not None:
                try:
                    self.drone.set_gimbal(g_cmd, smooth=False)
                except TypeError:
                    self.drone.set_gimbal(g_cmd)
                except Exception:
                    pass
            if y_cmd is not None:
                try:
                    self.drone.turn_by(y_cmd, desk_mode=False)
                except Exception:
                    pass

    def start(self) -> None:
        if self._act_thread is None or not self._act_thread.is_alive():
            self._act_thread = threading.Thread(target=self._actuator_loop, daemon=True)
            self._act_thread.start()
        if self._display_thread is None or not self._display_thread.is_alive():
            self._display_thread = threading.Thread(target=self._display_loop, daemon=True)
            self._display_thread.start()
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _load_model(self) -> None:
        # 1) Bevorzuge vortrainiertes VisDrone-YOLO11 (echte Drohnendaten, 3.5x mehr Personen, 0 Fehl-Autos!)
        #    Optional ueberschreibbar per Umgebungsvariable `AUGUSTUS_M1_MODEL` (AGENTS.md: keine absoluten Pfade!).
        env_m1 = os.getenv("AUGUSTUS_M1_MODEL", "").strip()
        candidate = None
        if env_m1 and Path(env_m1).exists():
            candidate = Path(env_m1)
        elif self.VISDRONE_YOLO11S_1280.exists():
            candidate = self.VISDRONE_YOLO11S_1280
        elif self.VISDRONE_YOLO11M_1280.exists():
            candidate = self.VISDRONE_YOLO11M_1280
        elif self.AUGUSTUS_CROWD_1280.exists():
            candidate = self.AUGUSTUS_CROWD_1280
        elif self.CUSTOM_P2_SEG.exists():
            candidate = self.CUSTOM_P2_SEG
        elif self.DEFAULT_SEG.exists():
            candidate = self.DEFAULT_SEG

        if candidate is not None and ort is not None:
            try:
                with self.state.lock:
                    self.state.vision_status = f"Lade {candidate.name} (DirectML GPU)..."
                self._onnx_seg = _DirectMLYoloSeg(candidate)
                # Panoptic Dense Scene Segmenter (SegFormer-B0 ADE20K -> alles außer Himmel!)
                try:
                    ps = PanopticSegmenter()
                    if ps.ready:
                        self._panoptic = ps
                except Exception as pexc:
                    logger.warning("PanopticSegmenter nicht aktiv: %s", pexc)
                pan_tag = "+SegFormer" if self._panoptic is not None else ""
                self.active_engine = f"{candidate.stem}{pan_tag} ({self._onnx_seg.provider})"
                with self.state.lock:
                    self.state.vision_status = f"{self.active_engine} aktiv"
                logger.info("VisionTracker DirectML-Panoptic geladen: %s", self.active_engine)
                return
            except Exception as exc:
                logger.error("DirectML ONNX-Seg Ladefehler (%s): %s", candidate, exc)
                self._onnx_seg = None
                with self.state.lock:
                    self.state.vision_status = f"ONNX Fehler: {exc}"
                return

        with self.state.lock:
            self.state.vision_status = "Kein YOLO-seg ONNX-Modell in models/ gefunden"
        logger.error("Kein DirectML YOLO-seg ONNX-Modell in models/ gefunden.")

    def sahi_inspect_frame(
        self, bgr_frame: Optional[np.ndarray] = None, tile_size: int = 640, overlap: float = 0.20, conf: float = 0.25
    ) -> Dict[str, Any]:
        """
        On-Demand SAHI (Slicing Aided Hyper Inference) auf vollem 1280×720-Frame (WP 1 & Phase 5).
        Erkennt winzige Objekte in großer Distanz, ohne den 15-30 Hz Flugloop zu blockieren!
        """
        t0 = time.monotonic()
        if bgr_frame is None:
            with self.state.lock:
                bgr_frame = None if self.state.raw_frame is None else self.state.raw_frame.copy()
        if bgr_frame is None:
            return {"ok": False, "error": "Kein Kamerabild verfügbar."}
        if self._onnx_seg is None:
            return {"ok": False, "error": "DirectML YOLO-seg ONNX nicht geladen."}

        h, w = bgr_frame.shape[:2]
        ts = max(320, min(1024, int(tile_size)))
        step = max(128, int(ts * (1.0 - max(0.05, min(0.45, float(overlap))))))

        xs = list(range(0, max(1, w - ts + 1), step))
        if not xs or xs[-1] + ts < w:
            xs.append(max(0, w - ts))
        ys = list(range(0, max(1, h - ts + 1), step))
        if not ys or ys[-1] + ts < h:
            ys.append(max(0, h - ts))

        all_boxes: List[List[float]] = []
        all_scores: List[float] = []
        all_items: List[Dict[str, Any]] = []

        # 1) Vollbild-Übersicht + 2) Überlappende Kacheln
        slices: List[Tuple[int, int, int, int]] = [(0, 0, w, h)]
        for y0 in ys:
            for x0 in xs:
                slices.append((x0, y0, min(w, x0 + ts), min(h, y0 + ts)))

        for sx1, sy1, sx2, sy2 in slices:
            crop = bgr_frame[sy1:sy2, sx1:sx2]
            if crop.size == 0:
                continue
            ch, cw = crop.shape[:2]
            preds = self._onnx_seg.predict(crop, conf_thresh=conf, iou_thresh=0.45, max_det=25)
            for p in preds:
                px1, py1, px2, py2 = p["bbox_px"]
                gx1, gy1, gx2, gy2 = sx1 + px1, sy1 + py1, sx1 + px2, sy1 + py2
                all_boxes.append([float(gx1), float(gy1), float(gx2 - gx1), float(gy2 - gy1)])
                all_scores.append(float(p["conf"]))
                all_items.append(
                    {
                        "label": p["label"],
                        "conf": p["conf"],
                        "bbox_norm": (
                            round(gx1 / w, 4),
                            round(gy1 / h, 4),
                            round(gx2 / w, 4),
                            round(gy2 / h, 4),
                        ),
                        "offset_x": round((((gx1 + gx2) * 0.5) / w - 0.5) * 2.0, 2),
                        "offset_y": round((((gy1 + gy2) * 0.5) / h - 0.5) * 2.0, 2),
                        "box_h": round((gy2 - gy1) / float(h), 3),
                        "from_tile": not (sx1 == 0 and sy1 == 0 and sx2 == w and sy2 == h),
                    }
                )

        merged: List[Dict[str, Any]] = []
        if all_boxes:
            keep = cv2.dnn.NMSBoxes(all_boxes, all_scores, conf, 0.45)
            depth_map = None
            if self.depth_estimator is not None:
                dm, age = self.depth_estimator.get_depth_map()
                if dm is not None and age < 3.0:
                    depth_map = dm
            for k in np.array(keep).reshape(-1)[:30]:
                it = dict(all_items[int(k)])
                if depth_map is not None:
                    df, dc = DepthEstimator.sample_eroded_mask_depth(depth_map, None, it["bbox_norm"])
                    it["d_front_m"] = df
                    it["d_center_m"] = dc
                merged.append(it)

        ms = int((time.monotonic() - t0) * 1000)
        return {
            "ok": True,
            "resolution": f"{w}x{h}",
            "tiles_scanned": len(slices),
            "latency_ms": ms,
            "count": len(merged),
            "objects": merged,
        }

    def _load_sim_image(self) -> np.ndarray:
        if self._sim_base_img is not None:
            return self._sim_base_img
        base = Path(__file__).resolve().parent
        # Bevorzuge echte Luftbild-/Weihnachtsmarkt-Referenz statt zufaelliger alter Fotos
        preferred = [
            base / "data_factory" / "inputs" / "mavic_refs" / "user_ref_01_christmas_market_aerial.jpg",
            *sorted((base / "data_factory" / "output_v1" / "images").glob("aug_0000_*.png")),
            *sorted((base / "dataset" / "augustus_events_sim" / "det" / "images" / "train").glob("*.jpg"))[:3],
        ]
        for p in preferred:
            if not p.exists():
                continue
            img = cv2.imread(str(p))
            if img is not None:
                # Sauberer 16:9 Center-Crop ohne Verzerrung
                ih, iw = img.shape[:2]
                target_ar = 16.0 / 9.0
                if (iw / max(1, ih)) > target_ar:
                    nw = int(round(ih * target_ar))
                    x0 = max(0, (iw - nw) // 2)
                    img = img[:, x0 : x0 + nw]
                else:
                    nh = int(round(iw / target_ar))
                    y0 = max(0, (ih - nh) // 2)
                    img = img[y0 : y0 + nh, :]
                self._sim_base_img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
                return self._sim_base_img
        img = np.full((720, 1280, 3), (14, 18, 26), dtype=np.uint8)
        cv2.putText(img, "KEIN SIM- / KAMERASIGNAL (STANDBY)", (330, 368), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (138, 151, 166), 2)
        self._sim_base_img = img
        return img

    def _get_sim_frame(self) -> np.ndarray:
        base = self._load_sim_image()
        bh, bw = base.shape[:2]
        st = self.drone.get_status()
        sim_zoom = float(st.get("sim_zoom", 1.0))
        if sim_zoom <= 1.05:
            return base.copy()
        crop_w = int(max(480, min(bw, bw / sim_zoom)))
        crop_h = min(bh, int(crop_w * 9 / 16))
        x1 = max(0, (bw - crop_w) // 2)
        y1 = max(0, (bh - crop_h) // 2)
        crop = base[y1 : y1 + crop_h, x1 : x1 + crop_w]
        return cv2.resize(crop, (1280, 720), interpolation=cv2.INTER_LINEAR)

    def set_video_file(self, path: str | Path) -> Dict[str, Any]:
        """Setzt eine lokale Test-Videodatei (MP4/WebM) für Echtzeit-Replay im `video`-Modus."""
        p = Path(path)
        if not p.is_absolute():
            p = Path.cwd() / p
        if not p.exists():
            return {"ok": False, "error": f"Video nicht gefunden: {p}"}
        self._video_path = p
        self._video_opened_path = None
        self._video_frame_idx = 0
        self._pc_extractor.reset()
        self.crowd_physics.reset()
        self._apply_pose_config(p)
        with self.state.lock:
            self.state.video_source_mode = "video"
        return {"ok": True, "video_path": str(p), "name": p.name, "camera_pose": self._pc_extractor.pose_info()}

    def _apply_pose_config(self, video_path: Optional[Path]) -> None:
        """Feste Kamerapose für dieses Video aus `camera_pose.json` (sonst unzuverlässige Selbstschätzung)."""
        cfg = load_pose_config(Path("camera_pose.json"), video_path.name if video_path is not None else None)
        if cfg is not None:
            self._pc_extractor.set_fixed_pose(cfg["height_m"], cfg["pitch_deg"], cfg["fov_h_deg"])
        else:
            self._pc_extractor.clear_fixed_pose()
        self.terrain.reset()

    def _read_video_file_frame(self) -> Optional[np.ndarray]:
        cand = self._video_path
        if cand is None or not cand.exists():
            for auto_p in (
                Path("dataset/test_videos/christmas_market_4k.mp4"),
                Path("dataset/test_videos/christmas_market_aerial.mp4"),
                Path("dataset/test_videos/christmas_market_germany.webm"),
            ):
                if auto_p.exists():
                    cand = auto_p
                    self._video_path = auto_p
                    break
        if cand is None or not cand.exists():
            return None
        if self._video_cap is None or self._video_opened_path != cand or not self._video_cap.isOpened():
            if self._video_cap is not None:
                self._video_cap.release()
            self._video_cap = cv2.VideoCapture(str(cand))
            if self._video_opened_path != cand:
                self._apply_pose_config(cand)
            self._video_opened_path = cand
            self._video_fps = float(self._video_cap.get(cv2.CAP_PROP_FPS) or 25.0)
            self._video_total_frames = int(self._video_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self._video_frame_idx = 0
            self._video_last_read_mono = time.monotonic()

        # Echtzeit-Schrittweite: überspringe übersprungene Frames, damit das Video in Original-Geschwindigkeit läuft!
        now_m = time.monotonic()
        dt = max(0.0, min(1.0, now_m - self._video_last_read_mono))
        self._video_last_read_mono = now_m
        skip = max(0, int(round(dt * min(65.0, max(10.0, self._video_fps)))) - 1)
        for _ in range(min(skip, 10)):
            if not self._video_cap.grab():
                self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._pc_extractor.reset()
                self.crowd_physics.reset()
                break
        ok, frame = self._video_cap.read()
        if not ok or frame is None:
            self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._pc_extractor.reset()
            self.crowd_physics.reset()
            ok, frame = self._video_cap.read()
        if not ok or frame is None:
            return None
        self._video_frame_idx = int(self._video_cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
        # Dual-Resolution 4K-Pipeline: Volle native Video-Auflösung (1080p / 4K bis 3840x2160) behalten!
        # Herunterskalieren auf 1280x720 passiert erst in _run() für Depth/SegFormer/UI, während
        # M2 (Head-YOLO Kacheln) und M3 (PTZ-Pose ROI) direkt auf dem nativen 4K-Frame arbeiten!
        if frame.shape[1] > 3840 or frame.shape[0] > 2160:
            scale = min(3840.0 / frame.shape[1], 2160.0 / frame.shape[0])
            frame = cv2.resize(
                frame,
                (max(2, int(round(frame.shape[1] * scale))), max(2, int(round(frame.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        return frame

    def _read_next_frame(self, mode: str) -> Optional[np.ndarray]:
        if mode == "video":
            if self._webcam is not None:
                self._webcam.release()
                self._webcam = None
            return self._read_video_file_frame()

        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None
            self._video_opened_path = None

        if mode == "drone":
            if self._webcam is not None:
                self._webcam.release()
                self._webcam = None
            # W1-Fix: Ereignisgesteuert auf nächstes frisches JPEG warten statt Sleep-Polling!
            if hasattr(self.drone, "wait_for_next_jpeg"):
                seq, jpeg = self.drone.wait_for_next_jpeg(self._last_jpeg_seq, timeout=0.25)
                if not jpeg or seq == self._last_jpeg_seq:
                    return None
                self._last_jpeg_seq = seq
            else:
                jpeg = self.drone.get_latest_jpeg()
                if not jpeg:
                    return None
            arr = np.frombuffer(jpeg, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)

        if mode == "webcam":
            if self._webcam is None or not self._webcam.isOpened():
                self._webcam = cv2.VideoCapture(0)
                self._webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self._webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, frame = self._webcam.read()
            if not ok or frame is None:
                return None
            return frame

        if self._webcam is not None:
            self._webcam.release()
            self._webcam = None
        airsim_b = getattr(self.drone, "airsim", None)
        if airsim_b is not None:
            sim_frame = airsim_b.get_latest_frame()
            if sim_frame is not None:
                return sim_frame
        return self._get_sim_frame()

    def _render_overlay_fast(
        self,
        annotated: np.ndarray,
        hd_w: int,
        hd_h: int,
        mode: str,
    ) -> None:
        """
        Ultraschnelles (< 6 ms) Live-Overlay für den entkoppelten 25–30-FPS-Display-Thread.
        Zeichnet immer den aktuellsten KI-Stand (M1, M2 3D-PointCloud, M3 Pose, Heatmap, HUD)
        über das flüssig laufende Live-Video, ohne je auf die GPU zu warten!
        """
        disp_h, disp_w = annotated.shape[:2]
        ui_s = max(1.0, disp_w / 1000.0)
        with self._overlay_lock:
            snap = dict(self._overlay_snap)
        detected = snap.get("detected") or []
        active_id = snap.get("active_id")
        track_id = snap.get("track_id")
        pc_draw = snap.get("pc_draw") or self._last_pc_result or {}
        pose_draw = snap.get("pose_draw") or self._last_pose_result or {}

        # 0) Optionale Live-Personendichte-Heatmap (schnell auf kleinem Raster intern)
        if self.heatmap_overlay_enabled:
            pc_pts_hm = pc_draw.get("person_points") or []
            if pc_pts_hm:
                ep_norm = self.crowd_physics.get_metrics().get("panic_epicenter_norm")
                CrowdPhysicsEngine.draw_density_heatmap(
                    annotated, pc_pts_hm, alpha=0.28, panic_epicenter_norm=ep_norm
                )

        # 0.5) Vorberechnete SegFormer-Gebäude-/Buden-/Baum-Konturen (< 0.8 ms im Display-Thread!)
        for pts_norm, col_bgr, lbl_txt, (lu, lv) in (snap.get("seg_polys") or []):
            pts_px = np.round(pts_norm * np.array([disp_w, disp_h], dtype=np.float32)).astype(np.int32)
            cv2.polylines(annotated, [pts_px], True, col_bgr, max(1, int(round(1.1 * ui_s))), cv2.LINE_AA)
            tx = max(6, min(disp_w - int(110 * ui_s), int(lu * disp_w) - int(32 * ui_s)))
            ty = max(int(34 * ui_s), int(lv * disp_h))
            cv2.putText(annotated, lbl_txt, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, round(0.36 * ui_s, 2), (10, 12, 16), max(1, int(round(ui_s))), cv2.LINE_AA)
            cv2.putText(annotated, lbl_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, round(0.36 * ui_s, 2), col_bgr, max(1, int(round(ui_s))), cv2.LINE_AA)

        # 1) M1 VisDrone-YOLO11 Detektionen: Fahrzeuge prominent, Personen als feine Cyan-Klammern!
        for d in detected:
            lbl = str(d.get("label") or "")
            bn = d.get("bbox_norm")
            if not bn or len(bn) < 4:
                continue
            x1 = max(0, min(disp_w - 1, int(float(bn[0]) * disp_w)))
            y1 = max(0, min(disp_h - 1, int(float(bn[1]) * disp_h)))
            x2 = max(0, min(disp_w - 1, int(float(bn[2]) * disp_w)))
            y2 = max(0, min(disp_h - 1, int(float(bn[3]) * disp_h)))
            if lbl.lower() in ("person", "head"):
                # Dezente feine Cyan-Box (1px), damit echte VisDrone-Personen sofort sichtbar sind ohne Bild zu überladen
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (232, 213, 63), max(1, int(round(0.9 * ui_s))))
                continue
            tid = d.get("id")
            is_act = (active_id is not None and tid == active_id)
            col = (0, 220, 255) if is_act else (80, 190, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), col, max(1, int(round(1.5 * ui_s))))
            d_m = d.get("d_front_m")
            tag = f"#{tid} {lbl}" + (f" {d_m:.1f}m" if isinstance(d_m, (int, float)) else "")
            cv2.putText(
                annotated,
                tag,
                (x1, max(int(26 * ui_s), y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                round(0.38 * ui_s, 2),
                col,
                max(1, int(round(ui_s))),
                cv2.LINE_AA,
            )

        # 2) M2 Live 3D-PointCloud (ultrafeine Punkte + gebäudefreie Fußgänger-Trails)
        pc_list = pc_draw.get("person_points") or []
        placed_labels: List[Tuple[int, int]] = []
        max_trail_px = 16.0 * (disp_w / 800.0)
        dot_thick_line = max(1, int(round(ui_s * 0.9)))
        min_lbl_dx = int(round(46 * ui_s))
        min_lbl_dy = int(round(18 * ui_s))
        id_font_s = round(0.26 * ui_s, 2)
        id_thick = max(1, int(round(ui_s * 0.85)))
        am_tr = self._cached_aerial_map
        pan_tr = self._panoptic
        b_block_ids = set()
        if am_tr is not None and pan_tr is not None and pan_tr.aerial_list:
            for bi, bnm in enumerate(pan_tr.aerial_list):
                if bnm in ("building_wall", "tree_single"):
                    b_block_ids.add(bi)

        for pp in pc_list:
            hits_p = int(pp.get("hits", 0))
            missed_p = float(pp.get("missed_s", 0.0))
            is_coast = (pp.get("state") == "coasting")
            # Nur bestätigte Tracks (hits >= 2) zeichnen -> eliminiert 1-Frame-Flimmern komplett!
            # Bestätigte Tracks bleiben bei kurzem Coasting (<= 1.2s) ruhig sichtbar statt zu blinken!
            if hits_p < 2:
                continue
            if is_coast and (hits_p < 3 or missed_p > 1.2):
                continue
            px_d = int(round(float(pp["u_norm"]) * disp_w))
            py_d = int(round(float(pp["v_norm"]) * disp_h))
            spd_p = float(pp.get("speed_mps", 0.0))
            if is_coast:
                ring_col = (145, 165, 95)
            else:
                ring_col = (80, 255, 130) if spd_p >= 0.4 else (232, 213, 63)
            trail_uv = pp.get("trail_uv") or []
            if len(trail_uv) >= 3 and 0.45 <= spd_p <= 3.2 and int(pp.get("hits", 0)) >= 5:
                pts_px = [(int(round(float(tu) * disp_w)), int(round(float(tv) * disp_h))) for tu, tv in trail_uv[-6:]]
                for ti in range(len(pts_px) - 1):
                    p0, p1 = pts_px[ti], pts_px[ti + 1]
                    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > max_trail_px:
                        continue
                    if am_tr is not None and b_block_ids:
                        mx_i = max(0, min(am_tr.shape[1] - 1, int(round(((p0[0] + p1[0]) * 0.5 / disp_w) * (am_tr.shape[1] - 1)))))
                        my_i = max(0, min(am_tr.shape[0] - 1, int(round(((p0[1] + p1[1]) * 0.5 / disp_h) * (am_tr.shape[0] - 1)))))
                        if int(am_tr[my_i, mx_i]) in b_block_ids:
                            continue
                    cv2.line(annotated, p0, p1, (60, 220, 120), dot_thick_line, cv2.LINE_AA)
            dot_r = max(2, int(round((2.0 if spd_p >= 0.45 else 1.3) * ui_s)))
            cv2.circle(annotated, (px_d, py_d), dot_r, ring_col, -1, cv2.LINE_AA)
            if all(abs(px_d - lx0) > min_lbl_dx or abs(py_d - ly0) > min_lbl_dy for lx0, ly0 in placed_labels):
                placed_labels.append((px_d, py_d))
                num_txt = str(pp["pt_id"])
                lx = min(disp_w - int(26 * ui_s), px_d + int(4 * ui_s))
                ly = max(int(30 * ui_s), py_d - int(2 * ui_s))
                sh = max(1, int(round(ui_s)))
                cv2.putText(annotated, num_txt, (lx + sh, ly + sh), cv2.FONT_HERSHEY_SIMPLEX, id_font_s, (10, 12, 16), id_thick, cv2.LINE_AA)
                cv2.putText(annotated, num_txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, id_font_s, ring_col, id_thick, cv2.LINE_AA)

        # 3) M3 Situatives PTZ-Pose/Skelett-Overlay
        if pose_draw and pose_draw.get("active"):
            SituationalPoseAnalyzer.draw_overlay(annotated, pose_draw)

        # 4) Echtzeit-HUD mit getrennter Video-FPS und 4K-KI-Frequenz!
        pc_n = int(pc_draw.get("person_count", 0))
        pc_mov = int(pc_draw.get("moving_person_count", 0))
        m2_tag = f"M2:Head({pc_n}P)" if pc_draw.get("head_yolo_active") else "M2:OFF"
        m3_n = int(pose_draw.get("count", 0))
        m3_tag = f"M3:Pose({m3_n} skel)" if (self._pose_m3 and self._pose_m3.available) else "M3:OFF"
        res_tag = f"{hd_w}x{hd_h}[4K]" if hd_w >= 3200 else (f"{hd_w}x{hd_h}[HD]" if hd_w >= 1900 else f"{disp_w}x{disp_h}")
        hud = (
            f"{mode.upper()} {res_tag} | VID {self._display_fps:.0f} FPS · KI {self._ai_fps:.1f} Hz"
            f" | {m2_tag} + {m3_tag} | 3D-PC:{pc_n}P ({pc_mov} mov)"
        )
        if track_id is not None:
            hud += f" | TRACK #{track_id}"
        bar_h = int(round(24 * ui_s))
        cv2.rectangle(annotated, (0, 0), (disp_w, bar_h), (18, 20, 26), -1)
        cv2.putText(
            annotated,
            hud,
            (int(round(10 * ui_s)), int(round(17 * ui_s))),
            cv2.FONT_HERSHEY_SIMPLEX,
            round(0.45 * ui_s, 2),
            (220, 235, 255),
            max(1, int(round(ui_s))),
            cv2.LINE_AA,
        )

    def _display_loop(self) -> None:
        """
        Entkoppelter Echtzeit-Video- & Display-Thread (25–30 FPS):
        Liest das Live-Geschehen ungebremst, speist den 4K-KI-Worker mit dem jeweils frischesten
        4K-Frame und rendert den Browser-Stream flüssig mit dem aktuellen KI-Overlay!
        """
        disp_frames = 0
        fps_t0 = time.monotonic()
        last_raw_notify = 0.0
        target_dt = 1.0 / 28.0  # ~28 FPS flüssiges Live-Video

        while self.state.running:
            t_loop0 = time.monotonic()
            with self.state.lock:
                mode = self.state.video_source_mode
                has_viewers = getattr(self.state, "mjpeg_viewers", 0) > 0
                has_prev_jpg = self.state.annotated_jpeg is not None

            raw_in = self._read_next_frame(mode)
            if raw_in is None:
                with self.state.lock:
                    if mode == "drone":
                        self.state.vision_status = "Warte auf Drohnen-Video (UDP 5600)..."
                    elif mode == "webcam":
                        self.state.vision_status = "Keine PC-Webcam an Index 0 gefunden"
                time.sleep(0.05)
                continue

            hd_h, hd_w = raw_in.shape[:2]
            work_frame = cv2.resize(raw_in, (1280, 720), interpolation=cv2.INTER_AREA) if (hd_w > 1280 or hd_h > 720) else raw_in

            # Neuestes 4K-Frame für den asynchronen KI-Worker bereitstellen (alte Frames werden übersprungen!)
            with self._cap_cond:
                self._latest_hd_frame = raw_in
                self._latest_work_frame = work_frame
                self._latest_mode = mode
                self._latest_frame_seq += 1
                self._cap_cond.notify_all()

            # Depth Anything V2 (~6 Hz) mit frischem 720p-Arbeitsframe versorgen
            now_m = time.monotonic()
            if (now_m - last_raw_notify) >= 0.16:
                last_raw_notify = now_m
                with self.state.lock:
                    self.state.raw_frame = work_frame
                    self.state.raw_frame_seq = getattr(self.state, "raw_frame_seq", 0) + 1
                raw_cond = getattr(self.state, "raw_frame_cond", None)
                if raw_cond is not None:
                    with raw_cond:
                        raw_cond.notify_all()

            # Flüssigen Live-Feed (1080p für 25–30 FPS im Browser, während KI auf vollem 4K rechnet!) encoden
            render_now = has_viewers or (not has_prev_jpg) or ((now_m - self._last_overlay_ts) >= 0.5)
            if render_now:
                if hd_w > 1920:
                    disp_img = cv2.resize(raw_in, (1920, 1080), interpolation=cv2.INTER_AREA)
                else:
                    disp_img = raw_in.copy()
                self._render_overlay_fast(disp_img, hd_w, hd_h, mode)
                ok_enc, jpg_buf = cv2.imencode(".jpg", disp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
                if ok_enc:
                    jpg_bytes = jpg_buf.tobytes()
                    self._last_overlay_ts = now_m
                    with self.state.lock:
                        self.state.annotated_frame = disp_img
                        self.state.annotated_jpeg = jpg_bytes
                        self.state.annotated_seq += 1
                    with self.state.frame_cond:
                        self.state.frame_cond.notify_all()

            disp_frames += 1
            now_e = time.monotonic()
            if (now_e - fps_t0) >= 1.0:
                self._display_fps = disp_frames / (now_e - fps_t0)
                disp_frames = 0
                fps_t0 = now_e

            rem = target_dt - (time.monotonic() - t_loop0)
            if rem > 0.002:
                time.sleep(rem)

    def _run(self) -> None:
        self._load_model()
        frames = 0
        fps_t0 = time.monotonic()
        last_ai_seq = 0

        while self.state.running:
            # Immer das NEUESTE native 4K-Frame vom entkoppelten Display-Thread holen (0 Lag-Aufstau!)
            with self._cap_cond:
                while self.state.running and self._latest_frame_seq == last_ai_seq:
                    self._cap_cond.wait(timeout=0.25)
                if not self.state.running or self._latest_hd_frame is None:
                    continue
                hd_frame = self._latest_hd_frame
                frame = self._latest_work_frame
                mode = self._latest_mode
                last_ai_seq = self._latest_frame_seq

            hd_h, hd_w = hd_frame.shape[:2]
            h, w = frame.shape[:2]
            disp_w = w
            disp_h = h
            # Overlay-Rendering & MJPEG-Encoding übernimmt jetzt der entkoppelte 25–30-FPS-Display-Thread!
            render_overlay = False
            annotated = None

            depth_map = None
            if self.depth_estimator is not None:
                dm, age = self.depth_estimator.get_depth_map()
                if dm is not None and age < 3.0:
                    depth_map = dm

            telem = self.drone.get_status()
            # Leichtgewichtige CPU Visual Odometry (~5ms) auf sauberem Rohbild -> Drift-Check & GPS-freies ENU!
            if hasattr(self.state, "vo") and self.state.vo is not None:
                try:
                    vo_res = self.state.vo.update(frame, telem)
                    lat_v, lon_v = telem.get("lat"), telem.get("lon")
                    no_gps = (lat_v is None or lon_v is None or (abs(float(lat_v)) < 1e-6 and abs(float(lon_v)) < 1e-6))
                    if no_gps and self.world_model is not None and (abs(vo_res.get("de_m", 0.0)) > 1e-4 or abs(vo_res.get("dn_m", 0.0)) > 1e-4):
                        self.world_model.apply_vo_delta(
                            vo_res.get("de_m", 0.0), vo_res.get("dn_m", 0.0), float(telem.get("rel_alt_m") or 0.0)
                        )
                except Exception:
                    pass
            detected: List[Dict[str, Any]] = []

            if self._onnx_seg is not None:
                try:
                    is_crowd_1280 = self._onnx_seg.imgsz >= 1024
                    # Schneller Gamma+CLAHE Nacht-Boost auf 1280x720 (~2 ms) -> +62% mehr erkannte Personen bei Nacht!
                    m1_in = _apply_night_boost(frame)
                    raw_dets = self._onnx_seg.predict(
                        m1_in,
                        conf_thresh=0.18 if is_crowd_1280 else 0.28,
                        iou_thresh=0.45,
                        max_det=150 if is_crowd_1280 else 25,
                    )
                    filtered_dets: List[Dict[str, Any]] = []
                    for d in raw_dets:
                        lbl_l = str(d.get("label") or "").lower()
                        if is_crowd_1280 and lbl_l in ("car", "van", "truck", "bus"):
                            # Nacht-/Crowd-Fehlalarmfilter: rote Stehtische / hochkant stehende Personen / Riesenrad-Gondeln in der Luft!
                            bw_n = max(1e-4, float(d.get("box_w", 0.0)))
                            bh_n = float(d.get("box_h", 0.0))
                            x1n_v, y1n_v, x2n_v, y2n_v = d.get("bbox_norm", (0.5, 0.5, 0.5, 0.5))
                            at_edge = (float(x1n_v) <= 0.015) or (float(x2n_v) >= 0.985)
                            if float(d.get("conf", 0.0)) < 0.48:
                                continue
                            if (not at_edge) and (bh_n / bw_n) > 1.25 and bw_n < 0.09:
                                continue
                            # Kein Auto in der oberen Bildhälfte auf Gebäuden/Riesenrad (fliegende Gondeln!)
                            cy_n = (float(y1n_v) + float(y2n_v)) * 0.5
                            if cy_n < 0.46 and self._cached_aerial_map is not None and self._panoptic is not None:
                                a_nm = self._panoptic.aerial_list or []
                                ah, aw = self._cached_aerial_map.shape[:2]
                                cx_i = max(0, min(aw - 1, int(round(((float(x1n_v) + float(x2n_v)) * 0.5) * (aw - 1)))))
                                cy_i = max(0, min(ah - 1, int(round(cy_n * (ah - 1)))))
                                c_lbl = a_nm[int(self._cached_aerial_map[cy_i, cx_i])] if int(self._cached_aerial_map[cy_i, cx_i]) < len(a_nm) else ""
                                if c_lbl in ("building_wall", "tree_single", "_ignore_"):
                                    continue
                        d["source"] = "yolo"
                        d["is_surface"] = False
                        filtered_dets.append(d)
                    raw_dets = filtered_dets

                    # Panoptic Dense Scene Segmentation läuft NUR noch still im Hintergrund für die 0.5m 2D-Costmap
                    # (KEINE groben SegFormer-Fake-Boxen wie building_wall auf Asphalt/LKWs mehr im Live-Tracking!)
                    if self._panoptic is not None and self._panoptic.ready:
                        self._panoptic_frame_counter += 1
                        if self._panoptic_frame_counter % 6 == 1 or self._cached_aerial_map is None:
                            p_mask, a_map, _p_obs = self._panoptic.segment_frame(frame, max_obstacles=0)
                            self._cached_panoptic_mask = None
                            self._cached_aerial_map = a_map
                            self._cached_panoptic_obstacles = []
                            # Echte Geländekartierung: metrische Tiefe × exakte Kamerageometrie, über Frames akkumuliert
                            cam_t = self._pc_extractor.camera_model()
                            if mode in ("sim", "video") and cam_t is not None and depth_map is not None:
                                try:
                                    self.terrain.update_depth(
                                        cam_t, depth_map, a_map, list(self._panoptic.aerial_list)
                                    )
                                except Exception as exc:  # pragma: no cover
                                    logger.debug("Terrain-Update Fehler: %s", exc)
                            if self.world_model is not None and depth_map is not None and a_map is not None:
                                self.world_model.update_semantic_grid(
                                    a_map, self._panoptic.aerial_list, depth_map, telem, aspect_wh=w / float(h)
                                )

                    # Masken-gefilterte Tiefenmessung ZUERST (damit WorldModel3D nach 3D-ENU-Distanz tracken kann!)
                    for d in raw_dets:
                        if depth_map is not None:
                            df, dc = DepthEstimator.sample_eroded_mask_depth(
                                depth_map,
                                d.get("mask_u8"),
                                d["bbox_norm"],
                                erode_frac=0.08,
                            )
                            d["d_front_m"] = df
                            d["d_center_m"] = dc
                        else:
                            d["d_front_m"] = None
                            d["d_center_m"] = None

                    # World-Space 3D-ENU Tracking (2.5m Radius + 90s Persistenz + False-Motion-Filter!)
                    if self.world_model is not None:
                        raw_dets = self.world_model.update(raw_dets, depth_map, telem, (w, h))
                    else:
                        raw_dets = self._tracker.assign_ids(raw_dets)

                    # M3 Situatives PTZ-Pose/Skeleton-Modell (alle 6 Frames auf Vordergrund-ROI für hohe Live-FPS)
                    m3_head_inject: List[Dict[str, Any]] = []
                    if self._pose_m3 is not None and self._pose_m3.available:
                        self._pose_frame_counter += 1
                        if self._pose_frame_counter % 6 == 1 or not self._last_pose_result.get("active"):
                            try:
                                # M3 PTZ-Pose arbeitet direkt auf dem nativen HD/4K-Frame (wie echter optischer Zoom!)
                                self._last_pose_result = self._pose_m3.analyze_roi(
                                    hd_frame,
                                    roi_norm=(0.35, 0.45, 1.0, 1.0),
                                    conf_thresh=0.18,
                                )
                            except Exception:
                                pass
                        for sk in (self._last_pose_result.get("skeletons") or []):
                            kpts = sk.get("kpts_norm") or []
                            bn = sk.get("bbox_norm") or [0, 0, 0, 0]
                            hx, hy = None, None
                            for k_idx in (0, 1, 2, 3, 4):  # Nose / Eyes / Ears
                                if k_idx < len(kpts) and kpts[k_idx][2] >= 0.25:
                                    hx, hy = float(kpts[k_idx][0]), float(kpts[k_idx][1])
                                    break
                            if hx is None and len(bn) == 4:
                                hx = (float(bn[0]) + float(bn[2])) * 0.5
                                hy = float(bn[1]) + (float(bn[3]) - float(bn[1])) * 0.14
                            if hx is not None and hy is not None:
                                m3_head_inject.append({
                                    "label": "head",
                                    "conf": float(sk.get("conf", 0.6)),
                                    "bbox_norm": [max(0.0, hx - 0.008), max(0.0, hy - 0.012), min(1.0, hx + 0.008), min(1.0, hy + 0.012)],
                                })

                    # Live Per-Person 3D-PointCloud (zerlegt dichte Pulks in EINZELNE 3D-Menschen-Punkte + GPS!)
                    pc_res = None
                    try:
                        if self.world_model is not None:
                            with self.world_model.lock:
                                d_enu_pc = tuple(self.world_model.drone_enu)
                                d_hdg_pc = float(self.world_model.drone_heading_deg)
                                d_gim_pc = float(self.world_model.drone_gimbal_deg)
                                h_lat_pc = float(self.world_model.home_lat or 51.049329)
                                h_lon_pc = float(self.world_model.home_lon or 13.738144)
                        else:
                            d_enu_pc = (0.0, 0.0, float(telem.get("rel_alt_m") or 22.0))
                            d_hdg_pc = float(telem.get("heading_deg") or 0.0)
                            d_gim_pc = float(telem.get("gimbal_pitch_deg") or -35.0)
                            h_lat_pc, h_lon_pc = 51.049329, 13.738144
                        # Wenn SIM-Standby-Luftbild oder Test-Video ohne aktive Drohne läuft (alt ~ 0 m / Gimbal nach oben):
                        # realistische Luftbild-Kamerapose verwenden, damit Bodenprojektion & 3D-Head-PointCloud arbeiten!
                        if float(d_enu_pc[2]) < 2.0 and float(d_gim_pc) > -5.0 and mode in ("sim", "video"):
                            d_enu_pc = (float(d_enu_pc[0]), float(d_enu_pc[1]), 22.0)
                            d_gim_pc = -35.0
                        cam_p = self._pc_extractor.camera_model()
                        if mode in ("sim", "video") and cam_p is not None and depth_map is not None:
                            self._pc_extractor.set_height_probe(self.terrain.height_grid(cam_p, depth_map))
                        else:
                            self._pc_extractor.set_height_probe(None)
                        pc_res = self._pc_extractor.extract(
                            bgr=hd_frame,
                            detections=(raw_dets + m3_head_inject),
                            depth_map_m=depth_map,
                            drone_enu=d_enu_pc,
                            heading_deg=d_hdg_pc,
                            gimbal_pitch_deg=d_gim_pc,
                            home_lat=h_lat_pc,
                            home_lon=h_lon_pc,
                            aerial_map=self._cached_aerial_map,
                            aerial_list=self._panoptic.aerial_list if self._panoptic is not None else None,
                            auto_calibrate=(mode in ("sim", "video")),
                            fov_h_deg=(72.0 if mode in ("sim", "video") else 78.8),
                        )
                        self._last_pc_result = pc_res
                        with self.state.lock:
                            self.state.live_pointcloud = pc_res
                    except Exception:
                        pc_res = None

                    # Prio 2: Crowd-Physik (Homographie-stabilisierter Optischer Fluss, Helbing-Druck, Divergenz, Stop-and-Go)
                    try:
                        pc_cnt_now = int((pc_res or {}).get("person_count", 0))
                        phys_res = self.crowd_physics.update(frame, max_density_pm2=0.0, person_count=pc_cnt_now)
                        self.privacy_guard.maybe_log_anonymous_sample(
                            person_count=pc_cnt_now,
                            max_density_pm2=0.0,
                            physics=phys_res,
                            pose_counts=(self._last_pose_result or {}).get("counts"),
                        )
                    except Exception:
                        pass

                    # Phase 4.3 Active Learning: schwierige Frames (<= 1/2s) in dataset/hard/ sichern
                    # Im Datenschutz-Schattenbetrieb (`shadow_mode=True`) strikt 0 Rohbilder auf Platte!
                    if self.hard_miner is not None and self.privacy_guard.allow_image_disk_write():
                        try:
                            self.hard_miner.maybe_capture(
                                raw_frame=frame,
                                detections=raw_dets,
                                aerial_map=self._cached_aerial_map,
                                aerial_names=self._panoptic.aerial_list if self._panoptic is not None else None,
                                telemetry=telem,
                            )
                        except Exception:
                            pass

                    with self.state.lock:
                        active_id = self.state.active_track_id

                    if render_overlay and annotated is not None:
                        # 0) Prio 2: Optionale transparente Live-Personendichte-Heatmap (Cyan -> Gelb -> Rot)
                        if self.heatmap_overlay_enabled:
                            pc_pts_hm = (self._last_pc_result or {}).get("person_points") or []
                            ep_norm = self.crowd_physics.get_metrics().get("panic_epicenter_norm")
                            CrowdPhysicsEngine.draw_density_heatmap(
                                annotated, pc_pts_hm, alpha=0.30, panic_epicenter_norm=ep_norm
                            )

                        # 1) Tiefen-getrennte einzelne Gebäude-, Buden- & Baum-Instanzen (Depth Anything V2 + SegFormer!)
                        if self._cached_aerial_map is not None and self._panoptic is not None:
                            am_up = cv2.resize(self._cached_aerial_map, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
                            dm_up = cv2.resize(depth_map.astype(np.float32), (disp_w, disp_h), interpolation=cv2.INTER_LINEAR) if depth_map is not None else None
                            a_names = self._panoptic.aerial_list or []
                            struct_tint = annotated.copy()
                            has_struct = False

                            # 1a) Gebäude & Marktbuden über 3D-Tiefen-Bänder & Tiefensprünge EINZELN trennen!
                            if "building_wall" in a_names:
                                b_cid = a_names.index("building_wall")
                                b_mask = (am_up == b_cid).astype(np.uint8)
                                if dm_up is not None and int(np.count_nonzero(b_mask)) >= int(disp_w * disp_h * 0.005):
                                    # Tiefensprünge (|∇d| > 2.2 m) schneiden aneinanderliegende Gebäude sauber auseinander!
                                    gx = cv2.Sobel(dm_up, cv2.CV_32F, 1, 0, ksize=3)
                                    gy = cv2.Sobel(dm_up, cv2.CV_32F, 0, 1, ksize=3)
                                    d_edge = (np.hypot(gx, gy) > 9.0).astype(np.uint8)
                                    d_edge = cv2.dilate(d_edge, np.ones((3, 3), np.uint8), iterations=1)
                                    # 3 Tiefen-Schichten: Nahe Marktbuden (< 24m), Mittelgrund-Gebäude (24..46m), Fern-Fassaden (> 46m)
                                    depth_bands = [
                                        (0.0, 24.0, (70, 195, 245), "BUDE", 3),
                                        (24.0, 46.0, (60, 155, 230), "GEBAEUDE", 4),
                                        (46.0, 120.0, (95, 130, 195), "GEBAEUDE", 4),
                                    ]
                                    for d_lo, d_hi, col_b, lbl_b, max_b in depth_bands:
                                        band_m = ((b_mask > 0) & (d_edge == 0) & (dm_up >= d_lo) & (dm_up < d_hi)).astype(np.uint8)
                                        band_m = cv2.morphologyEx(band_m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                                        if int(np.count_nonzero(band_m)) < int(disp_w * disp_h * 0.004):
                                            continue
                                        struct_tint[band_m > 0] = col_b
                                        has_struct = True
                                        cnts, _ = cv2.findContours(band_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
                                        shown = 0
                                        for cnt in cnts:
                                            ca = cv2.contourArea(cnt)
                                            if ca < disp_w * disp_h * 0.005:
                                                continue
                                            eps = 0.006 * cv2.arcLength(cnt, True)
                                            approx = cv2.approxPolyDP(cnt, eps, True)
                                            cv2.polylines(annotated, [approx], True, col_b, 1, cv2.LINE_AA)
                                            if shown < max_b and ca >= disp_w * disp_h * 0.009:
                                                x_b, y_b, w_b, h_b = cv2.boundingRect(approx)
                                                roi_d = dm_up[y_b : y_b + h_b, x_b : x_b + w_b]
                                                roi_m = band_m[y_b : y_b + h_b, x_b : x_b + w_b] > 0
                                                med_m = float(np.median(roi_d[roi_m])) if np.any(roi_m) else 0.0
                                                txt_b = f"{lbl_b} {med_m:.0f}m" if med_m >= 2.0 else lbl_b
                                                tx = max(6, min(disp_w - 95, x_b + w_b // 2 - 34))
                                                ty = max(36, min(disp_h - 14, y_b + min(24, h_b // 3)))
                                                (tw, th), _ = cv2.getTextSize(txt_b, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
                                                cv2.rectangle(annotated, (tx - 2, ty - th - 2), (tx + tw + 3, ty + 2), (11, 15, 20), -1)
                                                cv2.rectangle(annotated, (tx - 2, ty - th - 2), (tx + tw + 3, ty + 2), col_b, 1)
                                                cv2.putText(annotated, txt_b, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col_b, 1, cv2.LINE_AA)
                                                shown += 1

                            # 1b) Bäume & Absperrungen einzeln
                            for cls_key, col_bgr, lbl_de, min_frac, max_lbls in [
                                ("tree_single", (95, 195, 110), "BAUM", 0.006, 2),
                                ("fence_wall", (140, 150, 210), "ABSPERRUNG", 0.005, 2),
                            ]:
                                if cls_key not in a_names:
                                    continue
                                cid = a_names.index(cls_key)
                                mask_c = (am_up == cid).astype(np.uint8)
                                if int(np.count_nonzero(mask_c)) < int(disp_w * disp_h * 0.003):
                                    continue
                                struct_tint[mask_c > 0] = col_bgr
                                has_struct = True
                                cnts, _ = cv2.findContours(mask_c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
                                labeled = 0
                                for cnt in cnts:
                                    c_area = cv2.contourArea(cnt)
                                    if c_area < disp_w * disp_h * 0.003:
                                        continue
                                    eps = 0.005 * cv2.arcLength(cnt, True)
                                    approx = cv2.approxPolyDP(cnt, eps, True)
                                    cv2.polylines(annotated, [approx], True, col_bgr, 1, cv2.LINE_AA)
                                    if labeled < max_lbls and c_area >= disp_w * disp_h * min_frac:
                                        x_b, y_b, w_b, h_b = cv2.boundingRect(approx)
                                        tx = max(6, min(disp_w - 110, x_b + w_b // 2 - 36))
                                        ty = max(36, min(disp_h - 14, y_b + min(28, h_b // 3)))
                                        (tw, th), _ = cv2.getTextSize(lbl_de, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
                                        cv2.rectangle(annotated, (tx - 2, ty - th - 2), (tx + tw + 3, ty + 2), (11, 15, 20), -1)
                                        cv2.rectangle(annotated, (tx - 2, ty - th - 2), (tx + tw + 3, ty + 2), col_bgr, 1)
                                        cv2.putText(annotated, lbl_de, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col_bgr, 1, cv2.LINE_AA)
                                        labeled += 1
                            if has_struct:
                                cv2.addWeighted(struct_tint, 0.13, annotated, 0.87, 0.0, annotated)
                        elif self._cached_panoptic_mask is not None:
                            pm_up = cv2.resize(self._cached_panoptic_mask, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
                            non_sky = np.any(pm_up > 0, axis=2)
                            if np.any(non_sky):
                                blended = cv2.addWeighted(annotated, 0.76, pm_up, 0.24, 0.0)
                                annotated[non_sky] = blended[non_sky]

                        # 2) Konturen + Set-of-Mark für Umgebungs- & dynamische Objekte
                        overlay = annotated.copy()
                        has_yolo_masks = False
                        for d in sorted(raw_dets, key=lambda x: 0 if x.get("source") == "panoptic" else 1):
                            obj_id = int(d["id"])
                            is_active = active_id is not None and obj_id == int(active_id)
                            is_pan = d.get("source") == "panoptic"
                            base_col = CLASS_COLORS_BGR.get(d["label"], (255, 190, 55))
                            color = (60, 245, 130) if is_active else base_col
                            poly = d.get("poly_norm")
                            if poly is not None and len(poly) >= 3:
                                pts = np.round(poly * np.array([disp_w, disp_h], dtype=np.float32)).astype(np.int32)
                                if not is_pan:
                                    cv2.fillPoly(overlay, [pts], color)
                                    has_yolo_masks = True
                                cv2.polylines(annotated, [pts], True, color, 2 if (is_active or not is_pan) else 1, cv2.LINE_AA)

                        if has_yolo_masks:
                            cv2.addWeighted(overlay, 0.26, annotated, 0.74, 0.0, annotated)

                    # Erst Umgebungs-Labels (Panoptic), danach dynamische Ziele (YOLO) -> dynamische Ziele bleiben immer im Vordergrund!
                    for d in sorted(raw_dets, key=lambda x: 0 if x.get("source") == "panoptic" else 1):
                        obj_id = int(d["id"])
                        if render_overlay and annotated is not None:
                            is_active = active_id is not None and obj_id == int(active_id)
                            is_pan = d.get("source") == "panoptic"
                            base_col = CLASS_COLORS_BGR.get(d["label"], (255, 190, 55))
                            color = (60, 245, 130) if is_active else base_col
                            x1n, y1n, x2n, y2n = d["bbox_norm"]
                            x1, y1, x2, y2 = int(x1n * disp_w), int(y1n * disp_h), int(x2n * disp_w), int(y2n * disp_h)

                            df = d.get("d_front_m")
                            dist_txt = f" {df:.1f}m" if df is not None else ""
                            spd_v = float(d.get("speed_ms") or 0.0)
                            mov_txt = f" {spd_v:.1f}m/s" if d.get("motion_state") == "moving" and spd_v > 0.5 else ""
                            tag = f"#{obj_id} {d['label']}{dist_txt}{mov_txt}"

                            if not is_pan:
                                # Wenn die persistente 3D-Personen-PointCloud aktiv ist -> keine überlappenden grünen
                                # Personen-/Fahrrad-Boxen mehr malen (nur noch saubere 3D-Punkt-IDs + Fahrzeugboxen)!
                                is_person_lbl = d["label"] in ("person", "head", "bicycle", "bicycle_motorcycle")
                                has_pc_pts = bool((self._last_pc_result or {}).get("person_points"))
                                if is_person_lbl and has_pc_pts and not is_active:
                                    pass
                                else:
                                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2 if is_active else 1)
                                    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                                    cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
                                    cv2.putText(
                                        annotated, tag, (x1 + 3, max(th + 2, y1 - 3)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (15, 15, 15), 1, cv2.LINE_AA,
                                    )
                            else:
                                tx = max(6, min(disp_w - 130, int((x1 + x2) * 0.5) - 45))
                                ty = max(36, min(disp_h - 10, int((y1 + y2) * 0.5)))
                                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
                                cv2.rectangle(annotated, (tx - 2, ty - th - 4), (tx + tw + 4, ty + 3), (18, 22, 28), -1)
                                cv2.rectangle(annotated, (tx - 2, ty - th - 4), (tx + tw + 4, ty + 3), color, 1)
                                cv2.putText(
                                    annotated, tag, (tx + 1, ty - 1),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
                                )

                        # JSON-kompaktes Objekt für Blackboard & DeepSeek (ohne große Masken-Arrays)
                        detected.append(
                            {
                                "id": obj_id,
                                "label": d["label"],
                                "source": d.get("source", "yolo"),
                                "conf": float(d["conf"]),
                                "offset_x": float(d["offset_x"]),
                                "offset_y": float(d["offset_y"]),
                                "box_h": float(d["box_h"]),
                                "d_front_m": d.get("d_front_m"),
                                "d_center_m": d.get("d_center_m"),
                                "enu_m": d.get("enu_m"),
                                "width_m": d.get("width_m"),
                                "height_m": d.get("height_m"),
                                "speed_ms": float(d.get("speed_ms", 0.0)),
                                "motion_state": d.get("motion_state", "stationary"),
                                "roof_landing_enu": d.get("roof_landing_enu"),
                                "on_surface": d.get("on_surface"),
                                "occluded_by": d.get("occluded_by"),
                            }
                        )
                except Exception as exc:
                    logger.debug("DirectML YOLO-seg Fehler: %s", exc)

            # Status-HUD oben im Videostream
            with self.state.lock:
                plan_v = self.state.mission_contract.get("plan_version", 0)
                m_status = self.state.mission_contract.get("status", "IDLE")
                track_id = self.state.active_track_id
                desk = self.state.desk_mode

            jpg_bytes = None
            if render_overlay and annotated is not None:
                # 3) Live 2D-RGB->3D Kalman PointCloud: saubere Spur + feste Nummer auf JEDEM Menschen!
                pc_draw = self._last_pc_result or {}
                pc_list = pc_draw.get("person_points", [])
                placed_labels: List[Tuple[int, int]] = []
                ui_s = max(1.0, disp_w / 1000.0)
                max_trail_px = 16.0 * (disp_w / 800.0)
                dot_thick_line = max(1, int(round(ui_s * 0.9)))
                min_lbl_dx = int(round(46 * ui_s))
                min_lbl_dy = int(round(18 * ui_s))
                id_font_s = round(0.26 * ui_s, 2)
                id_thick = max(1, int(round(ui_s * 0.85)))
                for pp in pc_list:
                    if pp.get("state") == "coasting":
                        continue  # Coasting hält ID intern stabil, malt aber keinen Geisterpunkt auf leeren Asphalt!
                    px_d = int(round(float(pp["u_norm"]) * disp_w))
                    py_d = int(round(float(pp["v_norm"]) * disp_h))
                    spd_p = float(pp.get("speed_mps", 0.0))
                    ring_col = (80, 255, 130) if spd_p >= 0.4 else (232, 213, 63)
                    # Feine Bewegungs-Spur (Trail) NUR bei echten Fußgängern (hits>=5, NIE über Gebäude/Bäume!)
                    trail_uv = pp.get("trail_uv") or []
                    if len(trail_uv) >= 3 and 0.45 <= spd_p <= 3.2 and int(pp.get("hits", 0)) >= 5:
                        pts_px = [
                            (int(round(float(tu) * disp_w)), int(round(float(tv) * disp_h)))
                            for tu, tv in trail_uv[-6:]
                        ]
                        am_tr = self._cached_aerial_map
                        pan_tr = self._panoptic
                        b_block_ids = set()
                        if am_tr is not None and pan_tr is not None and pan_tr.aerial_list:
                            for bi, bnm in enumerate(pan_tr.aerial_list):
                                if bnm in ("building_wall", "tree_single"):
                                    b_block_ids.add(bi)
                        for ti in range(len(pts_px) - 1):
                            p0, p1 = pts_px[ti], pts_px[ti + 1]
                            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > max_trail_px:
                                continue
                            # Prüfe Mittelpunkt der Linie: niemals quer über Gebäude oder Bäume zeichnen!
                            if am_tr is not None and b_block_ids:
                                mx_i = max(0, min(am_tr.shape[1] - 1, int(round(((p0[0] + p1[0]) * 0.5 / disp_w) * (am_tr.shape[1] - 1)))))
                                my_i = max(0, min(am_tr.shape[0] - 1, int(round(((p0[1] + p1[1]) * 0.5 / disp_h) * (am_tr.shape[0] - 1)))))
                                if int(am_tr[my_i, mx_i]) in b_block_ids:
                                    continue
                            cv2.line(annotated, p0, p1, (60, 220, 120), dot_thick_line, cv2.LINE_AA)
                    # Ultrafeiner Punkt, sauber skaliert fuer 720p / 1080p / 4K
                    dot_r = max(2, int(round((2.2 if spd_p >= 0.45 else 1.4) * ui_s)))
                    cv2.circle(annotated, (px_d, py_d), dot_r, ring_col, -1, cv2.LINE_AA)
                    # Dezente Mini-ID nur mit ausreichend Abstand (kein schwarzer Kasten-Salat)
                    if all(abs(px_d - lx0) > min_lbl_dx or abs(py_d - ly0) > min_lbl_dy for lx0, ly0 in placed_labels):
                        placed_labels.append((px_d, py_d))
                        num_txt = str(pp["pt_id"])
                        lx = min(disp_w - int(26 * ui_s), px_d + int(4 * ui_s))
                        ly = max(int(30 * ui_s), py_d - int(2 * ui_s))
                        sh = max(1, int(round(ui_s)))
                        cv2.putText(annotated, num_txt, (lx + sh, ly + sh), cv2.FONT_HERSHEY_SIMPLEX, id_font_s, (10, 12, 16), id_thick, cv2.LINE_AA)
                        cv2.putText(annotated, num_txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, id_font_s, ring_col, id_thick, cv2.LINE_AA)

                # 4) Modell 3: Situatives PTZ-Pose/Skelett-Overlay (17 Keypoints + Haltung)
                if self._last_pose_result and self._last_pose_result.get("active"):
                    SituationalPoseAnalyzer.draw_overlay(annotated, self._last_pose_result)

                pc_n = int(pc_draw.get("person_count", 0))
                pc_mov = int(pc_draw.get("moving_person_count", 0))
                pc_pts = int(pc_draw.get("cloud_point_count", 0))
                m2_tag = f"M2:Head({pc_n}P)" if pc_draw.get("head_yolo_active") else "M2:OFF"
                m3_n = int((self._last_pose_result or {}).get("count", 0))
                m3_tag = f"M3:Pose({m3_n} skel)" if (self._pose_m3 and self._pose_m3.available) else "M3:OFF"
                cal_tag = ""
                if mode in ("sim", "video"):
                    pinfo = self._pc_extractor.pose_info()
                    tstat = self.terrain.stats()
                    src_tag = "FIX" if pinfo.get("source") == "fixed" else "SCHÄTZ"
                    cal_tag = (
                        f" | CAM[{src_tag}]:{pinfo.get('pitch_deg')}°/{pinfo.get('height_m')}m"
                        f" | TERRAIN:{tstat['struct_cells']}S/{tstat['ground_cells']}G"
                    )
                res_tag = f"{hd_w}x{hd_h}[4K]" if hd_w >= 3200 else (f"{hd_w}x{hd_h}[HD]" if hd_w >= 1900 else f"{w}x{h}")
                hud = f"{mode.upper()} {res_tag} | M1:Crowd + {m2_tag} + {m3_tag}{cal_tag} | 3D-PC:{pc_n}P ({pc_mov} mov)"
                if track_id is not None:
                    hud += f" | TRACK #{track_id}"
                bar_h = int(round(24 * ui_s))
                cv2.rectangle(annotated, (0, 0), (disp_w, bar_h), (18, 20, 26), -1)
                cv2.putText(
                    annotated,
                    hud,
                    (int(round(10 * ui_s)), int(round(17 * ui_s))),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    round(0.46 * ui_s, 2),
                    (220, 235, 255),
                    max(1, int(round(ui_s))),
                    cv2.LINE_AA,
                )
                ok_enc, jpg_buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                jpg_bytes = jpg_buf.tobytes() if ok_enc else None
                self._last_overlay_ts = time.monotonic()

            # Atomares KI-Overlay-Update für den entkoppelten 20–30-FPS-Display-Thread!
            with self.state.lock:
                cur_active_id = self.state.active_track_id
            seg_polys_now = _extract_seg_polys_norm(
                self._cached_aerial_map,
                self._panoptic.aerial_list if self._panoptic is not None else None,
                depth_map=depth_map,
            )
            with self._overlay_lock:
                self._overlay_snap = {
                    "detected": list(detected),
                    "active_id": cur_active_id,
                    "track_id": track_id,
                    "depth_map": depth_map,
                    "pc_draw": dict(self._last_pc_result or {}),
                    "pose_draw": dict(self._last_pose_result or {}),
                    "seg_polys": seg_polys_now,
                }

            frames += 1
            now = time.monotonic()
            if now - fps_t0 >= 1.0:
                fps = frames / (now - fps_t0)
                self._ai_fps = fps
                frames = 0
                fps_t0 = now
                with self.state.lock:
                    self.state.vision_fps = self._display_fps if self._display_fps > 1.0 else fps
                    self.state.vision_status = f"{self.active_engine} (VID {self._display_fps:.0f} FPS · KI {fps:.1f} Hz)"

            with self.state.lock:
                self.state.yolo_objects = detected

            if hasattr(self.state, "temporal") and self.state.temporal is not None:
                # WICHTIG: Sauberes Rohbild (`frame`) übergeben, NICHT `annotated`!
                # Sonst löst das Flackern unserer eigenen Panoptic-Polygone falsche SCENE_MOTION-Alarme aus!
                with self.state.lock:
                    skill_busy = self.state.active_skill is not None
                telem_motion = dict(telem)
                telem_motion["skill_running"] = skill_busy
                scene_ev = self.state.temporal.update(
                    raw_frame=frame,
                    yolo_objects=detected,
                    telem=telem_motion,
                    active_track_id=track_id,
                )
                if scene_ev is not None:
                    self.state.log_qwen(f"[WATCHER {scene_ev.get('event_type')}] {scene_ev.get('summary')}")
                    self.state.submit_scene_event(scene_ev)

            # AP5: Nicht-blockierender Gimbal-/Yaw-Folgeregler mit 3D-ENU-Rückfall & 8s Hold!
            with self.state.lock:
                skill_owns_motion = self.state.active_skill is not None
            if track_id is not None:
                target = next((o for o in detected if int(o["id"]) == int(track_id)), None)
                if target is not None:
                    self.last_target_seen_ts = now
                    if abs(target["offset_y"]) > 0.10 and (now - self.last_gimbal_update) > 0.15:
                        delta_pitch = max(-8.0, min(8.0, -target["offset_y"] * 8.0))
                        cur_pitch = float(telem.get("gimbal_pitch_deg", 0.0))
                        self.request_gimbal(cur_pitch + delta_pitch)
                        self.last_gimbal_update = now
                    if not desk and not skill_owns_motion and abs(target["offset_x"]) > 0.22 and (now - self.last_yaw_update) > 0.9:
                        yaw_step = max(-8.0, min(8.0, target["offset_x"] * 12.0))
                        self.request_yaw(yaw_step)
                        self.last_yaw_update = now
                else:
                    # AP5: Ist die ID kurz nicht im 2D-Bild -> Gimbal aus 3D-ENU-Position nachführen!
                    if self.world_model is not None and hasattr(self.world_model, "get_landmark_by_id") and (now - self.last_gimbal_update) > 0.22:
                        lm3d = self.world_model.get_landmark_by_id(int(track_id))
                        if lm3d is not None and float(lm3d.get("age_s", 999.0)) <= 12.0:
                            d_enu = self.world_model.drone_enu
                            t_enu = lm3d.get("enu_m") or [0.0, 0.0, 0.0]
                            horiz_d = max(0.35, math.hypot(float(t_enu[0]) - d_enu[0], float(t_enu[1]) - d_enu[1]))
                            tgt_z = float(t_enu[2]) + min(2.0, float(lm3d.get("height_m") or 0.0) * 0.5)
                            dz = max(-2.0, float(d_enu[2]) - tgt_z)
                            want_pitch = max(-90.0, min(10.0, -math.degrees(math.atan2(dz, horiz_d))))
                            self.request_gimbal(want_pitch)
                            self.last_gimbal_update = now
                            if not desk and not skill_owns_motion and (now - self.last_yaw_update) > 1.0:
                                rel_ang = float(lm3d.get("rel_angle_deg") or 0.0)
                                if abs(rel_ang) > 18.0:
                                    self.request_yaw(max(-15.0, min(15.0, rel_ang * 0.5)))
                                    self.last_yaw_update = now
                    if not skill_owns_motion and self.last_target_seen_ts > 0 and (now - self.last_target_seen_ts) > self.target_lost_hold_sec:
                        self.drone.hover(from_watchdog=False)
                        with self.state.lock:
                            self.state.active_track_id = None
                        self.state.log_qwen(f"Track #{track_id} nach {self.target_lost_hold_sec:.0f}s Hold verloren -> Hover.")
                        self.last_target_seen_ts = 0.0

            # Sanftes Pacing (DirectML liefert >30 FPS -> ~20 Hz Zielrate spart Strom/Wärme)
            time.sleep(0.025 if mode == "sim" else 0.012)

        if self._webcam is not None:
            self._webcam.release()
