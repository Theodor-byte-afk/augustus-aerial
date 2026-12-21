"""
Schicht 2 — Wahrnehmungs-Pipeline (`augustus/perception/pipeline.py`)
=====================================================================
Bündelt die bewährten Edge-KI-Modelle (DirectML GPU) hinter dem festen Vertrag
`SensorFrame -> PerceptionFrame`:
  - M1: Vortrainiertes VisDrone-YOLO11s (1280px) + Gamma/CLAHE Nacht-Boost
  - M2: Kopfpunkt-Detektion (HeadYOLO + P2PNet-VisDrone-CC)
  - M3: Situatives Skelett (augustus_m3_pose_960 — nur bei Verdacht / ROI)
  - Tiefe: Depth Anything V2 (relativ, wird in Schicht 3 per Laser geeicht)
  - Szene: SegFormer (Gebäude, Buden, Bäume, Wege)
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from augustus.contracts import HeadPoint, PerceptionFrame, SensorFrame


class PerceptionPipeline:
    """Kapselt alle Wahrnehmungsmodelle der Schicht 2 mit sauberem Lazy-Loading."""

    def __init__(
        self,
        enable_yolo: bool = True,
        enable_heads: bool = True,
        enable_pose: bool = True,
        enable_depth: bool = True,
        enable_panoptic: bool = True,
    ) -> None:
        self.enable_yolo = bool(enable_yolo)
        self.enable_heads = bool(enable_heads)
        self.enable_pose = bool(enable_pose)
        self.enable_depth = bool(enable_depth)
        self.enable_panoptic = bool(enable_panoptic)
        self._loaded = False
        self._m1: Any = None
        self._m1b_coco: Any = None
        self._head_yolo: Any = None
        self._p2pnet: Any = None
        self._pose_m3: Any = None
        self._depth_est: Any = None
        self._panoptic: Any = None
        self._frame_idx = 0
        self._last_pose: Dict[str, Any] = {}
        self._last_m1b_vehs: List[Dict[str, Any]] = []
        self._last_depth_map: Optional[np.ndarray] = None
        self._last_aerial_map: Any = None
        self._last_aerial_list: Optional[List[str]] = None

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        if self.enable_yolo:
            from vision_tracker import _DirectMLYoloSeg

            env_m1 = os.getenv("AUGUSTUS_M1_MODEL", "").strip()
            candidates = [
                Path(env_m1) if env_m1 else None,
                Path("local_llm/models/visdrone_yolo/visdrone_yolo11s_1280.onnx"),
                Path("local_llm/models/visdrone_yolo/visdrone_yolo11m_1280.onnx"),
                Path("local_llm/models/augustus_crowd/augustus_crowd_1280.onnx"),
            ]
            for c in candidates:
                if c is not None and c.exists():
                    self._m1 = _DirectMLYoloSeg(c)
                    break
            # Zweites leichtes COCO-YOLO11s-seg (~30 ms) für stabile Fahrzeug-/Objektklassen (car/truck/bus/motorcycle)
            coco_p = Path("local_llm/models/yolo_seg/yolo11s-seg.onnx")
            if coco_p.exists():
                self._m1b_coco = _DirectMLYoloSeg(coco_p)

        if self.enable_heads:
            from live_pointcloud import HeadYoloDetector, P2PNetHeadLocalizer

            hy = HeadYoloDetector()
            if hy.available:
                self._head_yolo = hy
            p2p = P2PNetHeadLocalizer()
            if p2p.available:
                self._p2pnet = p2p

        if self.enable_pose:
            from situational_pose import SituationalPoseAnalyzer

            pm = SituationalPoseAnalyzer(conf_thresh=0.18)
            if pm.available:
                self._pose_m3 = pm

        if self.enable_depth:
            try:
                from depth_estimator import DepthEstimator

                de = DepthEstimator(state=None, drone=None)
                if de._load_model() and de.ready:
                    self._depth_est = de
            except Exception:
                self._depth_est = None

        if self.enable_panoptic:
            from panoptic_segmenter import PanopticSegmenter

            ps = PanopticSegmenter()
            if ps.ready:
                self._panoptic = ps

    def status(self) -> Dict[str, Any]:
        return {
            "m1_loaded": self._m1 is not None,
            "m2_head_yolo": self._head_yolo is not None,
            "m2_p2pnet": self._p2pnet is not None,
            "m3_pose": self._pose_m3 is not None,
            "depth_v2": self._depth_est is not None,
            "panoptic": self._panoptic is not None,
        }

    def process(
        self,
        sensor_frame: SensorFrame,
        depth_map_rel: Optional[np.ndarray] = None,
        run_pose_roi: Optional[tuple] = None,
        density_hint_pm2: float = 0.0,
        pose_trigger: bool = False,
        adaptive_schedule: bool = True,
    ) -> PerceptionFrame:
        self.load()
        t0 = time.perf_counter()
        self._frame_idx += 1

        hd_bgr = sensor_frame.frame_bgr
        hd_h, hd_w = hd_bgr.shape[:2]
        work_bgr = cv2.resize(hd_bgr, (1280, 720), interpolation=cv2.INTER_AREA) if (hd_w > 1280 or hd_h > 720) else hd_bgr

        detections: List[Dict[str, Any]] = []
        boosted_bgr = None
        if self._m1 is not None:
            from vision_tracker import _apply_night_boost

            boosted_bgr = _apply_night_boost(work_bgr)
            raw_m1 = self._m1.predict(
                boosted_bgr,
                conf_thresh=0.14,
                iou_thresh=0.45,
                max_det=160,
            )
            for d in raw_m1:
                lbl = str(d.get("label") or "").lower()
                c_val = float(d.get("conf", 0.0))
                if lbl in ("person", "head"):
                    if c_val >= 0.18:
                        detections.append(d)
                elif lbl in ("car", "van", "truck", "bus", "motorcycle", "bicycle"):
                    if c_val >= 0.48:
                        detections.append(d)

        # M1b COCO-YOLO11s-seg (~30 ms, alle 4 Frames): stärkt Fahrzeugklassen UND Nahbereichs-Personen
        if self._m1b_coco is not None and ((not adaptive_schedule) or self._frame_idx <= 2 or self._frame_idx % 4 == 0):
            coco_in = boosted_bgr if boosted_bgr is not None else work_bgr
            coco_raw = self._m1b_coco.predict(coco_in, conf_thresh=0.35, iou_thresh=0.45, max_det=50)
            self._last_m1b_vehs = [
                d for d in coco_raw
                if (str(d.get("label") or "").lower() in ("car", "van", "truck", "bus", "motorcycle", "bicycle") and float(d.get("conf", 0.0)) >= 0.48)
                or (str(d.get("label") or "").lower() == "person" and float(d.get("conf", 0.0)) >= 0.35)
            ]
        if self._last_m1b_vehs:
            detections.extend(self._last_m1b_vehs)

        # Adaptive GPU-Taktung (max. Punkt-Hz für schnelles Rennen / Flucht-Tracking!):
        #   - M1 VisDrone läuft JEDEN Tick als schneller Haupt-Detektor (~80-100 ms).
        #   - M2 HeadYOLO läuft alle 3 Ticks, M2b P2PNet nur bei wirklich dichter Menge (>= 2.0 Pers./m² oder >= 120 Pers.).
        #   - M1b COCO läuft alle 6 Ticks (Fahrzeuge + Nahbereich).
        #   - M3 Pose läuft alle 3 Ticks (2-ROI-Scan für liegende/kämpfende Personen).
        #   - Depth Anything V2 läuft alle 20 Ticks, Panoptic alle 60 Ticks (statische Umgebung).
        m1_person_cnt = sum(1 for d in detections if str(d.get("label") or "").lower() in ("person", "head"))
        dense_scene = (float(density_hint_pm2) >= 2.0) or (m1_person_cnt >= 120)
        run_head_yolo = (not adaptive_schedule) or (self._frame_idx <= 2) or (self._frame_idx % 3 == 0)
        run_p2pnet = (not adaptive_schedule) or (self._frame_idx == 1) or (self._frame_idx % 3 == 1 and dense_scene)

        heads: List[HeadPoint] = []
        if self._head_yolo is not None and run_head_yolo:
            for ux, vy, conf, src in self._head_yolo.detect_heads(hd_bgr):
                heads.append(HeadPoint(u_norm=ux / float(hd_w), v_norm=vy / float(hd_h), conf=float(conf), source=src))

        if self._p2pnet is not None and run_p2pnet:
            for ux, vy, conf in self._p2pnet.predict_heads(hd_bgr):
                heads.append(HeadPoint(u_norm=ux / float(hd_w), v_norm=vy / float(hd_h), conf=float(conf), source="p2pnet"))

        # M3 Pose: 2-ROI-Scan (Übersicht + 2x-Zoom auf Platzmitte) alle 3 Ticks für hohe KI-Hz bei zuverlässiger Notfall-Erkennung!
        if self._pose_m3 is not None and (run_pose_roi is not None or (pose_trigger and (self._frame_idx <= 1 or self._frame_idx % 3 == 1))):
            if run_pose_roi is not None:
                self._last_pose = self._pose_m3.analyze_roi(hd_bgr, roi_norm=run_pose_roi, conf_thresh=0.15)
            else:
                rois = [
                    (0.02, 0.34, 0.98, 1.0),
                    (0.24, 0.32, 0.76, 0.66),
                ]
                self._last_pose = self._pose_m3.analyze_multi_roi(hd_bgr, rois_norm=rois, conf_thresh=0.15)
        elif not pose_trigger and run_pose_roi is None:
            self._last_pose = {}

        # Panoptic (SegFormer ADE20K) für automatische 3D-Umgebungsrekonstruktion (Gebäude/Buden/Bäume/Boden):
        # Läuft sofort beim 1. Frame und danach nur alle 60 Frames (~8-10 s), damit hohe Sprint-Hz erhalten bleiben.
        if self._panoptic is not None and (self._last_aerial_map is None or self._frame_idx % 60 == 1):
            try:
                res_p = self._panoptic.segment_frame(work_bgr)
                if isinstance(res_p, tuple) and len(res_p) >= 2:
                    self._last_aerial_map = res_p[1]
                self._last_aerial_list = list(getattr(self._panoptic, "aerial_list", []) or [])
            except Exception:
                pass

        # Depth Anything V2 (alle 20 Frames gecacht -> spart GPU-Zeit für hohe Sprint-Hz!)
        out_depth = depth_map_rel
        if out_depth is None and self._depth_est is not None:
            if self._last_depth_map is None or self._frame_idx % 20 == 1:
                try:
                    self._depth_est.estimate_frame(work_bgr)
                    dm_res = self._depth_est.get_depth_map()
                    dm = dm_res[0] if isinstance(dm_res, tuple) else dm_res
                    if dm is not None and getattr(dm, "size", 0) > 0:
                        self._last_depth_map = dm
                except Exception:
                    pass
            out_depth = self._last_depth_map

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return PerceptionFrame(
            cam_id=sensor_frame.cam_id,
            pose=sensor_frame.pose,
            ts_wall=sensor_frame.ts_wall,
            ts_mono=sensor_frame.ts_mono,
            frame_w=hd_w,
            frame_h=hd_h,
            detections=detections,
            head_points=heads,
            depth_map_rel=out_depth,
            aerial_map=self._last_aerial_map,
            aerial_list=self._last_aerial_list,
            pose_result=dict(self._last_pose),
            laser_points=list(sensor_frame.laser_points),
            inference_ms=dt_ms,
        )
