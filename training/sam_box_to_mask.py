#!/usr/bin/env python3
"""
SAM / FastSAM Box-zu-Polygon Auto-Masker (`training/sam_box_to_mask.py`).

Verwandelt Bounding-Box-Datensätze (z. B. VisDrone-2019-DET, WAID Wildlife) automatisch
in pixelgenaue YOLO-seg-Polygone, damit erodierte Tiefenmasken nicht durch grobe
Rechtecke verfälscht werden!

Unterstützte Backends (automatisch gewählt):
1. `sam`     : Ultralytics SAM 2 (`sam2_t.pt` / `sam2_b.pt`) oder `mobile_sam.pt` (Box-Prompt -> exakte Maske)
2. `fastsam` : Ultralytics `FastSAM-s.pt` (sehr schnell auf GPU/Colab)
3. `grabcut` : Deterministischer lokaler OpenCV-Fallback (0 MB Download, schneidet Hintergrund-Ecken ab)
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def mask_to_norm_polygon(
    mask_u8: np.ndarray, img_w: int, img_h: int, max_pts: int = 32, min_area_px: float = 16.0
) -> Optional[List[Tuple[float, float]]]:
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area_px:
        return None
    eps = 0.012 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, eps, True).reshape(-1, 2)
    if len(approx) < 3:
        return None
    if len(approx) > max_pts:
        idx = np.linspace(0, len(approx) - 1, max_pts, dtype=int)
        approx = approx[idx]
    return [
        (round(max(0.0, min(1.0, float(x) / img_w)), 5), round(max(0.0, min(1.0, float(y) / img_h)), 5))
        for x, y in approx
    ]


class BoxToPolygonConverter:
    """Konvertiert [x1, y1, x2, y2]-Boxen auf einem Bild via SAM / GrabCut zu sauberen Polygonen."""

    def __init__(self, backend: str = "auto", weights: str = "mobile_sam.pt") -> None:
        self.requested_backend = backend
        self.weights = weights
        self.active_backend = "grabcut"
        self._model = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.requested_backend in ("grabcut", "rect"):
            self.active_backend = self.requested_backend
            return
        try:
            if self.requested_backend == "fastsam":
                from ultralytics import FastSAM

                self._model = FastSAM(self.weights if "fastsam" in self.weights.lower() else "FastSAM-s.pt")
                self.active_backend = "fastsam"
                return
            if self.requested_backend in ("sam", "auto"):
                # Im Modus "auto" nur laden, wenn Gewichtsdatei lokal bereits vorhanden (kein unerwarteter Riesen-Download)
                if self.requested_backend == "auto" and not Path(self.weights).exists():
                    self.active_backend = "grabcut"
                    return
                from ultralytics import SAM

                self._model = SAM(self.weights)
                self.active_backend = "sam"
                return
        except Exception as exc:
            logger.warning("SAM/FastSAM nicht geladen (%s) -> nutze GrabCut-Fallback.", exc)
            self.active_backend = "grabcut"

    @staticmethod
    def _rect_poly(box: Tuple[float, float, float, float], w: int, h: int) -> List[Tuple[float, float]]:
        x1, y1, x2, y2 = box
        return [
            (round(max(0.0, min(1.0, x1 / w)), 5), round(max(0.0, min(1.0, y1 / h)), 5)),
            (round(max(0.0, min(1.0, x2 / w)), 5), round(max(0.0, min(1.0, y1 / h)), 5)),
            (round(max(0.0, min(1.0, x2 / w)), 5), round(max(0.0, min(1.0, y2 / h)), 5)),
            (round(max(0.0, min(1.0, x1 / w)), 5), round(max(0.0, min(1.0, y2 / h)), 5)),
        ]

    @staticmethod
    def _grabcut_poly(bgr: np.ndarray, box: Tuple[float, float, float, float]) -> Optional[List[Tuple[float, float]]]:
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        bw, bh = x2 - x1, y2 - y1
        # Sehr kleine Boxen (<18 px) oder Riesenboxen -> saubere abgerundete 8-Punkt-Kontur statt langsamem GrabCut
        if bw < 18 or bh < 18 or bw * bh > (w * h * 0.65):
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            rx, ry = bw * 0.48, bh * 0.48
            pts = []
            for a in range(8):
                ang = a * (np.pi / 4.0)
                px = max(0.0, min(1.0, (cx + rx * np.cos(ang)) / w))
                py = max(0.0, min(1.0, (cy + ry * np.sin(ang)) / h))
                pts.append((round(float(px), 5), round(float(py), 5)))
            return pts

        pad = max(6, int(min(bw, bh) * 0.25))
        rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
        rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = bgr[ry1:ry2, rx1:rx2]
        ch, cw = crop.shape[:2]
        if ch < 12 or cw < 12:
            return None

        rect = (max(1, x1 - rx1), max(1, y1 - ry1), max(2, bw - 1), max(2, bh - 1))
        if rect[0] + rect[2] >= cw:
            rect = (rect[0], rect[1], max(2, cw - rect[0] - 1), rect[3])
        if rect[1] + rect[3] >= ch:
            rect = (rect[0], rect[1], rect[2], max(2, ch - rect[1] - 1))

        mask = np.zeros((ch, cw), dtype=np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(crop, mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
            bin_m = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            full_m = np.zeros((h, w), dtype=np.uint8)
            full_m[ry1:ry2, rx1:rx2] = bin_m
            poly = mask_to_norm_polygon(full_m, w, h, max_pts=24, min_area_px=max(16.0, bw * bh * 0.15))
            return poly
        except Exception:
            return None

    def convert_boxes(
        self, bgr: np.ndarray, boxes_xyxy: List[Tuple[float, float, float, float]]
    ) -> List[List[Tuple[float, float]]]:
        h, w = bgr.shape[:2]
        if not boxes_xyxy:
            return []

        if self._model is not None and self.active_backend == "sam":
            try:
                res = self._model.predict(bgr, bboxes=[list(b) for b in boxes_xyxy], verbose=False)
                if res and res[0].masks is not None:
                    polys: List[List[Tuple[float, float]]] = []
                    masks = res[0].masks.data.cpu().numpy()
                    for idx, box in enumerate(boxes_xyxy):
                        poly = None
                        if idx < len(masks):
                            m_u8 = (cv2.resize(masks[idx], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8) * 255
                            poly = mask_to_norm_polygon(m_u8, w, h, max_pts=32)
                        polys.append(poly if poly is not None else self._rect_poly(box, w, h))
                    return polys
            except Exception as exc:
                logger.warning("SAM Inferenz-Fallback auf GrabCut: %s", exc)

        if self.active_backend == "rect":
            return [self._rect_poly(b, w, h) for b in boxes_xyxy]

        out: List[List[Tuple[float, float]]] = []
        for b in boxes_xyxy:
            poly = self._grabcut_poly(bgr, b)
            out.append(poly if poly is not None else self._rect_poly(b, w, h))
        return out
