"""
Augustus Aerial — Modell 3: Situatives PTZ-Zoom Skeleton- & Haltungsmodul (`situational_pose.py`)
================================================================================================
Läuft gezielt auf PTZ-Ausschnitten, Verdachts-ROIs oder dem Vordergrund-Sektor (kein teurer
Vollbild-Dauerlauf über winzige 10px-Köpfe):
  - DirectML ONNX-Inferenz auf `local_llm/models/augustus_pose/augustus_m3_pose_960.onnx`
    (trainiert mit 92.5 % Box-mAP50 und 73.0 % Keypoint-mAP50)
  - Thread-sicher über `DML_GPU_LOCK` (AMD RX 5700 XT DirectML)
  - Automatischer Nacht-/Schatten-Boost (LAB-CLAHE) bei dunklen Event-Szenen
  - Erklärbare geometrische 17-Keypoint-Haltungsanalyse (optional angereichert durch
    `posture_classifier.joblib`, falls `scikit-learn` installiert ist):
      * `lying`          (waagerechter Torso / Person am Boden -> Sanitätsdienst-Vorschlag)
      * `helper_circle`  (hockende/kniende Helfer um eine Person)
      * `slumped`        (zusammengesunken / stark vorgebeugt)
      * `scuffle`        (erhobene Arme / Konfrontationshaltung)
      * `normal`         (stehend / gehend)
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from depth_estimator import DML_GPU_LOCK
except Exception:
    DML_GPU_LOCK = threading.RLock()

logger = logging.getLogger("situational_pose")

# 17-Keypoint COCO Skeleton Edges
COCO_SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

POSTURE_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "normal": (232, 213, 63),        # Augustus Cyan (#3FD5E8 in BGR)
    "helper_circle": (60, 200, 255), # Amber
    "slumped": (60, 180, 255),       # Orange-Amber
    "scuffle": (70, 80, 255),        # Alert Red
    "lying": (60, 60, 255),          # Critical Red
}


class SituationalPoseAnalyzer:
    """Modell 3 (DirectML ONNX): 17-Keypoint-Skelett & Notfall-/Haltungs-Klassifikation auf PTZ-/ROI-Ausschnitten."""

    MODEL_ONNX = Path("local_llm/models/augustus_pose/augustus_m3_pose_960.onnx")
    CLF_JOBLIB = Path("local_llm/models/augustus_pose/posture_classifier.joblib")

    def __init__(
        self,
        conf_thresh: float = 0.22,
        iou_thresh: float = 0.45,
        max_det: int = 32,
        model_path: Optional[Path] = None,
    ) -> None:
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.max_det = int(max_det)
        self._model_path = Path(model_path) if model_path is not None else self.MODEL_ONNX
        self._sess = None
        self._inp_name = ""
        self.imgsz = 960
        self.provider = "none"
        self._clf_bundle = None
        self._lock = threading.Lock()
        self.last_result: Dict[str, Any] = {
            "active": False,
            "model": "none",
            "skeletons": [],
            "counts": {},
            "alerts": [],
            "roi_norm": None,
            "ms": 0.0,
            "t": 0.0,
        }
        self._try_load()

    @property
    def available(self) -> bool:
        return self._sess is not None

    def _try_load(self) -> None:
        if not self._model_path.exists():
            logger.info("M3 Pose ONNX nicht gefunden: %s", self._model_path)
            return
        try:
            import onnxruntime as ort  # type: ignore

            with DML_GPU_LOCK:
                sess = ort.InferenceSession(
                    str(self._model_path),
                    providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                )
            inp = sess.get_inputs()[0]
            sh = inp.shape
            self.imgsz = int(sh[2]) if (len(sh) == 4 and isinstance(sh[2], int)) else 960
            self._inp_name = inp.name
            self._sess = sess
            provs = sess.get_providers()
            self.provider = "DirectML-GPU" if "DmlExecutionProvider" in provs else "CPU"
            logger.info("M3 Situatives Pose-Modell geladen: %s (%dpx, %s)", self._model_path.name, self.imgsz, self.provider)
        except Exception as exc:
            logger.warning("M3 Pose ONNX konnte nicht geladen werden: %s", exc)
            self._sess = None

        if self.CLF_JOBLIB.exists():
            try:
                import joblib  # type: ignore

                self._clf_bundle = joblib.load(str(self.CLF_JOBLIB))
                logger.info("M3 Posture-Classifier geladen (%d Klassen)", len(self._clf_bundle.get("classes", [])))
            except Exception:
                # Sauberer deterministischer Geometrie-Fallback, wenn scikit-learn nicht installiert ist
                self._clf_bundle = None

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

    @staticmethod
    def _classify_posture(
        bw: float,
        bh: float,
        kpts_xyc: np.ndarray,
        clf_bundle: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, float, Dict[str, float]]:
        """Erklärbare geometrische Haltungsklassifikation aus 17 COCO-Keypoints (Pixel oder normiert)."""
        aspect = float(bw) / max(1e-4, float(bh))

        def mid(a: int, b: int) -> Tuple[np.ndarray, bool]:
            va, vb = kpts_xyc[a, 2] >= 0.25, kpts_xyc[b, 2] >= 0.25
            if va and vb:
                return (kpts_xyc[a, :2] + kpts_xyc[b, :2]) * 0.5, True
            if va:
                return kpts_xyc[a, :2], True
            if vb:
                return kpts_xyc[b, :2], True
            return np.zeros(2, dtype=np.float32), False

        sh, ok_sh = mid(5, 6)
        hp, ok_hp = mid(11, 12)
        kn, ok_kn = mid(13, 14)
        ak, ok_ak = mid(15, 16)
        wr, ok_wr = mid(9, 10)

        if ok_sh and ok_hp:
            dx = float(sh[0] - hp[0])
            dy = float(hp[1] - sh[1])
            torso_angle = abs(math.degrees(math.atan2(abs(dx), max(1e-5, abs(dy)))))
            torso_dy_norm = dy / max(1e-4, float(bh))
        else:
            torso_angle = 80.0 if aspect > 1.35 else 12.0
            torso_dy_norm = 0.0

        wrist_above_sh = float((sh[1] - wr[1]) / max(1e-4, float(bh))) if (ok_sh and ok_wr) else 0.0
        hip_to_ankle = float((ak[1] - hp[1]) / max(1e-4, float(bh))) if (ok_hp and ok_ak) else 0.38
        hip_to_knee = float((kn[1] - hp[1]) / max(1e-4, float(bh))) if (ok_hp and ok_kn) else 0.22
        vis_ratio = float(np.mean(kpts_xyc[:, 2] >= 0.25))

        feats = {
            "aspect_wh": round(aspect, 2),
            "torso_angle_deg": round(torso_angle, 1),
            "wrist_above_sh": round(wrist_above_sh, 2),
            "hip_to_ankle": round(hip_to_ankle, 2),
            "vis_ratio": round(vis_ratio, 2),
        }

        # Harte, überprüfbare Geometrie-Regeln (EU-AI-Act-nachvollziehbar)
        # WICHTIG: Nur als "lying" einstufen wenn Schultern UND Hüfte sichtbar sind (verhindert Fehlalarm bei Oberkörper am Schreibtisch!)
        if ok_sh and ok_hp and ((torso_angle >= 52.0 and aspect >= 1.25) or aspect >= 1.55):
            return "lying", 0.88, feats
        if ok_sh and ok_wr and wrist_above_sh >= 0.16 and vis_ratio >= 0.35:
            return "scuffle", 0.72, feats
        if ok_hp and ok_ak and hip_to_ankle <= 0.19 and torso_angle >= 28.0:
            return "helper_circle", 0.74, feats
        if ok_sh and ok_hp and 38.0 <= torso_angle < 60.0:
            return "slumped", 0.68, feats

        if clf_bundle is not None and clf_bundle.get("model") is not None:
            try:
                vec = np.array(
                    [[aspect, torso_angle, torso_dy_norm, wrist_above_sh, hip_to_ankle, hip_to_knee, vis_ratio]],
                    dtype=np.float32,
                )
                probs = clf_bundle["model"].predict_proba(vec)[0]
                best_i = int(np.argmax(probs))
                p_best = float(probs[best_i])
                cls_name = str(clf_bundle["classes"][best_i])
                if p_best >= 0.65:
                    return cls_name, round(p_best, 2), feats
            except Exception:
                pass

        return "normal", 0.85, feats

    def analyze_roi(
        self,
        bgr: np.ndarray,
        roi_norm: Tuple[float, float, float, float] = (0.42, 0.38, 1.0, 1.0),
        conf_thresh: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Analysiert einen PTZ-/Verdachts-Ausschnitt mit M3 ONNX (17 Keypoints + Haltungs-Klassifikation)."""
        t0 = time.perf_counter()
        if self._sess is None or bgr is None or bgr.size == 0:
            return self.last_result

        H, W = bgr.shape[:2]
        rx1 = max(0, min(W - 32, int(round(roi_norm[0] * W))))
        ry1 = max(0, min(H - 32, int(round(roi_norm[1] * H))))
        rx2 = max(rx1 + 32, min(W, int(round(roi_norm[2] * W))))
        ry2 = max(ry1 + 32, min(H, int(round(roi_norm[3] * H))))
        crop = bgr[ry1:ry2, rx1:rx2]
        ch, cw = crop.shape[:2]

        # Automatischer Nacht-/Schatten-Boost (LAB-CLAHE) fuer dunkle Event-Ausschnitte
        scan = crop
        if float(np.mean(crop)) < 118.0:
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
            scan = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)

        lb, ratio, (pad_x, pad_y) = self._letterbox(scan, self.imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])

        with self._lock, DML_GPU_LOCK:
            outs = self._sess.run(None, {self._inp_name: inp})

        # YOLO11-pose Output: (1, 56, N) -> (N, 56): [cx, cy, bw, bh, score, 17*(x, y, c)]
        pred = outs[0][0].T
        thr = self.conf_thresh if conf_thresh is None else float(conf_thresh)
        scores = pred[:, 4]
        keep = scores >= thr
        skeletons: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}
        alerts: List[Dict[str, Any]] = []

        if np.any(keep):
            p = pred[keep]
            s = scores[keep]
            cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
            boxes = [[float(cx[i] - bw[i] * 0.5), float(cy[i] - bh[i] * 0.5), float(bw[i]), float(bh[i])] for i in range(len(s))]
            idxs = cv2.dnn.NMSBoxes(boxes, s.tolist(), thr, self.iou_thresh)
            if len(idxs) > 0:
                for rank, ii in enumerate(np.array(idxs).reshape(-1)[: self.max_det]):
                    row = p[int(ii)]
                    bx1 = max(0.0, min(float(cw), (float(row[0] - row[2] * 0.5) - pad_x) / ratio))
                    by1 = max(0.0, min(float(ch), (float(row[1] - row[3] * 0.5) - pad_y) / ratio))
                    bx2 = max(0.0, min(float(cw), (float(row[0] + row[2] * 0.5) - pad_x) / ratio))
                    by2 = max(0.0, min(float(ch), (float(row[1] + row[3] * 0.5) - pad_y) / ratio))
                    if (bx2 - bx1) < 8 or (by2 - by1) < 10:
                        continue

                    kpts = row[5:56].reshape(17, 3).copy()
                    kpts[:, 0] = np.clip((kpts[:, 0] - pad_x) / ratio, 0.0, float(cw))
                    kpts[:, 1] = np.clip((kpts[:, 1] - pad_y) / ratio, 0.0, float(ch))

                    posture, p_conf, feats = self._classify_posture(bx2 - bx1, by2 - by1, kpts, self._clf_bundle)
                    counts[posture] = counts.get(posture, 0) + 1

                    # Globale normierte Bildkoordinaten [0..1]
                    gx1n = (rx1 + bx1) / float(W)
                    gy1n = (ry1 + by1) / float(H)
                    gx2n = (rx1 + bx2) / float(W)
                    gy2n = (ry1 + by2) / float(H)
                    kpts_global_norm = [
                        [round((rx1 + float(kpts[k, 0])) / float(W), 4), round((ry1 + float(kpts[k, 1])) / float(H), 4), round(float(kpts[k, 2]), 2)]
                        for k in range(17)
                    ]
                    skel_rec = {
                        "id": rank + 1,
                        "conf": round(float(s[int(ii)]), 2),
                        "posture": posture,
                        "posture_conf": p_conf,
                        "bbox_norm": [round(gx1n, 4), round(gy1n, 4), round(gx2n, 4), round(gy2n, 4)],
                        "kpts_norm": kpts_global_norm,
                        "features": feats,
                    }
                    skeletons.append(skel_rec)
                    if posture in ("lying", "helper_circle", "slumped", "scuffle"):
                        alerts.append({
                            "posture": posture,
                            "conf": p_conf,
                            "center_norm": [round((gx1n + gx2n) * 0.5, 4), round((gy1n + gy2n) * 0.5, 4)],
                        })

        res = {
            "active": True,
            "model": f"augustus_m3_pose_{self.imgsz} ({self.provider})",
            "skeletons": skeletons,
            "count": len(skeletons),
            "counts": counts,
            "alerts": alerts,
            "roi_norm": [round(rx1 / float(W), 3), round(ry1 / float(H), 3), round(rx2 / float(W), 3), round(ry2 / float(H), 3)],
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "t": round(time.time(), 2),
        }
        self.last_result = res
        return res

    def analyze_multi_roi(
        self,
        bgr: np.ndarray,
        rois_norm: List[Tuple[float, float, float, float]],
        conf_thresh: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Scannt mehrere Vordergrund-/PTZ-ROIs und verschmilzt alle 17-Keypoint-Skelette per Duplikat-NMS."""
        t0 = time.perf_counter()
        if self._sess is None or bgr is None or bgr.size == 0 or not rois_norm:
            return self.last_result

        all_skels: List[Dict[str, Any]] = []
        for roi in rois_norm:
            r_sub = self.analyze_roi(bgr, roi_norm=roi, conf_thresh=conf_thresh)
            all_skels.extend(r_sub.get("skeletons") or [])

        # Deduplizieren ueber Box-Mittelpunkt im normierten Bildraum (Abstand < 0.024 = gleiche Person)
        all_skels.sort(key=lambda s: -float(s.get("conf", 0.0)))
        merged: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}
        alerts: List[Dict[str, Any]] = []
        for sk in all_skels:
            b = sk["bbox_norm"]
            cx, cy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
            dup = False
            for m in merged:
                mb = m["bbox_norm"]
                mcx, mcy = (mb[0] + mb[2]) * 0.5, (mb[1] + mb[3]) * 0.5
                if (cx - mcx) ** 2 + (cy - mcy) ** 2 < (0.024 ** 2):
                    dup = True
                    break
            if dup:
                continue
            sk["id"] = len(merged) + 1
            merged.append(sk)
            pos = str(sk.get("posture", "normal"))
            counts[pos] = counts.get(pos, 0) + 1
            if pos in ("lying", "helper_circle", "slumped", "scuffle"):
                alerts.append({"posture": pos, "conf": sk.get("posture_conf", 0.6), "center_norm": [round(cx, 4), round(cy, 4)]})

        # Gesamt-Umhüllung der gescannten ROIs
        u_roi = [
            round(min(r[0] for r in rois_norm), 3),
            round(min(r[1] for r in rois_norm), 3),
            round(max(r[2] for r in rois_norm), 3),
            round(max(r[3] for r in rois_norm), 3),
        ]
        res = {
            "active": True,
            "model": f"augustus_m3_pose_{self.imgsz} ({self.provider})",
            "skeletons": merged,
            "count": len(merged),
            "counts": counts,
            "alerts": alerts,
            "roi_norm": u_roi,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "t": round(time.time(), 2),
        }
        self.last_result = res
        return res

    @staticmethod
    def draw_overlay(frame: np.ndarray, pose_res: Optional[Dict[str, Any]]) -> None:
        """Zeichnet das PTZ-Prüffenster + 17-Keypoint-Skelette im sauberen Augustus-Stil ins Live-Bild."""
        if not pose_res or not pose_res.get("active"):
            return
        H, W = frame.shape[:2]
        roi = pose_res.get("roi_norm")
        if roi and len(roi) == 4:
            x1, y1 = int(round(roi[0] * W)), int(round(roi[1] * H))
            x2, y2 = int(round(roi[2] * W)), int(round(roi[3] * H))
            # Dezente Ecken-Markierung fuer das situative M3-PTZ-Prüffenster
            col_roi = (180, 165, 50)
            cl = 16
            cv2.line(frame, (x1, y1), (x1 + cl, y1), col_roi, 1, cv2.LINE_AA)
            cv2.line(frame, (x1, y1), (x1, y1 + cl), col_roi, 1, cv2.LINE_AA)
            cv2.line(frame, (x2 - 1, y1), (x2 - 1 - cl, y1), col_roi, 1, cv2.LINE_AA)
            cv2.line(frame, (x2 - 1, y1), (x2 - 1, y1 + cl), col_roi, 1, cv2.LINE_AA)
            cv2.line(frame, (x1, y2 - 1), (x1 + cl, y2 - 1), col_roi, 1, cv2.LINE_AA)
            cv2.line(frame, (x1, y2 - 1), (x1, y2 - 1 - cl), col_roi, 1, cv2.LINE_AA)
            cv2.line(frame, (x2 - 1, y2 - 1), (x2 - 1 - cl, y2 - 1), col_roi, 1, cv2.LINE_AA)
            cv2.line(frame, (x2 - 1, y2 - 1), (x2 - 1, y2 - 1 - cl), col_roi, 1, cv2.LINE_AA)
            lbl_roi = f"M3 PTZ-POSE ROI ({pose_res.get('count', 0)} skel)"
            cv2.putText(frame, lbl_roi, (x1 + 6, max(28, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col_roi, 1, cv2.LINE_AA)

        for sk in pose_res.get("skeletons") or []:
            posture = str(sk.get("posture", "normal"))
            col = POSTURE_COLORS_BGR.get(posture, (232, 213, 63))
            kpts = sk.get("kpts_norm") or []
            if len(kpts) == 17:
                for a, b in COCO_SKELETON_EDGES:
                    if kpts[a][2] >= 0.25 and kpts[b][2] >= 0.25:
                        pa = (int(round(kpts[a][0] * W)), int(round(kpts[a][1] * H)))
                        pb = (int(round(kpts[b][0] * W)), int(round(kpts[b][1] * H)))
                        cv2.line(frame, pa, pb, col, 1, cv2.LINE_AA)
                for kp in kpts:
                    if kp[2] >= 0.25:
                        pt = (int(round(kp[0] * W)), int(round(kp[1] * H)))
                        cv2.circle(frame, pt, 2, col, -1, cv2.LINE_AA)
            # Label nur bei auffaelliger Haltung oder kompakt ueber dem Kopf
            bn = sk.get("bbox_norm")
            if bn and len(bn) == 4 and posture != "normal":
                tx = int(round(bn[0] * W))
                ty = max(24, int(round(bn[1] * H)) - 4)
                txt = f"M3:{posture.upper()} {int(round(float(sk.get('posture_conf', 0.5)) * 100))}%"
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
                cv2.rectangle(frame, (tx - 1, ty - th - 2), (tx + tw + 3, ty + 2), (11, 15, 20), -1)
                cv2.putText(frame, txt, (tx + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
