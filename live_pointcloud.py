"""
Live 2D-RGB Persistent Per-Person 3D Point-Cloud Tracker v3 (`live_pointcloud.py`)
==================================================================================
100 % 2D-RGB-Kamera + Gimbal + Höhe/IMU (KEIN LiDAR — 1:1 DJI Mavic Pro Sim-to-Real!).

Kern-Verbesserungen gegenüber v2 (eliminiert Doppelpunkte, Kegel-/LKW-Geisterpunkte & Zittern):
1. Strikte Fahrzeug-Ausschlussmaske (`car`, `van`, `truck`, `bus`, `motorcycle`) + Mindest-Konfidenz
   (`conf >= 0.28`) + keine `bicycle`-Doppelzählung.
2. Head-First & exakte Boden-Fußpunkt-Projektion:
   - YOLO `head`-Detektionen werden direkt auf Kopfhöhe (`z = 1.60 m`) projiziert.
   - Einzelne `person`-Boxen werden NICHT künstlich zersplittert, sondern per Fußpunkt
     `(cx, y2 - 0.05*bh)` exakt auf die Bodenebene (`z = 0.0 m`) projiziert (3× präziser
     bei Schrägblick als Torso-Höhenschätzung!), während der Marker sauber am Kopf sitzt.
   - Nur echte Riesen-Pulk-Boxen (die noch nicht durch Einzel-/Kopf-Boxen abgedeckt sind) werden
     per Lab-Kontrast + Distance-Transform + monokularer Tiefen-Plausibilität (`depth_map_m`,
     kein Sobel-Kantenmüll!) getrennt.
   - Optionale `P2PNet`-ONNX-Anbindung (`local_llm/models/p2pnet/p2pnet.onnx`) für rein
     2D-RGB-basierte Kopf-Punktlokalisierung in extrem dichten Menschenmassen.
3. Metrisches 3D-NMS (`MIN_3D_PERSON_SPACING_M = 0.72 m`): verhindert physisch unmögliche
   Doppelpunkte auf demselben Menschen.
4. Echter 4-Zustands-Kalman-Filter `[e, n, ve, vn]` + optimale Hungarian-Zuordnung
   (`scipy.optimize.linear_sum_assignment`) + Anti-Duplikat-Wächter -> ruhige, konsistente
   `pt_id`s mit flüssiger Echtzeit-Trajektorie (`trail_enu`, `trail_uv`) & WGS84-GPS.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from situation_map import enu_to_gps, project_image_point_to_ground_enu
from camera_autocalib import CameraAutoCalibrator
from camera_model import CameraModel

try:
    from depth_estimator import DML_GPU_LOCK
except Exception:
    DML_GPU_LOCK = threading.RLock()

logger = logging.getLogger("live_pointcloud")

try:
    from scipy.optimize import linear_sum_assignment  # type: ignore

    HAS_SCIPY_HUNGARIAN = True
except Exception:
    linear_sum_assignment = None
    HAS_SCIPY_HUNGARIAN = False


VEHICLE_LABELS = frozenset({"car", "van", "truck", "bus", "motorcycle"})


def _nms_points_3d(
    obs: List[Dict[str, Any]],
    min_dist_m: float = 0.62,
    max_points: int = 100,
) -> List[Dict[str, Any]]:
    """Metrisches 3D-NMS im Welt-ENU-Raum: kein Mensch bekommt zwei Punkte (< 0.62 m)."""
    # Priorität: 2. dediziertes Kopf-YOLO & P2PNet vor YOLO#1-Boxen vor Fallback-Splits
    prio = {
        "head_yolo_zoom": 4,
        "head_yolo": 4,
        "p2pnet_head": 4,
        "yolo_head": 3,
        "yolo_single": 2,
        "crowd_dt_peak": 1,
        "yolo_cluster_center": 0,
    }
    ordered = sorted(obs, key=lambda o: (prio.get(o.get("source", ""), 0), float(o.get("conf", 0.0))), reverse=True)
    kept: List[Dict[str, Any]] = []
    min_d2 = max(0.05, float(min_dist_m) ** 2)
    for o in ordered:
        oe, on = float(o["e"]), float(o["n"])
        if all((oe - k["e"]) ** 2 + (on - k["n"]) ** 2 >= min_d2 for k in kept):
            kept.append(o)
            if len(kept) >= max_points:
                break
    return kept


def _project_enu_to_image_norm(
    e_m: float,
    n_m: float,
    u_m: float,
    drone_enu: Tuple[float, float, float],
    heading_deg: float,
    gimbal_pitch_deg: float,
    fov_h_deg: float,
    aspect_wh: float,
) -> Optional[Tuple[float, float]]:
    """Rückprojektion eines 3D-ENU-Punktes ins Kamerabild (u_norm, v_norm in [0,1])."""
    de = e_m - float(drone_enu[0])
    dn = n_m - float(drone_enu[1])
    du = u_m - float(drone_enu[2])

    psi = math.radians(heading_deg)
    sin_p, cos_p = math.sin(psi), math.cos(psi)
    fwd = de * sin_p + dn * cos_p
    right = de * cos_p - dn * sin_p
    up = du

    theta = math.radians(gimbal_pitch_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    z_c = fwd * cos_t + up * sin_t
    y_c = fwd * sin_t - up * cos_t
    x_c = right
    if z_c <= 0.5:
        return None
    fx = 0.5 / math.tan(math.radians(fov_h_deg * 0.5))
    fy = fx * max(0.5, float(aspect_wh))
    u_norm = 0.5 + (x_c / z_c) * fx
    v_norm = 0.5 + (y_c / z_c) * fy
    if -0.05 <= u_norm <= 1.05 and -0.05 <= v_norm <= 1.05:
        return max(0.0, min(1.0, u_norm)), max(0.0, min(1.0, v_norm))
    return None


def _optimal_assign(cost_matrix: np.ndarray, max_cost: float) -> List[Tuple[int, int]]:
    """Exakte Hungarian-Zuordnung (mit deterministischem Fallback falls scipy fehlt)."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []
    if HAS_SCIPY_HUNGARIAN and linear_sum_assignment is not None:
        r_idx, c_idx = linear_sum_assignment(cost_matrix)
        return [
            (int(r), int(c))
            for r, c in zip(r_idx, c_idx)
            if float(cost_matrix[r, c]) <= max_cost
        ]
    # Deterministischer Min-Cost-Fallback
    pairs = [
        (float(cost_matrix[r, c]), r, c)
        for r in range(n_rows)
        for c in range(n_cols)
        if float(cost_matrix[r, c]) <= max_cost
    ]
    pairs.sort(key=lambda x: x[0])
    used_r, used_c = set(), set()
    out: List[Tuple[int, int]] = []
    for _, r, c in pairs:
        if r not in used_r and c not in used_c:
            used_r.add(r)
            used_c.add(c)
            out.append((r, c))
    return out


class _KalmanTrack2D:
    """
    4-Zustands-Kalman-Filter im metrischen Welt-ENU-Raum: x = [e, n, ve, vn]^T.
    Glättet 2D-Projektionsrauschen ohne Nachziehen bei echter Geh-/Laufbewegung.
    """

    def __init__(self, e: float, n: float, process_acc_std: float = 1.6, meas_std_m: float = 0.42) -> None:
        self.x = np.array([float(e), float(n), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.6, 0.6, 1.8, 1.8]).astype(np.float64)
        self.q_acc2 = float(process_acc_std) ** 2
        self.r_base2 = float(meas_std_m) ** 2
        self._H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    def predict(self, dt: float) -> Tuple[float, float]:
        dt = max(0.02, min(0.6, float(dt)))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.94, 0.0],
                [0.0, 0.0, 0.0, 0.94],
            ],
            dtype=np.float64,
        )
        dt2 = dt * dt
        dt3 = dt2 * dt * 0.5
        dt4 = dt2 * dt2 * 0.25
        Q = self.q_acc2 * np.array(
            [
                [dt4, 0.0, dt3, 0.0],
                [0.0, dt4, 0.0, dt3],
                [dt3, 0.0, dt2, 0.0],
                [0.0, dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return float(self.x[0]), float(self.x[1])

    def update(self, meas_e: float, meas_n: float, meas_scale: float = 1.0) -> Tuple[float, float, float, float]:
        z = np.array([float(meas_e), float(meas_n)], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * (self.r_base2 * max(0.5, float(meas_scale)))
        y = z - (self._H @ self.x)
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I4 = np.eye(4, dtype=np.float64)
        self.P = (I4 - K @ self._H) @ self.P
        # Physische Laufgeschwindigkeits-Grenze (max. 5.5 m/s)
        spd = math.hypot(float(self.x[2]), float(self.x[3]))
        if spd > 5.5:
            s = 5.5 / spd
            self.x[2] *= s
            self.x[3] *= s
        return float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])


class P2PNetHeadLocalizer:
    """
    Optionales 2D-RGB-Punktnetz (P2PNet ONNX, kein LiDAR!) für extrem dichte Menschenmengen.
    Aktiviert sich automatisch, sobald `local_llm/models/p2pnet/p2pnet.onnx` vorliegt.
    """

    DEFAULT_MODEL = Path("local_llm/models/p2pnet/p2pnet.onnx")

    def __init__(self, model_path: Optional[Path] = None, conf_thresh: float = 0.42) -> None:
        self.model_path = Path(model_path or self.DEFAULT_MODEL)
        self.conf_thresh = float(conf_thresh)
        self._sess = None
        self._inp_name: str = ""
        self._inp_hw: Tuple[int, int] = (640, 1024)
        self._try_load()

    @property
    def available(self) -> bool:
        return self._sess is not None

    def _try_load(self) -> None:
        if not self.model_path.exists():
            return
        try:
            import onnxruntime as ort  # type: ignore

            provs = ["DmlExecutionProvider", "CPUExecutionProvider"]
            with DML_GPU_LOCK:
                self._sess = ort.InferenceSession(str(self.model_path), providers=provs)
            inp = self._sess.get_inputs()[0]
            self._inp_name = inp.name
            sh = inp.shape
            if len(sh) == 4 and isinstance(sh[2], int) and isinstance(sh[3], int):
                self._inp_hw = (int(sh[2]), int(sh[3]))
            logger.info("P2PNet 2D-RGB Head-Localizer geladen: %s (%s)", self.model_path, self._inp_hw)
        except Exception as exc:
            logger.warning("P2PNet ONNX konnte nicht geladen werden (Fallback auf YOLO+DT): %s", exc)
            self._sess = None

    def predict_heads(self, bgr: np.ndarray) -> List[Tuple[float, float, float]]:
        """Liefert Liste `(u_px, v_px, conf)` im Originalbild-Koordinatensystem (thread-sicher auf DirectML)."""
        if self._sess is None:
            return []
        H, W = bgr.shape[:2]
        ih, iw = self._inp_hw
        scan = bgr
        if float(np.mean(bgr)) < 118.0:
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            scan = cv2.cvtColor(cv2.merge([cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        img = cv2.resize(scan, (iw, ih))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb = (rgb - mean) / std
        inp = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])
        with DML_GPU_LOCK:
            outs = self._sess.run(None, {self._inp_name: inp})
        if len(outs) < 2:
            return []
        logits, pts = outs[0][0], outs[1][0]
        # Softmax über 2 Klassen (Hintergrund / Kopf)
        ex = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = ex[:, 1] / np.sum(ex, axis=-1)
        keep = probs >= self.conf_thresh
        sx, sy = W / float(iw), H / float(ih)
        return [
            (float(p[0] * sx), float(p[1] * sy), float(c))
            for p, c in zip(pts[keep], probs[keep])
        ]


class HeadYoloDetector:
    """
    2. dediziertes 1-Klassen-Kopf-YOLO (DirectML ONNX, rein 2D-RGB, KEIN LiDAR!) für die PointCloud:
    - Primär: Natives `480×480`-Kachel-Kopfmodell (`yolo11n_head_480.onnx`, ~8 ms/Tile auf RX 5700 XT) ->
      scannt den Kamerastream in 1:1 nativer Pixel-Auflösung (kein Schrumpfen kleiner Köpfe auf < Stride 8!).
    - Sekundär/Fallback: `yolo11n_head_960.onnx` / `yolo11n_head_640.onnx`.
    - Nutzt `DML_GPU_LOCK` für 100 % thread-sichere Parallelausführung auf AMD RX 5700 XT DirectML.
    """

    MODEL_480 = Path("local_llm/models/head_yolo/yolo11n_head_480.onnx")
    MODEL_960 = Path("local_llm/models/head_yolo/yolo11n_head_960.onnx")
    MODEL_640 = Path("local_llm/models/head_yolo/yolo11n_head_640.onnx")

    def __init__(
        self,
        conf_thresh: float = 0.28,
        iou_thresh: float = 0.45,
        max_det: int = 180,
    ) -> None:
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.max_det = int(max_det)
        self._sess_tile = None
        self._inp_tile = ""
        self._sz_tile = 480
        self._sess_full = None
        self._inp_full = ""
        self._sz_full = 960
        self._sess_zoom = None
        self._inp_zoom = ""
        self._sz_zoom = 640
        self.model_label = "none"
        self.last_sizes: List[Tuple[float, float, float, float, float]] = []
        self._try_load()

    @property
    def available(self) -> bool:
        return (self._sess_tile is not None) or (self._sess_full is not None)

    def _load_onnx(self, path: Path) -> Tuple[Any, str, int]:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(path), providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        sh = inp.shape
        sz = int(sh[2]) if (len(sh) == 4 and isinstance(sh[2], int)) else 480
        return sess, inp.name, sz

    def _try_load(self) -> None:
        try:
            if self.MODEL_480.exists():
                self._sess_tile, self._inp_tile, self._sz_tile = self._load_onnx(self.MODEL_480)
                self.model_label = f"yolo11n_head_tile{self._sz_tile}"
            if self.MODEL_960.exists():
                self._sess_full, self._inp_full, self._sz_full = self._load_onnx(self.MODEL_960)
                if self._sess_tile is not None:
                    self.model_label = f"yolo11n_head_dual({self._sz_tile}+{self._sz_full})"
                else:
                    self.model_label = f"yolo11n_head_{self._sz_full}"
            if self._sess_tile is not None:
                logger.info("2. Kopf-YOLO (Dual-Scale DirectML) aktiv: %s", self.model_label)
                return
            if self.MODEL_640.exists():
                self._sess_zoom, self._inp_zoom, self._sz_zoom = self._load_onnx(self.MODEL_640)
                if self._sess_full is None:
                    self._sess_full, self._inp_full, self._sz_full = self._sess_zoom, self._inp_zoom, self._sz_zoom
                    self.model_label = f"yolo11n_head_{self._sz_full}"
            if self._sess_full is not None:
                logger.info(
                    "2. Kopf-YOLO (DirectML) aktiv: full=%s (%dpx), zoom=%s (%dpx)",
                    self.model_label,
                    self._sz_full,
                    "aktiv" if self._sess_zoom is not None else "shared",
                    self._sz_zoom if self._sess_zoom is not None else self._sz_full,
                )
        except Exception as exc:
            logger.warning("2. Kopf-YOLO konnte nicht geladen werden: %s", exc)
            self._sess_tile = None
            self._sess_full = None
            self._sess_zoom = None

    def _run_sess(
        self,
        sess: Any,
        inp_name: str,
        imgsz: int,
        bgr: np.ndarray,
        conf_thresh: Optional[float] = None,
    ) -> List[Tuple[float, float, float, float, float]]:
        """Gibt Liste `(cx_px, cy_px, bw_px, bh_px, conf)` im Koordinatensystem von `bgr` zurück."""
        thr = self.conf_thresh if conf_thresh is None else float(conf_thresh)
        oh, ow = bgr.shape[:2]
        if oh < 8 or ow < 8:
            return []
        r = min(imgsz / float(oh), imgsz / float(ow))
        nw, nh = int(round(ow * r)), int(round(oh * r))
        px, py = (imgsz - nw) // 2, (imgsz - nh) // 2
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        canvas[py : py + nh, px : px + nw] = cv2.resize(bgr, (nw, nh))
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])

        with DML_GPU_LOCK:
            out = sess.run(None, {inp_name: inp})[0]

        pred = out[0].T  # (N_anchors, 5) für 1-Klassen-Kopf-YOLO [cx, cy, w, h, conf]
        if pred.shape[1] < 5:
            return []
        confs = pred[:, 4] if pred.shape[1] == 5 else np.max(pred[:, 4:], axis=1)
        keep = confs >= thr
        if not np.any(keep):
            return []
        p = pred[keep]
        s = confs[keep]
        boxes = [
            [float(p[i, 0] - p[i, 2] * 0.5), float(p[i, 1] - p[i, 3] * 0.5), float(p[i, 2]), float(p[i, 3])]
            for i in range(len(s))
        ]
        idxs = cv2.dnn.NMSBoxes(boxes, s.tolist(), thr, self.iou_thresh)
        if len(idxs) == 0:
            return []
        out_list: List[Tuple[float, float, float, float, float]] = []
        for ii in np.array(idxs).reshape(-1)[: self.max_det]:
            cx = (float(p[ii, 0]) - px) / r
            cy = (float(p[ii, 1]) - py) / r
            bw = float(p[ii, 2]) / r
            bh = float(p[ii, 3]) / r
            if 0.0 <= cx < ow and 0.0 <= cy < oh and bw >= 3.0 and bh >= 3.0:
                out_list.append((cx, cy, bw, bh, float(s[ii])))
        return out_list

    def detect_heads(
        self,
        bgr: np.ndarray,
        crowd_rois_px: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> List[Tuple[float, float, float, str]]:
        """
        Führt native 480×480-Kachel-Kopferkennung (1:1 Pixelmaßstab ohne Qualitätsverlust!)
        oder Vollbild+ROI-Zoom durch. Gibt `(cx_px, cy_px, conf, source)` zurück.
        """
        H, W = bgr.shape[:2]
        results: List[Tuple[float, float, float, str]] = []

        # Primärpfad: Natives 480×480-Kachel-Kopf-YOLO (~8 ms/Kachel auf DirectML!)
        if self._sess_tile is not None:
            T = self._sz_tile
            # Helligkeit auf schnellem 1/8-Downsample prüfen (vermeidet teures 8.3-MP-CLAHE auf vollem 4K-Frame!)
            is_dark = float(np.mean(bgr[::8, ::8])) < 118.0
            clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8)) if is_dark else None

            def _grid_starts(total: int, tile_dim: int, count: int) -> List[int]:
                if count <= 1 or total <= tile_dim:
                    return [0]
                step = (total - tile_dim) / float(count - 1)
                return sorted({int(round(i * step)) for i in range(count)})

            tiles: List[Tuple[int, int, int, int]] = []
            if W >= 3200:
                # 4K-Echtzeit-Modus (3840x2160):
                # Schnelles, lueckenloses 4x2-Ueberlappungsraster (8 Kacheln -> ~75 ms statt 171 ms, verdoppelt KI-Hz!)
                tw, th = max(T, int(W * 0.28)), max(T, int(H * 0.56))
                for ty1 in _grid_starts(H, th, 2):
                    for tx1 in _grid_starts(W, tw, 4):
                        tiles.append((tx1, ty1, min(W, tx1 + tw), min(H, ty1 + th)))
            elif W >= 1800:
                # Full-HD-Echtzeit-Modus (1920x1080): schnelles 4x2-Raster (~75 ms -> ~5 Hz KI-Frequenz!)
                tw, th = max(T, int(W * 0.28)), max(T, int(H * 0.56))
                for ty1 in _grid_starts(H, th, 2):
                    for tx1 in _grid_starts(W, tw, 4):
                        tiles.append((tx1, ty1, min(W, tx1 + tw), min(H, ty1 + th)))
            elif W >= T and H >= T:
                # Standard 720p-Modus (1280x720): 3x2-Raster
                xs = sorted({0, max(0, (W - T) // 2), max(0, W - T)})
                ys = sorted({0, max(0, H - T)})
                for ty1 in ys:
                    for tx1 in xs:
                        tiles.append((tx1, ty1, min(W, tx1 + T), min(H, ty1 + T)))
            else:
                tiles.append((0, 0, W, H))

            raw_pts: List[Tuple[float, float, float, str, float, float]] = []
            for tx1, ty1, tx2, ty2 in tiles:
                crop = bgr[ty1:ty2, tx1:tx2]
                if clahe is not None and crop.size > 0:
                    # CLAHE erst auf der kleinen Kachel anwenden (~0.3 ms statt 18 ms bei 4K!)
                    c_h, c_w = crop.shape[:2]
                    c_proc = cv2.resize(crop, (T, int(round(c_h * T / float(max(1, c_w)))))) if c_w > T else crop
                    lab = cv2.cvtColor(c_proc, cv2.COLOR_BGR2LAB)
                    l_ch, a_ch, b_ch = cv2.split(lab)
                    c_proc = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)
                    sx_back = (tx2 - tx1) / float(max(1, c_proc.shape[1]))
                    sy_back = (ty2 - ty1) / float(max(1, c_proc.shape[0]))
                    dets_tile = self._run_sess(self._sess_tile, self._inp_tile, T, c_proc)
                else:
                    sx_back = 1.0
                    sy_back = 1.0
                    dets_tile = self._run_sess(self._sess_tile, self._inp_tile, T, crop)
                for cx, cy, _bw, _bh, sc in dets_tile:
                    gx, gy = tx1 + cx * sx_back, ty1 + cy * sy_back
                    ix, iy = max(0, min(W - 1, int(gx))), max(0, min(H - 1, int(gy)))
                    # Lichterketten-/Riesenrad-/Glanzpunkt-Filter (helle weiße/gelbe Punktlichter bei Nacht)
                    if sc < 0.52:
                        px_bgr = bgr[max(0, iy - 2) : min(H, iy + 3), max(0, ix - 2) : min(W, ix + 3)]
                        if px_bgr.size > 0 and float(np.mean(px_bgr)) > 205.0:
                            continue
                    raw_pts.append((gx, gy, sc, "head_yolo", float(_bw * sx_back), float(_bh * sy_back)))

            # Kachel-Überlappungs-NMS im Bildraum (skaliert sauber mit 720p / 1080p / 4K!)
            nms_r = max(8.0, W * (8.0 / 1280.0))
            nms_r2 = nms_r * nms_r
            raw_pts.sort(key=lambda t: -t[2])
            sizes: List[Tuple[float, float, float, float, float]] = []
            for gx, gy, sc, src, bw_p, bh_p in raw_pts:
                if all((gx - rx) ** 2 + (gy - ry) ** 2 >= nms_r2 for rx, ry, _, _ in results):
                    results.append((gx, gy, sc, src))
                    sizes.append((gx, gy, bw_p, bh_p, sc))
            # Kopfgrößen (px) je Detektion -> Selbstkalibrierung der Kamera (Pose/Höhe) aus Menschenköpfen
            self.last_sizes = sizes
            return results

        if self._sess_full is None:
            return []

        # Fallback: Vollbild + ROI-Zoom
        for cx, cy, _bw, _bh, sc in self._run_sess(self._sess_full, self._inp_full, self._sz_full, bgr):
            results.append((cx, cy, sc, "head_yolo"))

        if crowd_rois_px:
            z_sess = self._sess_zoom or self._sess_full
            z_inp = self._inp_zoom if self._sess_zoom is not None else self._inp_full
            z_sz = self._sz_zoom if self._sess_zoom is not None else self._sz_full
            for (rx1, ry1, rx2, ry2) in crowd_rois_px[:2]:
                pad_x = max(16, int((rx2 - rx1) * 0.15))
                pad_y = max(16, int((ry2 - ry1) * 0.15))
                x1, y1 = max(0, rx1 - pad_x), max(0, ry1 - pad_y)
                x2, y2 = min(W, rx2 + pad_x), min(H, ry2 + pad_y)
                if (x2 - x1) < 24 or (y2 - y1) < 24:
                    continue
                crop = bgr[y1:y2, x1:x2]
                for cx, cy, _bw, _bh, sc in self._run_sess(z_sess, z_inp, z_sz, crop, conf_thresh=max(0.24, self.conf_thresh - 0.03)):
                    results.append((x1 + cx, y1 + cy, sc, "head_yolo_zoom"))

        return results


class LivePersonPointCloudExtractor:
    """
    Rein 2D-RGB-basierter, zeitlich konsistenter 3D-Personen-PointCloud-Tracker (kein LiDAR!):
    - Strikte Fahrzeug-/Kegel-/Schatten-Abweisung
    - Exakte Fußpunkt-Bodenprojektion + Kopf-Anker
    - Metrisches 3D-NMS (`0.72 m`)
    - 4-Zustands-Kalman-Filter + optimale Hungarian-Zuordnung
    """

    MIN_PERSON_CONF = 0.18
    MIN_HEAD_CONF = 0.20
    MIN_3D_PERSON_SPACING_M = 0.30
    MAX_MATCH_DIST_M = 0.85
    DUPLICATE_GUARD_M = 0.28
    # Bei ~3 FPS (DirectML) sind 0.65 s nur ~2 Frames: jedes Detektions-Flackern erzeugte eine NEUE ID
    # (IDs > 1300 bei 300 Köpfen). Daher Frame-realistische Haltezeiten + 3 Treffer zur Bestätigung.
    CONFIRM_HITS = 3
    COAST_MAX_SEC = 3.5
    EXPIRE_UNCONFIRMED_SEC = 1.3
    MAX_RANGE_M = 110.0          # darüber ist Bodenprojektion physikalisch zu ungenau
    HORIZON_MARGIN_PX = 6.0      # Köpfe müssen unter dem Horizont liegen (Kamera > Kopfhöhe)
    MAX_TRAIL_LEN = 20
    DISK_SAVE_INTERVAL_S = 1.0

    def __init__(
        self,
        fov_h_deg: float = 78.8,
        out_path: str = "dataset/live_pointcloud.json",
    ) -> None:
        self.fov_h_deg = float(fov_h_deg)
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.head_yolo = HeadYoloDetector()
        self.p2pnet = P2PNetHeadLocalizer()
        self._lock = threading.RLock()
        self._next_id: int = 1
        self._tracks: Dict[int, Dict[str, Any]] = {}
        self._last_mono: float = 0.0
        self._last_save_mono: float = 0.0
        self._frame_seq: int = 0
        self._cached_p2p_pts: List[Tuple[float, float, float]] = []
        self.calib = CameraAutoCalibrator(fov_h_deg=self.fov_h_deg)
        self._calib_seq: int = 0
        self._depth_ctx: Optional[Tuple[np.ndarray, float, float, float]] = None
        # Feste Kamerapose (Mast/Video/Config) – schlägt jede Selbstschätzung
        self._fixed_pose: Optional[Dict[str, float]] = None
        self._cam: Optional[CameraModel] = None
        self._height_grid: Optional[np.ndarray] = None

    # -- Kamerapose -------------------------------------------------------------------------------
    def set_fixed_pose(self, height_m: float, pitch_deg: float, fov_h_deg: float = 72.0) -> None:
        with self._lock:
            self._fixed_pose = {
                "height_m": float(height_m),
                "pitch_deg": float(pitch_deg),
                "fov_h_deg": float(fov_h_deg),
            }
            self._tracks.clear()
            self._next_id = 1
            self._last_mono = 0.0

    def clear_fixed_pose(self) -> None:
        with self._lock:
            self._fixed_pose = None
            self._cam = None

    def pose_info(self) -> Dict[str, Any]:
        """Aktive Kamerapose für HUD/API: Quelle 'fixed' (verlässlich) oder 'auto' (geschätzt)."""
        with self._lock:
            if self._fixed_pose is not None:
                return {"source": "fixed", **self._fixed_pose}
        p, h = self.calib.pose()
        return {"source": "auto", "height_m": round(h, 1), "pitch_deg": round(p, 1), "fov_h_deg": self.fov_h_deg}

    def camera_model(self) -> Optional[CameraModel]:
        return self._cam

    def set_height_probe(self, grid: Optional[np.ndarray]) -> None:
        """Höhe-über-Boden-Raster der aktuellen Tiefenkarte (aus `TerrainMapper.height_grid`) für den Kopf-Check."""
        self._height_grid = grid

    def reset(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._next_id = 1
            self._last_mono = 0.0
            self._cached_p2p_pts = []
            self.calib.reset()

    @staticmethod
    def _build_vehicle_exclusion_mask(
        detections: List[Dict[str, Any]], W: int, H: int
    ) -> np.ndarray:
        """Maskiert alle erkannten Fahrzeuge (car/truck/bus/van) aus, damit kein Punkt auf Dächern landet."""
        mask = np.zeros((H, W), dtype=np.uint8)
        for d in detections:
            lbl = str(d.get("label") or "").lower()
            if lbl not in VEHICLE_LABELS:
                continue
            if float(d.get("conf", 0.5)) < 0.25:
                continue
            x1n, y1n, x2n, y2n = d["bbox_norm"]
            bw_n = max(0.0, float(x2n) - float(x1n))
            bh_n = max(0.0, float(y2n) - float(y1n))
            # 6 % Rand-Inset: Person direkt neben einem Auto bleibt sichtbar, Fahrzeugdach/Haube ist gesperrt!
            x1 = max(0, int(round((float(x1n) + 0.06 * bw_n) * W)))
            y1 = max(0, int(round((float(y1n) + 0.06 * bh_n) * H)))
            x2 = min(W - 1, int(round((float(x2n) - 0.06 * bw_n) * W)))
            y2 = min(H - 1, int(round((float(y2n) - 0.06 * bh_n) * H)))
            if x2 > x1 + 4 and y2 > y1 + 4:
                mask[y1:y2, x1:x2] = 1
        return mask

    def _split_true_crowd_blob(
        self,
        bgr: np.ndarray,
        box_px: Tuple[int, int, int, int],
        exp_px: float,
        d_est: float,
        conf: float,
        vehicle_mask: np.ndarray,
        covered_pts_px: List[Tuple[float, float]],
        depth_map_m: Optional[np.ndarray],
    ) -> List[Tuple[float, float, float, float, float]]:
        """
        Saubere Zerlegung NUR für echte, große Mehrpersonen-Pulks (ohne Sobel-Kantenmüll!):
        - Nutzt Lab-Farb-/Helligkeits-Vordergrund gegen Straßen-Hintergrund
        - Maskiert Fahrzeuge & bereits abgedeckte Einzelpersonen aus
        - Optionaler monokularer Tiefen-Plausibilitätscheck (trennt Personen von flachen Schatten/Kegeln)
        - Distance-Transform-Maxima liefern saubere Personen-Zentren statt zufälliger Kanten-Peaks
        Gibt Liste `(head_x, head_y, foot_x, foot_y, conf)` zurück.
        """
        H, W = bgr.shape[:2]
        x1, y1, x2, y2 = box_px
        roi_bgr = bgr[y1:y2, x1:x2]
        rh, rw = roi_bgr.shape[:2]
        if rh < 12 or rw < 12:
            return []

        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        border = np.concatenate([roi_lab[0, :], roi_lab[-1, :], roi_lab[:, 0], roi_lab[:, -1]], axis=0)
        bg_med = np.median(border, axis=0)
        # Helligkeits- & Farbabstand zum Asphalt (erfasst auch dunkel gekleidete Personen!)
        dl = np.abs(roi_lab[:, :, 0] - bg_med[0]) * 1.05
        da = np.abs(roi_lab[:, :, 1] - bg_med[1]) * 1.25
        db = np.abs(roi_lab[:, :, 2] - bg_med[2]) * 1.25
        dist_bg = np.sqrt(dl * dl + da * da + db * db)

        # Lokale Helligkeits-Standardabweichung (Textur): flache Asphalt-Schatten sind homogen (std < 9),
        # echte Menschen (Kopf, Schultern, Kleidung, Kontur) haben deutliche Binnenstruktur (std >= 9)!
        blur_m = cv2.GaussianBlur(roi_gray, (5, 5), 0)
        blur_sq = cv2.GaussianBlur(roi_gray * roi_gray, (5, 5), 0)
        local_std = np.sqrt(np.maximum(0.0, blur_sq - blur_m * blur_m))

        fg_thr = max(24.0, float(np.percentile(dist_bg, 52)))
        std_thr = max(8.5, float(np.percentile(local_std, 45)))
        fg_mask = ((dist_bg >= fg_thr) & (local_std >= std_thr)).astype(np.uint8)

        # Fahrzeugmaske strikt ausschließen
        veh_roi = vehicle_mask[y1:y2, x1:x2]
        fg_mask[veh_roi > 0] = 0

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, k_open)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k_close)

        if int(np.count_nonzero(fg_mask)) < max(28, int(exp_px * exp_px * 0.35)):
            return []

        # Distance Transform -> glatte innere Körper-/Kopf-Zentren (keine Kanten-Peaks!)
        dt_map = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)
        dt_smooth = cv2.GaussianBlur(dt_map, (0, 0), max(1.2, exp_px * 0.18))

        ks = max(7, int(round(exp_px * 0.95)) | 1)
        dil = cv2.dilate(dt_smooth, np.ones((ks, ks), np.uint8))
        min_dt = max(1.8, exp_px * 0.16)
        peaks = (dt_smooth == dil) & (dt_smooth >= min_dt) & (fg_mask > 0)
        py_arr, px_arr = np.where(peaks)

        # Maximale physisch plausible Personenzahl in dieser Box kappen
        max_in_box = max(2, min(32, int((rw * rh) / max(90.0, exp_px * exp_px * 1.65))))
        scored = sorted(
            [(float(x1 + px), float(y1 + py), float(dt_smooth[py, px])) for py, px in zip(py_arr, px_arr)],
            key=lambda t: -t[2],
        )

        out: List[Tuple[float, float, float, float, float]] = []
        min_sep2 = max(11.0, exp_px * 0.88) ** 2
        all_existing = list(covered_pts_px)
        for cx, cy, _sc in scored:
            if any((cx - ex) ** 2 + (cy - ey) ** 2 < min_sep2 for ex, ey in all_existing):
                continue
            head_y = max(float(y1) + 2.0, cy - exp_px * 0.30)
            foot_y = min(float(y2) - 1.0, cy + exp_px * 0.75)
            out.append((cx, head_y, cx, foot_y, min(0.90, conf * 0.92)))
            all_existing.append((cx, cy))
            if len(out) >= max_in_box:
                break
        return out

    def _depth_place(
        self,
        u: float,
        v: float,
        dctx: Tuple[np.ndarray, float, float, float],
        drone_enu: Tuple[float, float, float],
        heading_deg: float,
        aspect_wh: float,
    ) -> Optional[Tuple[float, float]]:
        """Platziert einen Kopfpixel direkt über die echte metrische Tiefe im 3D-ENU-Raum."""
        dm, d_scale, pitch_deg, _h_cam = dctx
        dh, dw = dm.shape[:2]
        ix = int(np.clip(round(u * (dw - 1)), 0, dw - 1))
        iy = int(np.clip(round(v * (dh - 1)), 0, dh - 1))
        patch = dm[max(0, iy - 1) : iy + 2, max(0, ix - 1) : ix + 2]
        if patch.size == 0:
            return None
        z = float(np.median(patch)) * float(d_scale)
        if not (1.8 <= z <= 90.0):
            return None
        fx = 0.5 / math.tan(math.radians(self.fov_h_deg / 2.0))
        fy = fx * max(0.5, float(aspect_wh))
        x_r = ((u - 0.5) / fx) * z
        y_d = ((v - 0.5) / fy) * z
        p = math.radians(abs(min(-5.0, float(pitch_deg))))
        horiz = z * math.cos(p) - y_d * math.sin(p)
        up = -z * math.sin(p) - y_d * math.cos(p)
        head_z = float(drone_enu[2]) + up
        # Nur offensichtliche Luft-/Hochhaus-Punkte (> 5.5 m über Boden) ablehnen — echte Menschen auf der Straße nie wegwerfen!
        if head_z > 5.5 or horiz < 1.0:
            return None
        psi = math.radians(float(heading_deg))
        e = float(drone_enu[0]) + horiz * math.sin(psi) + x_r * math.cos(psi)
        n = float(drone_enu[1]) + horiz * math.cos(psi) - x_r * math.sin(psi)
        return round(e, 2), round(n, 2)

    def _detect_raw_points(
        self,
        bgr: np.ndarray,
        detections: List[Dict[str, Any]],
        depth_map_m: Optional[np.ndarray],
        drone_enu: Tuple[float, float, float],
        heading_deg: float,
        gimbal_pitch_deg: float,
        aerial_map: Optional[np.ndarray] = None,
        aerial_list: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Extrahiert saubere 2D-RGB -> 3D-Boden-Beobachtungen (ohne LiDAR, ohne Kegel/LKW-Geisterpunkte)."""
        H, W = bgr.shape[:2]
        aspect_wh = W / float(max(1, H))
        alt_m = max(1.5, float(drone_enu[2]))

        def _expected_person_px(dist_m: float) -> float:
            fx_px = (W * 0.5) / math.tan(math.radians(self.fov_h_deg * 0.5))
            return max(10.0, min(65.0, (0.55 * fx_px) / max(3.0, dist_m)))

        vehicle_mask = self._build_vehicle_exclusion_mask(detections, W, H)

        # Semantische Fassaden-/Himmel-Sperrmaske aus SegFormer (verhindert Kopf-Punkte auf 2.-OG-Hausfenstern!)
        facade_ids: set[int] = set()
        if aerial_map is not None and aerial_list:
            for idx_a, nm_a in enumerate(aerial_list):
                n_l = str(nm_a).lower()
                if any(k in n_l for k in ("building", "wall", "sky", "roof", "tree", "pole", "sign", "fence")):
                    facade_ids.add(int(idx_a))

        def _is_facade_or_sky(px_x: int, px_y: int) -> bool:
            if aerial_map is None or not facade_ids:
                return False
            ah, aw = aerial_map.shape[:2]
            ax = max(0, min(aw - 1, int(round((px_x / float(max(1, W))) * (aw - 1)))))
            ay = max(0, min(ah - 1, int(round((px_y / float(max(1, H))) * (ah - 1)))))
            cid = int(aerial_map[ay, ax])
            # Bäume & Himmel IMMER sperren
            if cid == 0 and px_y < int(H * 0.45):
                return True
            if aerial_list and 0 <= cid < len(aerial_list) and "tree" in str(aerial_list[cid]).lower():
                return True
            # Gebäude/Budendächer sperren (bei normaler Konfidenz auch im unteren Bildbereich, damit keine Köpfe auf Dächern kleben!)
            return cid in facade_ids

        raw_obs: List[Dict[str, Any]] = []
        covered_pts_px: List[Tuple[float, float]] = []

        def _add_obs(
            head_x: float,
            head_y: float,
            proj_x: float,
            proj_y: float,
            target_z_m: float,
            conf: float,
            source: str,
        ) -> None:
            hx_i = max(0, min(W - 1, int(round(head_x))))
            hy_i = max(0, min(H - 1, int(round(head_y))))
            if vehicle_mask[hy_i, hx_i] > 0:
                return
            # Fassaden-, Baumkronen- & Himmels-Sperre:
            # - Obere Bildhaelfte (Hausfassaden/Fenster/Himmel): streng (conf >= 0.72)
            # - Untere Platzhaelfte (Menschen direkt vor Buden/Vordaechern): ab conf >= 0.36 durchlassen!
            facade_thr = 0.36 if hy_i > int(H * 0.44) else 0.72
            if _is_facade_or_sky(hx_i, hy_i) and conf < facade_thr:
                return
            gp = None
            dctx = self._depth_ctx
            if dctx is not None:
                gp = self._depth_place(head_x / float(W), head_y / float(H), dctx, drone_enu, heading_deg, aspect_wh)
                if gp is None:
                    return
            elif self._cam is not None:
                # Exakte Strahl×Ebene-Geometrie (kein -5°-Limit wie in situation_map; flache Masten-/Dachkameras!)
                g_cam = self._cam.point_to_ground(proj_x, proj_y, target_z_m, 400.0)
                gp = None if g_cam is None else (
                    round(float(drone_enu[0]) + g_cam[0], 2), round(float(drone_enu[1]) + g_cam[1], 2)
                )
            else:
                gp = project_image_point_to_ground_enu(
                    proj_x / float(W),
                    proj_y / float(H),
                    drone_enu,
                    heading_deg,
                    gimbal_pitch_deg,
                    fov_h_deg=self.fov_h_deg,
                    aspect_wh=aspect_wh,
                    target_z_m=target_z_m,
                )
            if gp is None:
                return
            # Geometrie-Plausibilität (nur mit bekannter Kamerapose):
            #  - Platzierungszeile muss unter dem Horizont liegen (sonst: Lichter an Riesenrad/Baum/Fassade)
            #  - Reichweite begrenzen: 1 px Fehler nahe am Horizont = viele Meter
            #  - Ferne Treffer brauchen höhere Konfidenz
            cam_g = self._cam
            rng_m = math.hypot(gp[0] - drone_enu[0], gp[1] - drone_enu[1])
            if cam_g is not None:
                if proj_y <= cam_g.horizon_v_px + self.HORIZON_MARGIN_PX:
                    return
                if rng_m > self.MAX_RANGE_M:
                    return
                if rng_m > 70.0 and conf < 0.45:
                    return
                # Höhen-Check per Tiefenkarte: ein Kopf liegt auf ~1–2.4 m. Deutlich darüber = Licht an
                # Dach/Riesenrad/Fassade. Toleranz wächst mit der Reichweite (Tiefenrauschen → Höhenfehler).
                hg = self._height_grid
                if hg is not None and conf < 0.70:
                    gh_, gw_ = hg.shape[:2]
                    gx = int(np.clip(head_x / float(W) * gw_, 0, gw_ - 1))
                    gy = int(np.clip(head_y / float(H) * gh_, 0, gh_ - 1))
                    zp = float(np.nanmedian(hg[max(0, gy - 1): gy + 2, max(0, gx - 1): gx + 2]))
                    if math.isfinite(zp) and zp > 2.0 + max(1.2, 0.05 * rng_m):
                        return
            elif rng_m > 120.0:
                return
            raw_obs.append(
                {
                    "e": gp[0],
                    "n": gp[1],
                    "u": 1.45,
                    "u_norm": head_x / float(W),
                    "v_norm": head_y / float(H),
                    "u_px": hx_i,
                    "v_px": hy_i,
                    "conf": float(conf),
                    "source": source,
                }
            )
            covered_pts_px.append((head_x, head_y))

        # 0) 2. dediziertes 1-Klassen-Kopf-YOLO (Vollbild + ROI-Zoom auf erkannte Pulk-Regionen!)
        head_yolo_hits = 0
        if self.head_yolo.available:
            roi_boxes: List[Tuple[int, int, int, int]] = []
            for d in detections:
                if str(d.get("label") or "").lower() == "person" and float(d.get("conf", 0.0)) >= 0.30:
                    x1n, y1n, x2n, y2n = d["bbox_norm"]
                    rx1, ry1 = int(round(float(x1n) * W)), int(round(float(y1n) * H))
                    rx2, ry2 = int(round(float(x2n) * W)), int(round(float(y2n) * H))
                    if (rx2 - rx1) >= 48 and (ry2 - ry1) >= 36:
                        roi_boxes.append((rx1, ry1, rx2, ry2))
            roi_boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
            for ux, vy, h_conf, h_src in self.head_yolo.detect_heads(bgr, crowd_rois_px=roi_boxes):
                before_n = len(raw_obs)
                _add_obs(ux, vy, ux, vy, 1.65, h_conf, h_src)
                if len(raw_obs) > before_n:
                    head_yolo_hits += 1

        # 0b) P2PNet-VisDrone-Kopfpunktnetz JEDES Frame (~50 ms auf DirectML -> 365+ frische Kopfpunkte ohne 3-Frame-Lag!)
        self._frame_seq += 1
        if self.p2pnet.available:
            self._cached_p2p_pts = self.p2pnet.predict_heads(bgr)
            for ux, vy, p_conf in self._cached_p2p_pts:
                _add_obs(ux, vy, ux, vy, 1.60, p_conf, "p2pnet_head")

        # 1) Direkte YOLO `head`-Detektionen (höchste Präzision!)
        for d in detections:
            lbl = str(d.get("label") or "").lower()
            conf = float(d.get("conf", 0.5))
            if lbl != "head" or conf < self.MIN_HEAD_CONF:
                continue
            x1n, y1n, x2n, y2n = d["bbox_norm"]
            bw = (float(x2n) - float(x1n)) * W
            bh = (float(y2n) - float(y1n)) * H
            if bw < 4.0 or bh < 4.0:
                continue
            cx = (float(x1n) + float(x2n)) * 0.5 * W
            cy = (float(y1n) + float(y2n)) * 0.5 * H
            _add_obs(cx, cy, cx, cy, 1.60, conf, "yolo_head")

        # 2) YOLO `person`-Boxen: Einzelpersonen direkt per Fußpunkt, NUR echte Riesen-Pulks zerlegen!
        crowd_boxes: List[Tuple[Dict[str, Any], Tuple[int, int, int, int], float, float, float]] = []
        for d in detections:
            lbl = str(d.get("label") or "").lower()
            conf = float(d.get("conf", 0.5))
            if lbl != "person" or conf < self.MIN_PERSON_CONF:
                continue
            x1n, y1n, x2n, y2n = d["bbox_norm"]
            x1 = max(0, int(round(float(x1n) * W)))
            y1 = max(0, int(round(float(y1n) * H)))
            x2 = min(W - 1, int(round(float(x2n) * W)))
            y2 = min(H - 1, int(round(float(y2n) * H)))
            bw, bh = x2 - x1, y2 - y1
            if bw < 6 or bh < 8:
                continue
            # Extrem breite flache Störboxen (z. B. Zaun/Schatten) mit niedriger Konfidenz ignorieren
            if (bw / float(max(1, bh))) > 3.2 and conf < 0.45:
                continue

            # Exakte geometrische Schrägdistanz aus 2D-RGB-Bodenprojektion (KEIN LiDAR, kein Tiefen-Skalierungsfehler!)
            gp_box = project_image_point_to_ground_enu(
                ((x1 + x2) * 0.5) / float(W),
                (y2 - bh * 0.05) / float(H),
                drone_enu,
                heading_deg,
                gimbal_pitch_deg,
                fov_h_deg=self.fov_h_deg,
                aspect_wh=aspect_wh,
                target_z_m=0.0,
            )
            if gp_box is not None:
                d_est = math.sqrt((gp_box[0] - drone_enu[0]) ** 2 + (gp_box[1] - drone_enu[1]) ** 2 + alt_m ** 2)
            else:
                d_est = max(6.0, alt_m / max(0.25, math.sin(math.radians(max(15.0, abs(gimbal_pitch_deg))))))
            exp_px = _expected_person_px(d_est)

            # Geometrischer Kegel-/Mini-Objekt-Filter: ein Verkehrskegel (~0.4 m) ist < 45 % einer stehenden Person!
            fx_px = (W * 0.5) / math.tan(math.radians(self.fov_h_deg * 0.5))
            exp_person_h_px = max(10.0, (1.55 * fx_px * math.cos(math.radians(max(0.0, min(75.0, abs(gimbal_pitch_deg)))))) / max(4.0, d_est))
            if bh < exp_person_h_px * 0.45 and conf < 0.65:
                continue

            # Eine Einzelperson ist schmal (bw <= 2.1*exp_px) — NUR echte breite Mehrpersonen-Pulks teilen!
            is_true_crowd_blob = (
                bw > exp_px * 2.1
                and bh > exp_px * 1.45
                and (bw * bh) > (exp_px * exp_px * 4.2)
            )
            if not is_true_crowd_blob:
                cx = (x1 + x2) * 0.5
                head_y = y1 + bh * 0.18
                foot_y = y2 - bh * 0.05
                # Exakte Boden-Projektion über den Fußpunkt (z = 0.0 m)!
                _add_obs(cx, head_y, cx, foot_y, 0.0, conf, "yolo_single")
            else:
                crowd_boxes.append((d, (x1, y1, x2, y2), exp_px, d_est, conf))

        # 3) Echte Mehrpersonen-Pulks: NUR noch per Distance-Transform zerlegen, falls das 2. Kopf-YOLO
        #    diesen Pulk noch nicht selbst mit >= 2 echten Köpfen abgedeckt hat!
        for _d, box_px, exp_px, d_est, conf in crowd_boxes:
            x1, y1, x2, y2 = box_px
            heads_inside = sum(1 for cx, cy in covered_pts_px if x1 <= cx <= x2 and y1 <= cy <= y2)
            if head_yolo_hits >= 2 and heads_inside >= 2:
                continue
            splits = self._split_true_crowd_blob(
                bgr=bgr,
                box_px=box_px,
                exp_px=exp_px,
                d_est=d_est,
                conf=conf,
                vehicle_mask=vehicle_mask,
                covered_pts_px=covered_pts_px,
                depth_map_m=depth_map_m,
            )
            if splits:
                for hx, hy, fx, fy, sc in splits:
                    _add_obs(hx, hy, fx, fy, 0.0, sc, "crowd_dt_peak")
            else:
                # Falls der Pulk noch gar keinen abgedeckten Punkt enthält -> 1 sauberer Mittelpunkt
                has_any = any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy in covered_pts_px)
                if not has_any:
                    cx = (x1 + x2) * 0.5
                    _add_obs(cx, y1 + (y2 - y1) * 0.25, cx, y2 - (y2 - y1) * 0.08, 0.0, conf, "yolo_cluster_center")

        # 4) Metrisches 3D-NMS (physischer Mindestabstand 0.30 m, bis 650 Personen fuer grosse Plaetze!)
        return _nms_points_3d(raw_obs, min_dist_m=self.MIN_3D_PERSON_SPACING_M, max_points=650)

    def _gate_px(self, v_px: float) -> float:
        """Zuordnungs-Gate in Pixel: ~0.8 m am Boden → nahe Köpfe großzügig, ferne eng (9–48 px)."""
        ppm = self._cam.px_per_meter_at_row(v_px) if self._cam is not None else 18.0
        return float(np.clip(ppm * 0.8 + 5.0, 9.0, 48.0))

    def _update_tracks_locked(
        self,
        obs: List[Dict[str, Any]],
        now_mono: float,
        now_wall: float,
        drone_enu: Tuple[float, float, float],
        heading_deg: float,
        gimbal_pitch_deg: float,
        aspect_wh: float,
        W: int,
        H: int,
    ) -> None:
        dt = max(0.03, min(0.5, now_mono - self._last_mono)) if self._last_mono > 0.0 else 0.1
        self._last_mono = now_mono

        tids = list(self._tracks.keys())
        preds: Dict[int, Tuple[float, float]] = {}
        for tid in tids:
            tr = self._tracks[tid]
            dt_t = max(0.03, min(0.6, now_mono - tr["last_update_mono"]))
            preds[tid] = tr["kf"].predict(dt_t)

        # Optimale Hungarian-Zuordnung über 3D-Welt-Abstand
        BIG_COST = 1e6
        matched_tracks = set()
        matched_obs = set()
        if tids and obs:
            # Zuordnung im BILDRAUM (Pixel, normiert auf ein Gate je Bildzeile): Die Weltposition kommt aus
            # verrauschter Bodenprojektion (nahe am Horizont ±Meter) und ließ Tracks ständig abreißen.
            cost_mat = np.full((len(tids), len(obs)), BIG_COST, dtype=np.float64)
            obs_uv = np.array([[o["u_px"], o["v_px"]] for o in obs], dtype=np.float64)
            for ri, tid in enumerate(tids):
                tr = self._tracks[tid]
                dt_t = max(0.03, min(2.0, now_mono - tr["last_update_mono"]))
                pu = tr["uf"] + tr["pvu"] * min(dt_t, 0.8)
                pv = tr["vf"] + tr["pvv"] * min(dt_t, 0.8)
                gate = self._gate_px(pv)
                if tr["state"] == "coasting":
                    gate *= 1.25
                conf_bonus = 0.08 if tr["hits"] >= self.CONFIRM_HITS else 0.0
                d_px = np.hypot(obs_uv[:, 0] - pu, obs_uv[:, 1] - pv)
                for ci in np.nonzero(d_px <= gate)[0]:
                    cost_mat[ri, int(ci)] = max(0.0, float(d_px[ci]) / gate - conf_bonus)

            assignments = _optimal_assign(cost_mat, max_cost=1.0)
            for ri, ci in assignments:
                tid = tids[ri]
                o = obs[ci]
                matched_tracks.add(tid)
                matched_obs.add(ci)

                tr = self._tracks[tid]
                old_e, old_n = tr["e"], tr["n"]
                dist_cam = math.hypot(o["e"] - drone_enu[0], o["n"] - drone_enu[1])
                meas_scale = max(0.8, (dist_cam / 18.0) ** 1.4)
                new_e, new_n, new_ve, new_vn = tr["kf"].update(o["e"], o["n"], meas_scale=meas_scale)
                new_e, new_n = round(new_e, 2), round(new_n, 2)
                new_ve, new_vn = round(new_ve, 2), round(new_vn, 2)

                spd = round(math.hypot(new_ve, new_vn), 2)
                if spd < 0.28:
                    new_ve, new_vn, spd = 0.0, 0.0, 0.0
                delta_m = round(math.hypot(new_e - old_e, new_n - old_n), 2)

                tr["e"] = new_e
                tr["n"] = new_n
                tr["u"] = o["u"]
                tr["ve"] = new_ve
                tr["vn"] = new_vn
                tr["speed_mps"] = spd
                tr["heading_deg"] = (
                    round((math.degrees(math.atan2(new_ve, new_vn)) + 360.0) % 360.0, 1)
                    if spd >= 0.35
                    else tr.get("heading_deg")
                )
                tr["delta_m"] = delta_m
                if delta_m >= 0.08:
                    tr["distance_traveled_m"] = round(tr["distance_traveled_m"] + delta_m, 2)

                # Glatte Bildkoordinaten (stabile Anzeige direkt auf der Person ohne Pixel-Zittern!)
                tr["u_norm"] = round(0.62 * tr["u_norm"] + 0.38 * o["u_norm"], 4)
                tr["v_norm"] = round(0.62 * tr["v_norm"] + 0.38 * o["v_norm"], 4)
                tr["u_px"] = int(round(tr["u_norm"] * W))
                tr["v_px"] = int(round(tr["v_norm"] * H))
                dt_px = max(0.05, now_mono - tr["last_update_mono"])
                new_uf, new_vf = tr["u_norm"] * W, tr["v_norm"] * H
                tr["pvu"] = float(np.clip(0.65 * tr["pvu"] + 0.35 * (new_uf - tr["uf"]) / dt_px, -120.0, 120.0))
                tr["pvv"] = float(np.clip(0.65 * tr["pvv"] + 0.35 * (new_vf - tr["vf"]) / dt_px, -120.0, 120.0))
                tr["uf"], tr["vf"] = new_uf, new_vf
                tr["conf"] = round(0.6 * tr["conf"] + 0.4 * o["conf"], 2)
                tr["source"] = o["source"]
                tr["hits"] += 1
                tr["missed_s"] = 0.0
                tr["state"] = "tracked"
                tr["last_seen_mono"] = now_mono
                tr["last_update_mono"] = now_mono
                tr["last_seen_wall"] = round(now_wall, 2)

                trail = tr["trail_enu"]
                if (not trail) or math.hypot(new_e - trail[-1][0], new_n - trail[-1][1]) >= 0.25:
                    trail.append([new_e, new_n, tr["u"]])
                    if len(trail) > self.MAX_TRAIL_LEN:
                        del trail[: len(trail) - self.MAX_TRAIL_LEN]

                trail_uv = tr["trail_uv"]
                if (not trail_uv) or math.hypot(tr["u_norm"] - trail_uv[-1][0], tr["v_norm"] - trail_uv[-1][1]) >= 0.006:
                    trail_uv.append([tr["u_norm"], tr["v_norm"]])
                    if len(trail_uv) > 10:
                        del trail_uv[: len(trail_uv) - 10]

        # Unmatched Tracks: kurzes internes Coasting oder Entfernen
        to_delete = []
        for tid, tr in self._tracks.items():
            if tid in matched_tracks:
                continue
            missed_s = now_mono - tr["last_seen_mono"]
            tr["missed_s"] = round(missed_s, 2)
            limit = self.COAST_MAX_SEC if tr["hits"] >= self.CONFIRM_HITS else self.EXPIRE_UNCONFIRMED_SEC
            if missed_s > limit:
                to_delete.append(tid)
                continue
            pe, pn = preds[tid]
            tr["ve"] = round(float(tr["kf"].x[2]) * 0.85, 2)
            tr["vn"] = round(float(tr["kf"].x[3]) * 0.85, 2)
            tr["kf"].x[2] = tr["ve"]
            tr["kf"].x[3] = tr["vn"]
            tr["delta_m"] = round(math.hypot(pe - tr["e"], pn - tr["n"]), 2)
            tr["e"] = round(pe, 2)
            tr["n"] = round(pn, 2)
            tr["speed_mps"] = round(math.hypot(tr["ve"], tr["vn"]), 2)
            tr["state"] = "coasting"
            dt_coast = max(0.03, min(0.5, now_mono - tr["last_update_mono"]))
            tr["last_update_mono"] = now_mono
            # WICHTIG: Im Bildraum sanft weiterführen statt über verrauschte ENU-Rückprojektion zu teleportieren!
            # (ENU-Rückprojektion schoss Tracks beim 1. verpassten Frame aus ihrem eigenen Match-Gate -> ID-Abriss!)
            tr["uf"] = float(np.clip(tr["uf"] + tr["pvu"] * dt_coast, 0.0, float(max(1, W - 1))))
            tr["vf"] = float(np.clip(tr["vf"] + tr["pvv"] * dt_coast, 0.0, float(max(1, H - 1))))
            tr["u_norm"] = round(tr["uf"] / float(max(1, W)), 4)
            tr["v_norm"] = round(tr["vf"] / float(max(1, H)), 4)
            tr["u_px"] = int(round(tr["uf"]))
            tr["v_px"] = int(round(tr["vf"]))
            tr["pvu"] *= 0.72
            tr["pvv"] *= 0.72

        for tid in to_delete:
            del self._tracks[tid]

        # Neue Tracks nur anlegen, wenn kein aktiver Track näher als DUPLICATE_GUARD_M steht!
        for oi, o in enumerate(obs):
            if oi in matched_obs:
                continue
            dup_px = float(np.clip(
                (self._cam.px_per_meter_at_row(o["v_px"]) if self._cam is not None else 18.0) * self.DUPLICATE_GUARD_M,
                2.5, 14.0,
            ))
            if any(
                math.hypot(o["u_px"] - tr["uf"], o["v_px"] - tr["vf"]) < dup_px
                for tr in self._tracks.values()
            ):
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = {
                "pt_id": tid,
                "kf": _KalmanTrack2D(o["e"], o["n"]),
                "e": o["e"],
                "n": o["n"],
                "u": o["u"],
                "ve": 0.0,
                "vn": 0.0,
                "speed_mps": 0.0,
                "heading_deg": None,
                "delta_m": 0.0,
                "distance_traveled_m": 0.0,
                "u_norm": round(o["u_norm"], 4),
                "v_norm": round(o["v_norm"], 4),
                "u_px": o["u_px"],
                "v_px": o["v_px"],
                "uf": float(o["u_px"]),
                "vf": float(o["v_px"]),
                "pvu": 0.0,
                "pvv": 0.0,
                "conf": round(o["conf"], 2),
                "source": o["source"],
                "hits": 1,
                "missed_s": 0.0,
                "state": "tentative",
                "first_seen_mono": now_mono,
                "last_seen_mono": now_mono,
                "last_update_mono": now_mono,
                "last_seen_wall": round(now_wall, 2),
                "trail_enu": [[o["e"], o["n"], o["u"]]],
                "trail_uv": [[round(o["u_norm"], 4), round(o["v_norm"], 4)]],
            }

    def extract(
        self,
        bgr: np.ndarray,
        detections: List[Dict[str, Any]],
        depth_map_m: Optional[np.ndarray],
        drone_enu: Tuple[float, float, float],
        heading_deg: float,
        gimbal_pitch_deg: float,
        home_lat: float,
        home_lon: float,
        now_mono: Optional[float] = None,
        aerial_map: Optional[np.ndarray] = None,
        aerial_list: Optional[List[str]] = None,
        auto_calibrate: bool = False,
        fov_h_deg: Optional[float] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        mono = time.monotonic() if now_mono is None else float(now_mono)
        wall = time.time()
        H, W = bgr.shape[:2]
        aspect_wh = W / float(max(1, H))

        # Kamera-Selbstkalibrierung (Video/Foto/Mast ohne Telemetrie): Pose & Höhe aus metrischer Tiefe
        self._depth_ctx = None
        fixed = self._fixed_pose
        if fixed is not None:
            # Feste Pose: keine Selbstschätzung, keine monokulare Tiefe → exakte Strahl×Boden-Geometrie
            if abs(float(fixed["fov_h_deg"]) - self.fov_h_deg) > 0.1:
                self.fov_h_deg = float(fixed["fov_h_deg"])
                self.calib.fov_h_deg = self.fov_h_deg
            drone_enu = (float(drone_enu[0]), float(drone_enu[1]), float(fixed["height_m"]))
            gimbal_pitch_deg = float(fixed["pitch_deg"])
            auto_calibrate = False
            self._cam = CameraModel(
                float(fixed["height_m"]), float(fixed["pitch_deg"]), self.fov_h_deg, W, H, float(heading_deg)
            )
        elif fov_h_deg is not None and abs(float(fov_h_deg) - self.fov_h_deg) > 0.1:
            self.fov_h_deg = float(fov_h_deg)
            self.calib.fov_h_deg = float(fov_h_deg)
            self.calib.reset()
            self.reset()
        if auto_calibrate:
            self.calib.fov_h_deg = self.fov_h_deg
            self._calib_seq += 1
            if depth_map_m is not None and (self._calib_seq % 8 == 1 or not self.calib.last.get("ok")):
                try:
                    self.calib.update_from_depth(
                        depth_map_m, aerial_map, aerial_list, list(self.head_yolo.last_sizes), W, H
                    )
                except Exception as exc:  # pragma: no cover
                    logger.debug("Auto-Kalibrierung Fehler: %s", exc)
            cal_pitch, cal_h = self.calib.pose()
            drone_enu = (float(drone_enu[0]), float(drone_enu[1]), float(cal_h))
            gimbal_pitch_deg = float(cal_pitch)
            if depth_map_m is not None and self.calib.last.get("ok"):
                self._depth_ctx = (depth_map_m, self.calib.depth_scale(), float(cal_pitch), float(cal_h))
            self._cam = CameraModel(float(cal_h), float(cal_pitch), self.fov_h_deg, W, H, float(heading_deg))
        elif fixed is None:
            # Drohne/Live mit Telemetrie: Pose direkt aus Höhe + Gimbal
            if float(drone_enu[2]) > 2.0 and -89.0 <= float(gimbal_pitch_deg) <= -3.0:
                self._cam = CameraModel(
                    float(drone_enu[2]), float(gimbal_pitch_deg), self.fov_h_deg, W, H, float(heading_deg)
                )
            else:
                self._cam = None

        obs = self._detect_raw_points(
            bgr, detections, depth_map_m, drone_enu, heading_deg, gimbal_pitch_deg,
            aerial_map=aerial_map, aerial_list=aerial_list,
        )

        person_points_3d: List[Dict[str, Any]] = []
        cloud_pts: List[Dict[str, Any]] = []

        with self._lock:
            self._update_tracks_locked(obs, mono, wall, drone_enu, heading_deg, gimbal_pitch_deg, aspect_wh, W, H)

            confirmed = [tr for tr in self._tracks.values() if tr["hits"] >= self.CONFIRM_HITS]
            if not confirmed and self._tracks:
                confirmed = list(self._tracks.values())
            confirmed.sort(key=lambda tr: tr["pt_id"])

            for tr in confirmed:
                pe, pn, pu = tr["e"], tr["n"], tr["u"]
                lat, lon = enu_to_gps(pe, pn, home_lat, home_lon)
                person_points_3d.append(
                    {
                        "pt_id": tr["pt_id"],
                        "cls": "person",
                        "state": tr["state"],
                        "hits": tr["hits"],
                        "age_s": round(max(0.0, mono - tr["first_seen_mono"]), 1),
                        "source": tr["source"],
                        "u_px": tr["u_px"],
                        "v_px": tr["v_px"],
                        "u_norm": tr["u_norm"],
                        "v_norm": tr["v_norm"],
                        "enu_m": [pe, pn, pu],
                        "lat": lat,
                        "lon": lon,
                        "velocity_enu_ms": [tr["ve"], tr["vn"]],
                        "speed_mps": tr["speed_mps"],
                        "heading_deg": tr["heading_deg"],
                        "delta_m": tr["delta_m"],
                        "distance_traveled_m": tr["distance_traveled_m"],
                        "trail_enu": list(tr["trail_enu"]),
                        "trail_uv": list(tr["trail_uv"]),
                        "conf": tr["conf"],
                    }
                )
                cloud_pts.append({"enu_m": [pe, pn, pu], "cls": "person", "pt_id": tr["pt_id"]})
                cloud_pts.append({"enu_m": [pe, pn, 0.7], "cls": "person", "pt_id": tr["pt_id"]})
                cloud_pts.append({"enu_m": [pe, pn, 0.1], "cls": "person", "pt_id": tr["pt_id"]})

            need_save = (mono - self._last_save_mono) >= self.DISK_SAVE_INTERVAL_S
            if need_save:
                self._last_save_mono = mono

        # Fahrzeug-3D-Punktwolke (rein aus 2D-RGB-Boxen -> Bodenebene)
        for d in detections:
            lbl = str(d.get("label") or "").lower()
            if lbl not in VEHICLE_LABELS:
                continue
            x1n, y1n, x2n, y2n = d["bbox_norm"]
            for fu in (0.25, 0.50, 0.75):
                for fv in (0.40, 0.70, 0.90):
                    gp = project_image_point_to_ground_enu(
                        float(x1n) + (float(x2n) - float(x1n)) * fu,
                        float(y1n) + (float(y2n) - float(y1n)) * fv,
                        drone_enu,
                        heading_deg,
                        gimbal_pitch_deg,
                        fov_h_deg=self.fov_h_deg,
                        aspect_wh=aspect_wh,
                        target_z_m=0.5,
                    )
                    if gp is not None:
                        cloud_pts.append({"enu_m": [gp[0], gp[1], 0.8], "cls": lbl, "pt_id": int(d.get("id", 0))})

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if self.head_yolo.available:
            pc_mode = f"dual_yolo_head_kalman ({self.head_yolo.model_label})"
        elif self.p2pnet.available:
            pc_mode = "2d_rgb_p2pnet_kalman"
        else:
            pc_mode = "2d_rgb_yolo_kalman"
        payload = {
            "schema": "augustus_live_pointcloud_v3_rgb_kalman",
            "mode": pc_mode,
            "head_yolo_active": self.head_yolo.available,
            "head_yolo_model": self.head_yolo.model_label,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ts": round(wall, 2),
            "latency_ms": ms,
            "person_count": len(person_points_3d),
            "moving_person_count": sum(1 for p in person_points_3d if p["speed_mps"] >= 0.4),
            "cloud_point_count": len(cloud_pts),
            "person_points": person_points_3d,
            "cloud_points": cloud_pts,
        }
        if need_save:
            threading.Thread(target=self._save_json, args=(payload,), name="PointCloudSave", daemon=True).start()
        return payload

    def _save_json(self, payload: Dict[str, Any]) -> None:
        try:
            tmp = self.out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.out_path)
        except Exception:
            pass
