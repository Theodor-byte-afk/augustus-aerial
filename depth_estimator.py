#!/usr/bin/env python3
"""
Lokale Echtzeit-Tiefenschätzung & Metrische Skalen-Kalibrierung (`depth_estimator.py`).

- Nutzt **Depth Anything V2 Metric Outdoor Small (ONNX, 308×308)** auf der
  **AMD RX 5700 XT via `DmlExecutionProvider` (DirectML / DirectX 12)** mit
  automatischem Fallback auf CPU bzw. das ältere relative INT8-Modell.
- **Laufende metrische Skalen-Kalibrierung gegen Drift (100 % Sim-to-Real-Parität):**
  Eicht den Tiefenmaßstab `scale_a` kontinuierlich per EMA gegen reale Mavic-Pro-Sensoren
  (bzw. deren 1:1 AirSim Digital-Twin-Pendants):
    1. `front_stereo_m` (0,7–30 m) im zentralen Blickfeld
    2. `downward_ultrasonic_m` (0,1–8 m, ±0,1 m genau) + `gimbal_pitch_deg`
    3. `altitude_agl_m` (Baro/GPS) + `gimbal_pitch_deg` (Bodenebenen-Geometrie)
- Liefert:
  - Kalibrierte 2D-Tiefenkarte (`float32` in Metern) für erodierte YOLO-seg-Maskenfusion
  - 3-Zonen- und 5-Spalten-Hindernisabstände (`left_m`, `center_m`, `right_m`, `min_front_m`)
  - Live-Turbo-Colormap für `/api/vision/depth.jpg`
"""

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None  # type: ignore

logger = logging.getLogger(__name__)

# Globaler DirectML/DX12-Lock: verhindert GPU-Command-Queue-Races auf AMD-Treibern,
# wenn DepthEstimator, VisionTracker und SAHI denselben DmlExecutionProvider teilen!
DML_GPU_LOCK = threading.Lock()


class DepthEstimator:
    """GPU-beschleunigter (DirectML) metrischer Tiefenschätzer mit Sensor-Kalibrierung."""

    METRIC_MODEL = Path("local_llm/models/depth_v2_metric_outdoor_small/model_308.onnx")
    LEGACY_MODEL = Path("local_llm/models/depth_v2_small/onnx/model_int8.onnx")
    METRIC_INPUT_SIZE = 308
    LEGACY_INPUT_SIZE = 196
    LEGACY_CALIB_SCALE = 15.5
    BRAKE_THRESHOLD_M = 2.4
    FOV_H_DEG = 78.8

    def __init__(
        self,
        state: Any,
        drone: Any = None,
        model_path: Optional[Path] = None,
        interval_sec: float = 0.08,
    ) -> None:
        self.state = state
        self.drone = drone
        self.model_path = Path(model_path) if model_path else None
        self.interval_sec = max(0.03, float(interval_sec))
        self.lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._sess: Any = None
        self._inp_name: str = "pixel_values"
        self.is_metric_model: bool = False
        self.input_size: int = self.METRIC_INPUT_SIZE
        self.active_provider: str = "CPU"

        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

        # Online-Skalen-Kalibrierung (d_calibrated = scale_factor * d_raw)
        self.scale_factor: float = 1.0
        self.calib_source: str = "init"
        self.calib_samples: int = 0

        self.ready: bool = False
        self.last_latency_ms: Optional[int] = None
        self.latest_depth_map: Optional[np.ndarray] = None  # float32 (H, W) in Metern
        self.zones: Dict[str, Any] = {
            "left_m": None,
            "center_m": None,
            "right_m": None,
            "min_front_m": None,
            "obstacle_brake": False,
            "scale_factor": 1.0,
            "calib_source": "init",
            "provider": "CPU",
            "metric_model": False,
        }
        self.latest_colormap_jpeg: Optional[bytes] = None
        self.last_update_ts: float = 0.0

    def attach_drone(self, drone: Any) -> None:
        self.drone = drone

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _select_model(self) -> Optional[Path]:
        if self.model_path is not None and self.model_path.exists():
            self.is_metric_model = "metric" in str(self.model_path).lower()
            self.input_size = self.METRIC_INPUT_SIZE if self.is_metric_model else self.LEGACY_INPUT_SIZE
            return self.model_path
        if self.METRIC_MODEL.exists():
            self.is_metric_model = True
            self.input_size = self.METRIC_INPUT_SIZE
            return self.METRIC_MODEL
        if self.LEGACY_MODEL.exists():
            self.is_metric_model = False
            self.input_size = self.LEGACY_INPUT_SIZE
            return self.LEGACY_MODEL
        return None

    def _load_model(self) -> bool:
        if ort is None:
            logger.warning("DepthEstimator: onnxruntime nicht installiert.")
            return False
        path = self._select_model()
        if path is None:
            logger.warning("DepthEstimator: Kein ONNX-Tiefenmodell gefunden.")
            return False

        avail = ort.get_available_providers()
        # DirectML auf RX 5700 XT bevorzugen; INT8-Legacy-Modelle laufen teils schneller auf CPU
        if "DmlExecutionProvider" in avail and self.is_metric_model:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        elif "DmlExecutionProvider" in avail:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        try:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if "DmlExecutionProvider" not in providers:
                opts.intra_op_num_threads = 4
                opts.inter_op_num_threads = 1
            else:
                # DirectML benötigt sequentielle Ausführung + deaktiviertes Mem-Pattern für Stabilität
                opts.enable_mem_pattern = False
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

            with DML_GPU_LOCK:
                self._sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
            self._inp_name = self._sess.get_inputs()[0].name
            in_shape = self._sess.get_inputs()[0].shape
            if len(in_shape) == 4 and isinstance(in_shape[2], int) and in_shape[2] > 0:
                self.input_size = int(in_shape[2])
            used = self._sess.get_providers()
            self.active_provider = "DirectML-GPU" if "DmlExecutionProvider" in used else "CPU"
            self.ready = True
            logger.info(
                "DepthEstimator geladen: %s (%dx%d, metric=%s, provider=%s)",
                path.name,
                self.input_size,
                self.input_size,
                self.is_metric_model,
                self.active_provider,
            )
            return True
        except Exception as exc:
            logger.error("DepthEstimator Ladefehler (%s): %s", providers, exc)
            if "DmlExecutionProvider" in providers:
                try:
                    self._sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                    self._inp_name = self._sess.get_inputs()[0].name
                    self.active_provider = "CPU"
                    self.ready = True
                    return True
                except Exception as exc2:
                    logger.error("DepthEstimator CPU-Fallback Fehler: %s", exc2)
            return False

    def _update_scale_calibration(self, raw_depth_m: np.ndarray, telemetry: Dict[str, Any]) -> None:
        """
        Eicht `self.scale_factor` laufend gegen echte Mavic-Pro-Sensoren / AirSim-Digital-Twin (AP6 gimbal-abhängig!):
        1) Front-Stereo-Rangefinder (0.8..28 m) NUR bei Gimbal > -15° (sonst zeigt die Kamera nach unten!)
        2) Bei Nadir-Blick (Gimbal < -70°): Ultraschall/Baro direkt gegen das Mittenfenster (Strahl senkrecht!)
        3) Bei Schrägblick (-70°..0°): Ultraschall/Baro + Gimbal-Pitch gegen unteren Bodenstreifen (78–88%).
        """
        h, w = raw_depth_m.shape[:2]
        candidates: list[Tuple[float, float, str]] = []  # (ratio, weight, source)
        gimbal_deg = float(telemetry.get("gimbal_pitch_deg") or 0.0)

        # 1) AP6: Front-Stereo-Anker NUR wenn Gimbal fast waagrecht (> -15°) -> kein Verstellen bei Nadir-Blick!
        front_stereo = telemetry.get("front_stereo_m")
        if gimbal_deg > -15.0 and front_stereo is not None and 0.8 <= float(front_stereo) <= 28.0:
            cy1, cy2 = int(h * 0.43), int(h * 0.57)
            cx1, cx2 = int(w * 0.43), int(w * 0.57)
            center_raw = float(np.percentile(raw_depth_m[cy1:cy2, cx1:cx2], 25))
            if 0.4 <= center_raw <= 60.0:
                ratio = float(front_stereo) / center_raw
                if 0.45 <= ratio <= 2.2:
                    candidates.append((ratio, 0.22, "front_stereo"))

        # 2) Höhen-Anker (bevorzugt DownwardUltrasonic < 7.5m, sonst Baro/GPS rel_alt_m)
        ultra_m = telemetry.get("downward_ultrasonic_m")
        alt_m = telemetry.get("rel_alt_m")
        h_agl = None
        h_src = ""
        if ultra_m is not None and 0.4 <= float(ultra_m) <= 7.5:
            h_agl = float(ultra_m)
            h_src = "ultrasonic"
        elif alt_m is not None and 1.2 <= float(alt_m) <= 80.0:
            h_agl = float(alt_m)
            h_src = "baro_alt"

        if h_agl is not None:
            if gimbal_deg < -70.0:
                # AP6: Bei Nadir-Blick (-70°..-90°) direkt das Mittenfenster (40–60%) gegen senkrechten Abstand eichen!
                sin_g = max(0.90, math.sin(math.radians(min(90.0, abs(gimbal_deg)))))
                expected_center_dist = h_agl / sin_g
                center_patch = raw_depth_m[int(h * 0.40) : int(h * 0.60), int(w * 0.40) : int(w * 0.60)]
                raw_center = float(np.median(center_patch))
                if 0.3 <= raw_center <= 80.0:
                    ratio = expected_center_dist / raw_center
                    if 0.45 <= ratio <= 2.2:
                        weight = 0.20 if h_src == "ultrasonic" else 0.10
                        candidates.append((ratio, weight, f"nadir_{h_src}"))
            else:
                # Vertikaler Sichtfeld-Winkel (16:9 bei 78.8° H-FOV -> ~49.5° V-FOV)
                v_fov_deg = math.degrees(2.0 * math.atan(math.tan(math.radians(self.FOV_H_DEG / 2.0)) * (9.0 / 16.0)))
                ray_down_deg = (-gimbal_deg) + 0.32 * v_fov_deg
                if ray_down_deg >= 14.0:
                    expected_ground_dist = h_agl / math.sin(math.radians(min(89.0, ray_down_deg)))
                    if 0.8 <= expected_ground_dist <= 65.0:
                        strip = raw_depth_m[int(h * 0.78) : int(h * 0.88), int(w * 0.35) : int(w * 0.65)]
                        raw_ground = float(np.median(strip))
                        if 0.4 <= raw_ground <= 80.0:
                            ratio = expected_ground_dist / raw_ground
                            if 0.45 <= ratio <= 2.2:
                                weight = 0.16 if h_src == "ultrasonic" else 0.08
                                candidates.append((ratio, weight, h_src))

        if not candidates:
            return
        # Stärksten Anker (oder gewichtetes Mittel) per EMA anwenden
        tot_w = sum(w_i for _, w_i, _ in candidates)
        target_ratio = sum(r * w_i for r, w_i, _ in candidates) / tot_w
        alpha = min(0.28, tot_w)
        new_scale = (1.0 - alpha) * self.scale_factor + alpha * target_ratio
        self.scale_factor = round(max(0.50, min(2.0, new_scale)), 4)
        self.calib_source = "+".join(s for _, _, s in candidates)
        self.calib_samples += 1

    def estimate_frame(
        self, bgr_frame: np.ndarray, telemetry: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        """Schätzt kalibrierte metrische 2D-Tiefenkarte + 3-Zonen-Hindernisse + Colormap."""
        if not self.ready or self._sess is None or bgr_frame is None:
            return None
        t0 = time.monotonic()
        sz = self.input_size
        rgb = cv2.cvtColor(cv2.resize(bgr_frame, (sz, sz)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((rgb.transpose(2, 0, 1) - self._mean) / self._std)[None, ...]
        with DML_GPU_LOCK:
            pred = self._sess.run(None, {self._inp_name: x})[0]
        if pred.ndim == 3:
            pred = pred[0]
        elif pred.ndim == 4:
            pred = pred[0, 0]
        ms = int((time.monotonic() - t0) * 1000)

        if self.is_metric_model:
            # Depth Anything V2 Metric Outdoor gibt direkt metrische Tiefe in Metern aus!
            raw_m = np.clip(np.nan_to_num(pred.astype(np.float32), nan=40.0, posinf=80.0, neginf=0.3), 0.3, 80.0)
        else:
            # Legacy relative Inverse-Depth -> grobe Meter-Umrechnung
            inv = np.clip(pred.astype(np.float32), 0.2, 50.0)
            raw_m = np.clip(self.LEGACY_CALIB_SCALE / inv, 0.4, 50.0)

        if telemetry is not None:
            self._update_scale_calibration(raw_m, telemetry)

        depth_m = np.clip(raw_m * self.scale_factor, 0.3, 80.0)

        # Flugkorridor-Band (28% bis 72% vertikal -> ignoriert Himmel & Boden direkt unter Kamera)
        dh, dw = depth_m.shape[:2]
        roi = depth_m[int(dh * 0.28) : int(dh * 0.72), :]
        t1, t2 = dw // 3, (2 * dw) // 3

        def _zone_m(patch: np.ndarray) -> float:
            # 15.-Perzentil = konservative vordere Hinderniskante in Metern
            return round(float(np.percentile(patch, 15)), 2)

        left_m = _zone_m(roi[:, :t1])
        center_m = _zone_m(roi[:, t1:t2])
        right_m = _zone_m(roi[:, t2:])
        min_front_m = round(min(left_m, center_m, right_m), 2)
        brake = center_m < self.BRAKE_THRESHOLD_M

        # Kompakte Turbo-Colormap (nah = warm/rot, fern = blau) für /api/vision/depth.jpg
        inv_vis = np.clip(1.0 / np.maximum(depth_m, 0.5), 0.0, 1.0)
        norm = ((inv_vis - float(inv_vis.min())) / max(1e-4, float(inv_vis.max() - inv_vis.min())) * 255.0).astype(np.uint8)
        cm = cv2.applyColorMap(cv2.resize(norm, (320, 180)), cv2.COLORMAP_TURBO)
        cv2.rectangle(cm, (0, 0), (320, 24), (16, 18, 26), -1)
        tag = f"L:{left_m:.1f} C:{center_m:.1f} R:{right_m:.1f}m | {ms}ms {self.active_provider[:3]}"
        cv2.putText(
            cm,
            tag,
            (5, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (80, 255, 160) if not brake else (80, 100, 255),
            1,
            cv2.LINE_AA,
        )
        ok_enc, jpg_buf = cv2.imencode(".jpg", cm, [int(cv2.IMWRITE_JPEG_QUALITY), 78])

        zones = {
            "left_m": left_m,
            "center_m": center_m,
            "right_m": right_m,
            "min_front_m": min_front_m,
            "obstacle_brake": brake,
            "latency_ms": ms,
            "scale_factor": self.scale_factor,
            "calib_source": self.calib_source,
            "provider": self.active_provider,
            "metric_model": self.is_metric_model,
        }
        with self.lock:
            self.latest_depth_map = depth_m
            self.zones = zones
            self.last_latency_ms = ms
            self.last_update_ts = time.monotonic()
            if ok_enc:
                self.latest_colormap_jpeg = jpg_buf.tobytes()
        return zones

    def get_depth_map(self) -> Tuple[Optional[np.ndarray], float]:
        """Liefert die aktuellste kalibrierte 2D-Tiefenkarte (float32, Meter) und ihr Alter in Sekunden."""
        with self.lock:
            if self.latest_depth_map is None:
                return None, 999.0
            age = time.monotonic() - self.last_update_ts
            return self.latest_depth_map.copy(), age

    @staticmethod
    def sample_eroded_mask_depth(
        depth_map_m: np.ndarray,
        mask_or_poly: Optional[np.ndarray],
        bbox_norm: Tuple[float, float, float, float],
        erode_frac: float = 0.08,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Masken-gefilterte Tiefenmessung (WP 3):
        - Legt die leicht nach innen erodierte YOLO-seg-Maske auf die kalibrierte Tiefenkarte.
        - 20.-Perzentil = vordere Hinderniskante (`d_front_m`),
        - Median = Objektzentrum (`d_center_m`).
        - Falls keine Polygonmaske vorhanden ist, fällt sauber auf ein 60%-Innenfenster der BBox zurück.
        """
        dh, dw = depth_map_m.shape[:2]
        if mask_or_poly is not None and mask_or_poly.size > 0:
            if mask_or_poly.ndim == 2 and mask_or_poly.shape[1] == 2:
                # Normalisierte Polygon-Punkte [[x, y], ...] in [0..1]
                pts = np.round(mask_or_poly * np.array([dw - 1, dh - 1], dtype=np.float32)).astype(np.int32)
                m_bin = np.zeros((dh, dw), dtype=np.uint8)
                cv2.fillPoly(m_bin, [pts], 255)
            else:
                m_bin = (cv2.resize(mask_or_poly.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255

            ys, xs = np.where(m_bin > 0)
            if len(xs) >= 12:
                span = max(3, int(min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * erode_frac))
                k = max(3, (span | 1))  # ungerade Kernelgröße
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                eroded = cv2.erode(m_bin, kernel, iterations=1)
                vals = depth_map_m[eroded > 0]
                if vals.size < 8:
                    vals = depth_map_m[m_bin > 0]
                if vals.size >= 4:
                    d_front = round(float(np.percentile(vals, 20)), 2)
                    d_center = round(float(np.median(vals)), 2)
                    return d_front, d_center

        # Fallback: nach innen erodierte Bounding-Box (mittlere 60 %)
        x1n, y1n, x2n, y2n = bbox_norm
        dx = (x2n - x1n) * 0.20
        dy = (y2n - y1n) * 0.20
        ix1 = max(0, min(dw - 1, int((x1n + dx) * dw)))
        ix2 = max(ix1 + 1, min(dw, int((x2n - dx) * dw)))
        iy1 = max(0, min(dh - 1, int((y1n + dy) * dh)))
        iy2 = max(iy1 + 1, min(dh, int((y2n - dy) * dh)))
        patch = depth_map_m[iy1:iy2, ix1:ix2]
        if patch.size == 0:
            return None, None
        return round(float(np.percentile(patch, 20)), 2), round(float(np.median(patch)), 2)

    def get_zones(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self.zones)

    def get_center_dist_m(self, max_age_s: float = 0.30) -> Optional[float]:
        """Liefert die kalibrierte KI-Frontdistanz NUR wenn sie frisch ist (<= 0.30 s -> kein Blindflug!)."""
        with self.lock:
            if self.last_update_ts <= 0.0 or (time.monotonic() - self.last_update_ts) > max_age_s:
                return None
            return self.zones.get("center_m")

    def get_colormap_jpeg(self) -> Optional[bytes]:
        with self.lock:
            return self.latest_colormap_jpeg

    def _run(self) -> None:
        if not self._load_model():
            return
        last_seq = -1
        while self.state.running:
            # WN5-Fix: Auf neue Frame-Sequenz warten + Nur-Lese-Referenz statt 2.7 MB Kopie unter Lock!
            cond = getattr(self.state, "raw_frame_cond", None)
            if cond is not None:
                with cond:
                    if getattr(self.state, "raw_frame_seq", 0) == last_seq:
                        cond.wait(timeout=max(0.05, self.interval_sec))
                with self.state.lock:
                    cur_seq = getattr(self.state, "raw_frame_seq", 0)
                    frame = self.state.raw_frame
                if frame is None or cur_seq == last_seq:
                    continue
                last_seq = cur_seq
            else:
                time.sleep(self.interval_sec)
                with self.state.lock:
                    frame = self.state.raw_frame
                if frame is None:
                    continue
            telem = None
            if self.drone is not None:
                try:
                    telem = self.drone.get_status()
                except Exception:
                    telem = None
            try:
                self.estimate_frame(frame, telemetry=telem)
            except Exception as exc:
                logger.debug("DepthEstimator Schrittfehler: %s", exc)
