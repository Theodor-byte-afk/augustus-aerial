"""
Schicht 1 — Einheitliche Kamera- & Sensor-Quellen (`augustus/sensors/camera_source.py`)
=======================================================================================
Jede Quelle (feste Kamera, RTSP, Video-Datei, Webcam oder optionaler Drohnen-Adapter)
liefert identische `SensorFrame`-Objekte mit Zeitstempel, Kamerapose und optionalen Laserpunkten.
"""

from __future__ import annotations

import os
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from augustus.contracts import CameraPose, LaserPoint, SensorFrame


class BaseSensorSource(ABC):
    """Gemeinsame Schnittstelle aller Bild-Sensoren in Schicht 1."""

    @abstractmethod
    def read_frame(self) -> Optional[SensorFrame]:
        ...

    def close(self) -> None:
        return None


class VideoFileSensor(BaseSensorSource):
    """Echtzeit-Video-Sensor (1080p / 4K bis 3840x2160) mit sauberem Loop & optionalen Laser-Referenzpunkten."""

    def __init__(
        self,
        video_path: Path,
        cam_id: str = "cam_main",
        pose: Optional[CameraPose] = None,
        realtime: bool = True,
    ) -> None:
        self.video_path = Path(video_path)
        self.cam_id = cam_id
        self.realtime = bool(realtime)
        self._cap = cv2.VideoCapture(str(self.video_path))
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if not (5.0 <= self._fps <= 120.0):
            self._fps = 25.0
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
        self._pose = pose or CameraPose(
            cam_id=cam_id,
            kind="video_file",
            enu_m=(0.0, 0.0, 12.0),
            yaw_deg=0.0,
            pitch_deg=-10.0,
            fov_h_deg=72.0,
            width_px=w,
            height_px=h,
        )
        self._seq = 0
        self._last_mono = 0.0
        self._laser_lock = threading.Lock()
        self._laser_points: List[LaserPoint] = []

    def set_pose(self, pose: CameraPose) -> None:
        with self._laser_lock:
            self._pose = pose

    def set_laser_points(self, points: List[LaserPoint]) -> None:
        with self._laser_lock:
            self._laser_points = list(points)

    def read_frame(self) -> Optional[SensorFrame]:
        if not self._cap.isOpened():
            return None
        now_m = time.monotonic()
        if self.realtime and self._last_mono > 0.0:
            dt = max(0.0, min(1.0, now_m - self._last_mono))
            skip = max(0, int(round(dt * min(65.0, self._fps))) - 1)
            for _ in range(min(skip, 12)):
                if not self._cap.grab():
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    break
        self._last_mono = now_m
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        self._seq += 1
        h, w = frame.shape[:2]
        pose = CameraPose(
            cam_id=self.cam_id,
            kind=self._pose.kind,
            enu_m=self._pose.enu_m,
            yaw_deg=self._pose.yaw_deg,
            pitch_deg=self._pose.pitch_deg,
            fov_h_deg=self._pose.fov_h_deg,
            width_px=w,
            height_px=h,
        )
        with self._laser_lock:
            lpts = list(self._laser_points)
        return SensorFrame(
            cam_id=self.cam_id,
            pose=pose,
            frame_bgr=frame,
            ts_wall=time.time(),
            ts_mono=now_m,
            laser_points=lpts,
            frame_seq=self._seq,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


class RtspCameraSensor(BaseSensorSource):
    """
    Echtzeit-RTSP-Kamera-Sensor (z. B. Reolink E1 Zoom) mit:
      - TCP-Transport (kein Paketverlust-Bildsalat im WLAN)
      - Hintergrund-Grabber-Thread mit 1-Frame-Puffer (immer das neueste Live-Bild, minimale Latenz!)
      - Automatischem Reconnect bei kurzem WLAN-Aussetzer
    """

    def __init__(
        self,
        rtsp_url: str,
        cam_id: str = "reolink_e1_zoom",
        pose: Optional[CameraPose] = None,
    ) -> None:
        self.rtsp_url = str(rtsp_url).strip()
        self.cam_id = cam_id
        self._pose = pose or CameraPose(
            cam_id=cam_id,
            kind="ptz_live",
            enu_m=(0.0, 0.0, 3.0),
            yaw_deg=0.0,
            pitch_deg=-15.0,
            fov_h_deg=72.0,
            width_px=1280,
            height_px=720,
        )
        self._lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._laser_points: List[LaserPoint] = []
        self._seq = 0
        self._running = True
        self._connected = False
        self._last_error = ""
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;4000000")
        self._thread = threading.Thread(target=self._grab_loop, daemon=True, name=f"rtsp-{cam_id}")
        self._thread.start()

    @property
    def connected(self) -> bool:
        return self._connected

    def set_pose(self, pose: CameraPose) -> None:
        with self._lock:
            self._pose = pose

    def set_laser_points(self, points: List[LaserPoint]) -> None:
        with self._lock:
            self._laser_points = list(points)

    def _grab_loop(self) -> None:
        cap = None
        while self._running:
            if cap is None or not cap.isOpened():
                try:
                    cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if not cap.isOpened():
                        self._connected = False
                        self._last_error = "RTSP-Verbindung fehlgeschlagen"
                        time.sleep(1.5)
                        continue
                    self._connected = True
                    self._last_error = ""
                except Exception as exc:
                    self._connected = False
                    self._last_error = str(exc)
                    time.sleep(1.5)
                    continue

            ok, frame = cap.read()
            if not ok or frame is None:
                self._connected = False
                try:
                    cap.release()
                except Exception:
                    pass
                cap = None
                time.sleep(0.5)
                continue

            with self._lock:
                self._latest_bgr = frame
                self._seq += 1
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def read_frame(self) -> Optional[SensorFrame]:
        with self._lock:
            if self._latest_bgr is None:
                return None
            frame = self._latest_bgr
            h, w = frame.shape[:2]
            pose = CameraPose(
                cam_id=self.cam_id,
                kind=self._pose.kind,
                enu_m=self._pose.enu_m,
                yaw_deg=self._pose.yaw_deg,
                pitch_deg=self._pose.pitch_deg,
                fov_h_deg=self._pose.fov_h_deg,
                width_px=w,
                height_px=h,
            )
            lpts = list(self._laser_points)
            seq = self._seq
        return SensorFrame(
            cam_id=self.cam_id,
            pose=pose,
            frame_bgr=frame,
            ts_wall=time.time(),
            ts_mono=time.monotonic(),
            laser_points=lpts,
            frame_seq=seq,
        )

    def close(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


class DroneSensorAdapter(BaseSensorSource):
    """
    Schmaler v2-Drohnen-Adapter (kein Autopilot, keine Flugfähigkeiten!):
    „Drohne liefert Bild + Position und nimmt optional Blickziele an.“
    """

    def __init__(self, cam_id: str = "drone_opt") -> None:
        self.cam_id = cam_id
        self._lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._pose = CameraPose(cam_id=cam_id, kind="drone", enu_m=(0.0, 0.0, 25.0), pitch_deg=-45.0)
        self._laser_points: List[LaserPoint] = []
        self._look_target_enu: Optional[Tuple[float, float, float]] = None
        self._seq = 0

    def push_frame(
        self,
        frame_bgr: np.ndarray,
        enu_m: Tuple[float, float, float],
        yaw_deg: float,
        pitch_deg: float,
        laser_points: Optional[List[LaserPoint]] = None,
    ) -> None:
        h, w = frame_bgr.shape[:2]
        with self._lock:
            self._latest_bgr = frame_bgr
            self._pose = CameraPose(
                cam_id=self.cam_id,
                kind="drone",
                enu_m=enu_m,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                width_px=w,
                height_px=h,
            )
            self._laser_points = list(laser_points or [])
            self._seq += 1

    def set_look_target(self, target_enu: Tuple[float, float, float]) -> None:
        """Nimmt ein reines Blickziel (für Gimbal/Operator-Vorschlag) entgegen — kein Flugbefehl."""
        with self._lock:
            self._look_target_enu = target_enu

    def get_look_target(self) -> Optional[Tuple[float, float, float]]:
        with self._lock:
            return self._look_target_enu

    def read_frame(self) -> Optional[SensorFrame]:
        with self._lock:
            if self._latest_bgr is None:
                return None
            return SensorFrame(
                cam_id=self.cam_id,
                pose=self._pose,
                frame_bgr=self._latest_bgr,
                ts_wall=time.time(),
                ts_mono=time.monotonic(),
                laser_points=list(self._laser_points),
                frame_seq=self._seq,
            )
