"""
Augustus Aerial — Prio 1: Multi-Kamera RTSP/ONVIF Hub, Kalibrierung & Sichtbarkeitskarten
=========================================================================================
Verwaltet mehrere feste 4K-Kameras, 4K-PTZ-Kameras und optional Drohnen-Sensoren als
gleichwertige Eingänge für die gemeinsame 3D-JSON-Weltkarte (`unified_map_3d.py`).

Features:
- Parallele RTSP-Stream-Threads (OpenCV, optional, automatischer Reconnect, NTP/UTC-Zeitstempel)
- Kamerapose in ENU-Metern [east, north, alt_agl], Blickwinkel (yaw, pitch), HFOV & Zoomtabelle
- Exakte Boden-Sichtbarkeits-Polygone (`compute_footprint_poly`) & Messqualitäts-Gewicht pro Punkt
  (steilerer Winkel & kürzere Distanz = höheres Gewicht bei Multi-Kamera-Fusion ohne Doppelzählung)
- Vorkonfiguriertes 3-Kamera-Weihnachtsmarkt-Standardlayout (2× Fest-4K an Engstellen + 1× 4K-PTZ)
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from situation_map import point_in_poly_2d, project_image_point_to_ground_enu, utc_iso


@dataclass
class CameraConfig:
    cam_id: str
    name: str
    kind: str = "fixed_4k"  # "fixed_4k" | "ptz_4k" | "drone"
    pose_enu_m: Tuple[float, float, float] = (0.0, 0.0, 12.0)  # (east, north, height_agl)
    yaw_deg: float = 0.0  # 0=North, 90=East, 180=South, 270=West
    pitch_deg: float = -35.0  # negative = downward
    fov_h_deg: float = 70.0
    aspect_wh: float = 16.0 / 9.0
    max_range_m: float = 65.0
    rtsp_url: str = ""
    onvif_host: str = ""
    zoom_x: float = 1.0
    min_zoom_x: float = 1.0
    max_zoom_x: float = 16.0
    # Zoom-Kalibrierungstabelle: zoom_x -> effektiver horizontaler Bildwinkel (Grad)
    zoom_table: Dict[str, float] = field(
        default_factory=lambda: {
            "1.0": 72.0,
            "2.0": 38.0,
            "4.0": 19.5,
            "8.0": 9.8,
            "12.0": 6.6,
            "16.0": 5.0,
        }
    )
    enabled: bool = True

    def effective_fov_h(self) -> float:
        """Interpoliert den effektiven HFOV anhand der Zoomtabelle."""
        z = max(self.min_zoom_x, min(self.max_zoom_x, float(self.zoom_x)))
        if not self.zoom_table or self.kind != "ptz_4k":
            return float(self.fov_h_deg)
        pts = sorted((float(k), float(v)) for k, v in self.zoom_table.items())
        if z <= pts[0][0]:
            return pts[0][1]
        if z >= pts[-1][0]:
            return pts[-1][1]
        for i in range(len(pts) - 1):
            z0, f0 = pts[i]
            z1, f1 = pts[i + 1]
            if z0 <= z <= z1:
                t = (z - z0) / max(1e-6, z1 - z0)
                return round(f0 + t * (f1 - f0), 2)
        return float(self.fov_h_deg)

    def head_range_4k_m(self, min_head_px: float = 12.0, head_m: float = 0.22) -> float:
        """Theoretische Reichweite (m) fuer >= min_head_px pro Kopf bei 4K (3840 px Breite)."""
        hfov = math.radians(max(3.0, self.effective_fov_h()))
        px_per_rad = 3840.0 / hfov
        return round((head_m * px_per_rad) / max(1.0, min_head_px), 1)

    def compute_footprint_poly(self) -> List[Tuple[float, float]]:
        """Projiziert die 4 Bildecken auf die Bodenebene z=0 (geclippt auf max_range_m)."""
        ce, cn, cz = self.pose_enu_m
        hfov = self.effective_fov_h()
        corners_uv = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.08), (0.0, 0.08)]
        poly: List[Tuple[float, float]] = []
        for u, v in corners_uv:
            pt = project_image_point_to_ground_enu(
                u_norm=u,
                v_norm=v,
                drone_enu=(ce, cn, max(2.0, cz)),
                heading_deg=self.yaw_deg,
                gimbal_pitch_deg=min(-8.0, self.pitch_deg),
                fov_h_deg=hfov,
                aspect_wh=self.aspect_wh,
                target_z_m=0.0,
            )
            if pt is None:
                # Strahl ueber Horizont -> entlang Yaw + seitlichem Versatz bis max_range_m projizieren
                az = math.radians(self.yaw_deg + (u - 0.5) * hfov)
                pt = (ce + math.sin(az) * self.max_range_m, cn + math.cos(az) * self.max_range_m)
            else:
                de, dn = pt[0] - ce, pt[1] - cn
                dist = math.hypot(de, dn)
                if dist > self.max_range_m and dist > 1e-3:
                    scale = self.max_range_m / dist
                    pt = (ce + de * scale, cn + dn * scale)
            poly.append((round(pt[0], 2), round(pt[1], 2)))
        return poly

    def observation_quality(self, e_m: float, n_m: float) -> float:
        """
        Bewertet die Messqualitaet (0.0..1.0) dieser Kamera fuer Bodenpunkt (e_m, n_m).
        0.0 wenn ausserhalb Sichtfeld/Reichweite; hoeher bei steilem Blickwinkel & geringer Distanz.
        """
        if not self.enabled:
            return 0.0
        ce, cn, cz = self.pose_enu_m
        de, dn = float(e_m) - ce, float(n_m) - cn
        horiz = math.hypot(de, dn)
        if horiz > self.max_range_m:
            return 0.0
        poly = self.compute_footprint_poly()
        if not point_in_poly_2d(e_m, n_m, poly):
            return 0.0
        # Steilheitsfaktor: sin(elevation) = cz / slant_dist
        slant = math.hypot(horiz, max(1.0, cz))
        steep_score = min(1.0, (cz / max(1.0, slant)) / 0.55)
        dist_score = max(0.15, 1.0 - (horiz / max(1.0, self.max_range_m)) * 0.75)
        zoom_bonus = min(1.25, 0.9 + 0.1 * math.sqrt(max(1.0, self.zoom_x)))
        return round(min(1.0, steep_score * dist_score * zoom_bonus), 3)

    def to_compact_array(self, target_enu: Optional[Tuple[float, float]] = None) -> List[Any]:
        """Ultrakompaktes Format fuer 3D-JSON-Karte: [id, kind, e, n, z, yaw, pitch, fov, zoom, te, tn]."""
        te = round(target_enu[0], 1) if target_enu else None
        tn = round(target_enu[1], 1) if target_enu else None
        return [
            self.cam_id,
            self.kind,
            round(self.pose_enu_m[0], 2),
            round(self.pose_enu_m[1], 2),
            round(self.pose_enu_m[2], 2),
            round(self.yaw_deg, 1),
            round(self.pitch_deg, 1),
            round(self.effective_fov_h(), 1),
            round(self.zoom_x, 2),
            te,
            tn,
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cam_id": self.cam_id,
            "name": self.name,
            "kind": self.kind,
            "pose_enu_m": [round(v, 2) for v in self.pose_enu_m],
            "yaw_deg": round(self.yaw_deg, 1),
            "pitch_deg": round(self.pitch_deg, 1),
            "fov_h_deg": round(self.effective_fov_h(), 1),
            "zoom_x": round(self.zoom_x, 2),
            "max_range_m": self.max_range_m,
            "head_range_4k_m": self.head_range_4k_m(),
            "rtsp_url": self.rtsp_url,
            "onvif_host": self.onvif_host,
            "enabled": self.enabled,
            "footprint_enu": self.compute_footprint_poly(),
        }


class RTSPStreamWorker:
    """Leichtgewichtiger Hintergrund-Thread fuer einen echten RTSP-Kamera-Stream (mit Reconnect)."""

    def __init__(self, cam: CameraConfig) -> None:
        self.cam = cam
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.connected: bool = False
        self.fps: float = 0.0
        self.last_frame_ts: float = 0.0
        self.last_error: str = ""
        self._latest_frame: Any = None

    def start(self) -> None:
        if not self.cam.rtsp_url or (self._thread and self._thread.is_alive()):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"rtsp-{self.cam.cam_id}")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def get_latest_frame(self) -> Tuple[Any, float]:
        with self._lock:
            return self._latest_frame, self.last_frame_ts

    def _run(self) -> None:
        import cv2

        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.cam.rtsp_url)
            if not cap.isOpened():
                self.connected = False
                self.last_error = "RTSP Verbindung fehlgeschlagen"
                self._stop.wait(3.0)
                continue
            self.connected = True
            self.last_error = ""
            frames = 0
            t0 = time.monotonic()
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.connected = False
                    self.last_error = "RTSP Stream unterbrochen"
                    break
                now = time.time()
                with self._lock:
                    self._latest_frame = frame
                    self.last_frame_ts = now
                frames += 1
                dt = time.monotonic() - t0
                if dt >= 2.0:
                    self.fps = round(frames / dt, 1)
                    frames = 0
                    t0 = time.monotonic()
            cap.release()
            self._stop.wait(2.0)


class MultiCameraHub:
    """Zentrale Verwaltung aller Fest-, PTZ- und Drohnenkameras inkl. Sichtbarkeits- & Zeit-Sync."""

    def __init__(self, load_default_market_setup: bool = True) -> None:
        self._lock = threading.Lock()
        self._cameras: Dict[str, CameraConfig] = {}
        self._workers: Dict[str, RTSPStreamWorker] = {}
        self._ptz_targets: Dict[str, Tuple[float, float]] = {}
        if load_default_market_setup:
            self.load_default_christmas_market_cameras()

    def load_default_christmas_market_cameras(self) -> None:
        """
        Standard-Pilot-Konfiguration (Konzept 7.1):
        - cam_east : Feste 4K-Mastkamera (12 m) ueber Ost-Engstelle & Hauptgasse
        - cam_west : Feste 4K-Mastkamera (12 m) ueber West-Zufahrt & Ausgang
        - cam_ptz1 : Aktive 4K-PTZ-Kamera (16 m) zentral fuer Detail-/Pose-Verifikation
        """
        defaults = [
            CameraConfig(
                cam_id="cam_east",
                name="Mast Ost (4K Fest)",
                kind="fixed_4k",
                pose_enu_m=(24.0, -14.0, 12.0),
                yaw_deg=315.0,
                pitch_deg=-30.0,
                fov_h_deg=68.0,
                max_range_m=58.0,
            ),
            CameraConfig(
                cam_id="cam_west",
                name="Mast West (4K Fest)",
                kind="fixed_4k",
                pose_enu_m=(-24.0, -12.0, 12.0),
                yaw_deg=48.0,
                pitch_deg=-30.0,
                fov_h_deg=68.0,
                max_range_m=58.0,
            ),
            CameraConfig(
                cam_id="cam_ptz1",
                name="PTZ Overwatch (4K 16x)",
                kind="ptz_4k",
                pose_enu_m=(0.0, 26.0, 16.0),
                yaw_deg=180.0,
                pitch_deg=-34.0,
                fov_h_deg=72.0,
                zoom_x=2.0,
                max_range_m=75.0,
            ),
        ]
        with self._lock:
            for c in defaults:
                self._cameras[c.cam_id] = c

    def upsert_camera(self, cfg: CameraConfig, start_rtsp: bool = False) -> Dict[str, Any]:
        with self._lock:
            old_w = self._workers.pop(cfg.cam_id, None)
            if old_w:
                old_w.stop()
            self._cameras[cfg.cam_id] = cfg
            if start_rtsp and cfg.rtsp_url:
                w = RTSPStreamWorker(cfg)
                self._workers[cfg.cam_id] = w
                w.start()
        return cfg.to_dict()

    def remove_camera(self, cam_id: str) -> bool:
        with self._lock:
            w = self._workers.pop(cam_id, None)
            if w:
                w.stop()
            self._ptz_targets.pop(cam_id, None)
            return self._cameras.pop(cam_id, None) is not None

    def get_camera(self, cam_id: str) -> Optional[CameraConfig]:
        with self._lock:
            return self._cameras.get(cam_id)

    def list_cameras(self) -> List[CameraConfig]:
        with self._lock:
            return list(self._cameras.values())

    def update_drone_sensor(
        self,
        pose_enu_m: Tuple[float, float, float],
        yaw_deg: float,
        pitch_deg: float,
        enabled: bool = True,
    ) -> None:
        """Synchronisiert die Live-Drohne als dynamischen Sensor in den Multi-Kamera-Hub."""
        with self._lock:
            cam = self._cameras.get("drone_1")
            if cam is None:
                cam = CameraConfig(
                    cam_id="drone_1",
                    name="Mavic Pro (Live)",
                    kind="drone",
                    pose_enu_m=pose_enu_m,
                    yaw_deg=yaw_deg,
                    pitch_deg=pitch_deg,
                    fov_h_deg=78.8,
                    max_range_m=90.0,
                    enabled=enabled,
                )
                self._cameras["drone_1"] = cam
            else:
                cam.pose_enu_m = pose_enu_m
                cam.yaw_deg = float(yaw_deg)
                cam.pitch_deg = float(pitch_deg)
                cam.enabled = enabled

    def set_ptz_pose(
        self,
        cam_id: str,
        yaw_deg: float,
        pitch_deg: float,
        zoom_x: float,
        target_enu: Optional[Tuple[float, float]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            cam = self._cameras.get(cam_id)
            if cam is None:
                return None
            cam.yaw_deg = float(yaw_deg) % 360.0
            cam.pitch_deg = max(-89.0, min(-5.0, float(pitch_deg)))
            cam.zoom_x = max(cam.min_zoom_x, min(cam.max_zoom_x, float(zoom_x)))
            if target_enu is not None:
                self._ptz_targets[cam_id] = (float(target_enu[0]), float(target_enu[1]))
            return cam.to_dict()

    def get_ptz_target(self, cam_id: str) -> Optional[Tuple[float, float]]:
        with self._lock:
            return self._ptz_targets.get(cam_id)

    def visibility_for_point(self, e_m: float, n_m: float) -> Dict[str, float]:
        """Liefert {cam_id: quality_0_1} aller Kameras, die Bodenpunkt (e_m, n_m) aktuell sehen."""
        out: Dict[str, float] = {}
        for cam in self.list_cameras():
            q = cam.observation_quality(e_m, n_m)
            if q > 0.0:
                out[cam.cam_id] = q
        return out

    def get_status(self) -> Dict[str, Any]:
        cams_out = []
        with self._lock:
            for cid, cam in self._cameras.items():
                d = cam.to_dict()
                w = self._workers.get(cid)
                d["rtsp_connected"] = bool(w.connected) if w else False
                d["rtsp_fps"] = float(w.fps) if w else 0.0
                d["last_frame_age_s"] = round(time.time() - w.last_frame_ts, 2) if (w and w.last_frame_ts > 0) else None
                d["ptz_target_enu"] = list(self._ptz_targets[cid]) if cid in self._ptz_targets else None
                cams_out.append(d)
        return {
            "t": utc_iso(),
            "camera_count": len(cams_out),
            "cameras": cams_out,
        }

    def export_compact_list(self) -> List[List[Any]]:
        with self._lock:
            return [
                cam.to_compact_array(self._ptz_targets.get(cid))
                for cid, cam in self._cameras.items()
                if cam.enabled
            ]
