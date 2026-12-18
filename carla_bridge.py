#!/usr/bin/env python3
"""
CARLA 0.9.16 Live-Brücke (`carla_bridge.py`) — 100 % Mavic-Pro Sim-to-Real-Parität
==================================================================================
Drop-in-kompatible Alternative zu `airsim_bridge.py` für realistische Unreal-Engine-Städte
(`Town10HD`, `Town03`, `Town05`) mit 80–120 echten animierten Fußgängern & KI-Verkehr:
- **100 % rein 2D-RGB-Kamera (`sensor.camera.rgb`, 1280×720, 78.8° Mavic-Pro-FOV) — KEIN LiDAR!**
- Identische Schnittstelle zu `AirSimBridge` (`get_latest_frame`, `get_telemetry`, `takeoff`,
  `land`, `hover`, `turn_by`, `set_altitude`, `move_forward`, `move_velocity_body_step`,
  `set_gimbal`, `reset_sim`, `is_connected`, `get_ground_truth_pose`).
- Exaktes Koordinaten-Mapping CARLA `(x, y, z, yaw)` -> ENU `(E = y - y0, N = x - x0, U = z - z0,
  heading = yaw % 360°)` ohne Vorzeichenbruch; negativer Pitch = Blick nach unten.
"""

from __future__ import annotations

import logging
import math
import os
import random
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

try:
    import carla  # type: ignore

    HAS_CARLA = True
except Exception:
    carla = None  # type: ignore
    HAS_CARLA = False

logger = logging.getLogger("carla_bridge")

DEFAULT_HOME_LAT = 51.050409  # Dresden Altmarkt Geo-Anker (falls CARLA-Map keine GeoRef liefert)
DEFAULT_HOME_LON = 13.737262


class CarlaBridge:
    """
    Thread-sichere 2D-RGB-Drohnen-Brücke für CARLA 0.9.16 (Unreal Engine 4.26).
    Spawnt ausschließlich eine fliegende `sensor.camera.rgb` (KEIN LiDAR, KEIN GT-Depth im Live-Flug!).
    """

    MAX_SIM_ALT_M = 65.0
    FOV_H_DEG = 78.8
    IMG_W = 1280
    IMG_H = 720

    def __init__(self, host: str = "127.0.0.1", port: int = 2000) -> None:
        self.host = str(os.getenv("CARLA_HOST", host))
        self.port = int(os.getenv("CARLA_PORT", str(port)))
        self.lock = threading.RLock()
        self.running = False
        self.connected = False

        self.latest_frame: Optional[np.ndarray] = None
        self.last_frame_time: float = 0.0

        # Drohnenzustand in CARLA-Weltkoordinaten (x=Nord, y=Ost, z=Hoch)
        self._home_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._drone_x: float = 0.0
        self._drone_y: float = 0.0
        self._drone_z: float = 22.0
        self.gimbal_pitch_deg: float = -42.0
        self.target_alt_m: float = 22.0
        self.alt_m: float = 22.0
        self.yaw_deg: float = 0.0
        self.lat: float = DEFAULT_HOME_LAT
        self.lon: float = DEFAULT_HOME_LON
        self.armed: bool = True

        self.collided: bool = False
        self.collision_object: str = ""
        self.collision_count: int = 0
        self.sim_level: str = "CARLA_Town10HD"
        self.sim_realism: bool = os.getenv("SIM_REALISM", "1").strip().lower() not in ("0", "false", "no", "off")
        self._rng = random.Random(2026)
        self.battery_pct: float = 100.0
        self.wind_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_bat_ts: float = time.monotonic()

        self._gt_enu: Tuple[float, float, float] = (0.0, 0.0, 22.0)
        self._gt_yaw_deg: float = 0.0

        # Sim-to-Real Parität: nur reale Mavic-Sensoren (Downward-Ultrasonic <= 8 m, kein LiDAR!)
        self.front_stereo_m: Optional[float] = None
        self.downward_ultrasonic_m: Optional[float] = None
        self.front_dist_m: Optional[float] = None
        self.live_use_gt_depth: bool = False

        self._client: Any = None
        self._world: Any = None
        self._cam_actor: Any = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self.running or not HAS_CARLA:
            return
        self.running = True
        self._thread = threading.Thread(target=self._connect_and_maintain_loop, name="CarlaBridgeLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        with self.lock:
            cam = self._cam_actor
            self._cam_actor = None
            self.connected = False
        if cam is not None:
            try:
                cam.stop()
                cam.destroy()
            except Exception:
                pass

    def _on_rgb_image(self, image: Any) -> None:
        """CARLA RGB-Callback (1280×720 BGRA -> OpenCV BGR, 100 % rein 2D-RGB!)."""
        try:
            arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
            bgr = arr[:, :, :3].copy()
            now_m = time.monotonic()
            with self.lock:
                self.latest_frame = bgr
                self.last_frame_time = now_m
                self.connected = True
        except Exception:
            pass

    def _update_geo_and_telemetry_locked(self) -> None:
        hx, hy, hz = self._home_xyz
        e_m = self._drone_y - hy
        n_m = self._drone_x - hx
        u_m = max(0.0, self._drone_z - hz)
        self._gt_enu = (round(e_m, 2), round(n_m, 2), round(u_m, 2))
        self._gt_yaw_deg = round(self.yaw_deg % 360.0, 1)

        noise_alt = self._rng.gauss(0.0, 0.12) if self.sim_realism else 0.0
        self.alt_m = round(max(0.0, u_m + noise_alt), 2)
        self.downward_ultrasonic_m = round(u_m, 2) if u_m <= 7.8 else None

        # WGS84 GPS aus ENU um den Home-Anker
        cos_lat = max(0.1, math.cos(math.radians(DEFAULT_HOME_LAT)))
        self.lat = round(DEFAULT_HOME_LAT + (n_m / 110540.0), 7)
        self.lon = round(DEFAULT_HOME_LON + (e_m / (111320.0 * cos_lat)), 7)

        # Realistische Akku-Entladung (~3 %/Min im Schwebeflug)
        now_m = time.monotonic()
        dt = max(0.0, min(2.0, now_m - self._last_bat_ts))
        self._last_bat_ts = now_m
        if self.armed and self.sim_realism:
            self.battery_pct = max(5.0, self.battery_pct - dt * 0.045)

    def _apply_camera_transform_locked(self) -> None:
        if self._cam_actor is None or not HAS_CARLA:
            return
        try:
            tf = carla.Transform(
                carla.Location(x=float(self._drone_x), y=float(self._drone_y), z=float(self._drone_z)),
                carla.Rotation(
                    pitch=float(max(-89.0, min(15.0, self.gimbal_pitch_deg))),
                    yaw=float(self.yaw_deg % 360.0),
                    roll=0.0,
                ),
            )
            self._cam_actor.set_transform(tf)
        except Exception:
            pass

    def _connect_and_maintain_loop(self) -> None:
        while self.running:
            try:
                if self._client is None:
                    cli = carla.Client(self.host, self.port)
                    cli.set_timeout(5.0)
                    world = cli.get_world()
                    m = world.get_map()
                    map_name = m.name.split("/")[-1] if m else "Town10HD"

                    # Start-Overwatch über dem zentralen Stadtplatz / Kreuzungsbereich finden
                    sps = m.get_spawn_points() if m else []
                    if sps:
                        xs = [sp.location.x for sp in sps]
                        ys = [sp.location.y for sp in sps]
                        zs = [sp.location.z for sp in sps]
                        cx = float(np.median(xs))
                        cy = float(np.median(ys))
                        cz = float(np.median(zs))
                    else:
                        cx, cy, cz = 0.0, 0.0, 0.0

                    bp_lib = world.get_blueprint_library()
                    cam_bp = bp_lib.find("sensor.camera.rgb")
                    cam_bp.set_attribute("image_size_x", str(self.IMG_W))
                    cam_bp.set_attribute("image_size_y", str(self.IMG_H))
                    cam_bp.set_attribute("fov", str(self.FOV_H_DEG))
                    cam_bp.set_attribute("sensor_tick", "0.05")  # 20 Hz 2D-RGB-Stream

                    init_tf = carla.Transform(
                        carla.Location(x=cx - 14.0, y=cy - 10.0, z=cz + 22.0),
                        carla.Rotation(pitch=-42.0, yaw=35.0, roll=0.0),
                    )
                    cam_actor = world.spawn_actor(cam_bp, init_tf)
                    cam_actor.listen(self._on_rgb_image)

                    with self.lock:
                        self._client = cli
                        self._world = world
                        self._cam_actor = cam_actor
                        self._home_xyz = (cx - 14.0, cy - 10.0, cz)
                        self._drone_x = cx - 14.0
                        self._drone_y = cy - 10.0
                        self._drone_z = cz + 22.0
                        self.target_alt_m = 22.0
                        self.yaw_deg = 35.0
                        self.gimbal_pitch_deg = -42.0
                        self.sim_level = f"CARLA_{map_name}"
                        self.connected = True
                        self._update_geo_and_telemetry_locked()
                    logger.info("CarlaBridge verbunden (%s:%d, Map: %s, 2D-RGB 1280×720 @ 78.8°)", self.host, self.port, map_name)

                with self.lock:
                    if self.last_frame_time > 0 and (time.monotonic() - self.last_frame_time) > 4.0:
                        self.connected = False
                    self._update_geo_and_telemetry_locked()
                time.sleep(0.1)
            except Exception as exc:
                with self.lock:
                    self.connected = False
                    self._client = None
                    self._world = None
                    if self._cam_actor is not None:
                        try:
                            self._cam_actor.stop()
                            self._cam_actor.destroy()
                        except Exception:
                            pass
                        self._cam_actor = None
                logger.debug("CarlaBridge wartet auf CARLA-Server (%s:%d): %s", self.host, self.port, exc)
                time.sleep(2.0)

    def set_overwatch_pose(
        self,
        carla_x: float,
        carla_y: float,
        alt_above_ground_m: float,
        yaw_deg: float,
        gimbal_pitch_deg: float = -42.0,
        ground_z: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Setzt die CARLA-Drohne direkt auf eine Overwatch-Position über einem Stadtplatz."""
        with self.lock:
            gz = self._home_xyz[2] if ground_z is None else float(ground_z)
            self._home_xyz = (float(carla_x), float(carla_y), gz)
            self._drone_x = float(carla_x)
            self._drone_y = float(carla_y)
            self._drone_z = gz + max(2.0, min(self.MAX_SIM_ALT_M, float(alt_above_ground_m)))
            self.target_alt_m = self._drone_z - gz
            self.yaw_deg = float(yaw_deg) % 360.0
            self.gimbal_pitch_deg = max(-89.0, min(15.0, float(gimbal_pitch_deg)))
            self.armed = True
            self._apply_camera_transform_locked()
            self._update_geo_and_telemetry_locked()
            return {"ok": True, "alt_m": self.alt_m, "yaw_deg": self.yaw_deg, "gimbal_pitch_deg": self.gimbal_pitch_deg}

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self.lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def is_connected(self) -> bool:
        with self.lock:
            return bool(self.connected and self.latest_frame is not None and (time.monotonic() - self.last_frame_time) < 4.0)

    def get_ground_truth_pose(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "enu_m": list(self._gt_enu),
                "yaw_deg": self._gt_yaw_deg,
                "carla_xyz": [round(self._drone_x, 2), round(self._drone_y, 2), round(self._drone_z, 2)],
                "home_xyz": list(self._home_xyz),
            }

    def set_realism_config(
        self,
        sim_realism: Optional[bool] = None,
        wind_vec: Optional[Tuple[float, float, float]] = None,
        battery_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if sim_realism is not None:
                self.sim_realism = bool(sim_realism)
            if wind_vec is not None:
                self.wind_vec = (float(wind_vec[0]), float(wind_vec[1]), float(wind_vec[2]))
            if battery_pct is not None:
                self.battery_pct = max(0.0, min(100.0, float(battery_pct)))
            return {"ok": True, "sim_realism": self.sim_realism, "battery_pct": self.battery_pct}

    def get_telemetry(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "connected": self.is_connected(),
                "alt_m": self.alt_m,
                "yaw_deg": round(self.yaw_deg % 360.0, 1),
                "lat": self.lat,
                "lon": self.lon,
                "gimbal_pitch_deg": self.gimbal_pitch_deg,
                "armed": self.armed,
                "battery_pct": round(self.battery_pct, 1) if self.sim_realism else 100.0,
                "sim_realism": self.sim_realism,
                "wind_mps": round(math.hypot(self.wind_vec[0], self.wind_vec[1]), 2),
                "collided": self.collided,
                "collision_object": self.collision_object,
                "collision_count": self.collision_count,
                "sim_level": self.sim_level,
                "front_stereo_m": self.front_stereo_m,
                "downward_ultrasonic_m": self.downward_ultrasonic_m,
                "front_dist_m": self.front_dist_m,
            }

    def move_velocity_body_step(
        self,
        vx_fwd: float,
        vy_right: float,
        vz_down: float = 0.0,
        yaw_rate_dps: float = 0.0,
        dt: float = 0.05,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        dt = max(0.01, min(0.5, float(dt)))
        with self.lock:
            rad = math.radians(self.yaw_deg)
            dx = (vx_fwd * math.cos(rad) - vy_right * math.sin(rad)) * dt
            dy = (vx_fwd * math.sin(rad) + vy_right * math.cos(rad)) * dt
            dz = -float(vz_down) * dt
            gz = self._home_xyz[2]
            self._drone_x += dx
            self._drone_y += dy
            self._drone_z = max(gz + 0.5, min(gz + self.MAX_SIM_ALT_M, self._drone_z + dz))
            self.yaw_deg = (self.yaw_deg + float(yaw_rate_dps) * dt) % 360.0
            self.target_alt_m = self._drone_z - gz
            self._apply_camera_transform_locked()
            self._update_geo_and_telemetry_locked()
            return {"ok": True}

    def sync_target_alt_to_current(self) -> Optional[float]:
        with self.lock:
            self.target_alt_m = max(0.5, self._drone_z - self._home_xyz[2])
            return self.target_alt_m

    def set_gimbal(self, pitch_deg: float, smooth: bool = True) -> Dict[str, Any]:
        with self.lock:
            self.gimbal_pitch_deg = round(max(-89.0, min(15.0, float(pitch_deg))), 1)
            self._apply_camera_transform_locked()
            return {"ok": True, "gimbal_pitch_deg": self.gimbal_pitch_deg}

    def takeoff(self, altitude_m: float = 15.0, max_vert_mps: float = 2.0) -> Dict[str, Any]:
        with self.lock:
            self.armed = True
        return self.set_altitude(altitude_m, max_vert_mps=max_vert_mps)

    def land(self) -> Dict[str, Any]:
        res = self.set_altitude(0.6, max_vert_mps=2.5)
        with self.lock:
            self.armed = False
        return res

    def hover(self) -> Dict[str, Any]:
        with self.lock:
            self._apply_camera_transform_locked()
            return {"ok": True, "message": "CARLA Drohne im Schwebeflug."}

    def turn_by(self, degrees: float, yaw_rate_dps: float = 30.0) -> Dict[str, Any]:
        steps = max(4, int(abs(degrees) / max(3.0, abs(yaw_rate_dps) * 0.05)))
        step_deg = float(degrees) / steps
        for _ in range(steps):
            with self.lock:
                self.yaw_deg = (self.yaw_deg + step_deg) % 360.0
                self._apply_camera_transform_locked()
                self._update_geo_and_telemetry_locked()
            time.sleep(0.04)
        return {"ok": True, "yaw_deg": round(self.yaw_deg, 1)}

    def set_altitude(
        self,
        altitude_m: float,
        max_vert_mps: float = 2.0,
        max_alt_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        cap = self.MAX_SIM_ALT_M if max_alt_m is None else min(self.MAX_SIM_ALT_M, float(max_alt_m))
        tgt = max(0.5, min(cap, float(altitude_m)))
        with self.lock:
            gz = self._home_xyz[2]
            cur = self._drone_z - gz
        steps = max(4, int(abs(tgt - cur) / max(0.15, max_vert_mps * 0.05)))
        for i in range(1, steps + 1):
            with self.lock:
                self._drone_z = gz + cur + (tgt - cur) * (i / steps)
                self.target_alt_m = self._drone_z - gz
                self._apply_camera_transform_locked()
                self._update_geo_and_telemetry_locked()
            time.sleep(0.04)
        return {"ok": True, "alt_m": self.alt_m}

    def move_forward(self, meters: float) -> Dict[str, Any]:
        dist = max(-30.0, min(30.0, float(meters)))
        steps = max(4, int(abs(dist) / 0.25))
        step_m = dist / steps
        for _ in range(steps):
            self.move_velocity_body_step(step_m / 0.05, 0.0, 0.0, 0.0, dt=0.05)
            time.sleep(0.04)
        return {"ok": True, "flown_m": round(dist, 2)}

    def reset_sim(self) -> Dict[str, Any]:
        with self.lock:
            hx, hy, hz = self._home_xyz
            self._drone_x, self._drone_y, self._drone_z = hx, hy, hz + 22.0
            self.target_alt_m = 22.0
            self.gimbal_pitch_deg = -42.0
            self.battery_pct = 100.0
            self.collided = False
            self._apply_camera_transform_locked()
            self._update_geo_and_telemetry_locked()
            return {"ok": True, "message": "CARLA Drohne zurückgesetzt."}
