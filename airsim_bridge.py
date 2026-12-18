#!/usr/bin/env python3
"""
Live-Brücke zwischen Microsoft AirSim (AirSimNH) und unserem 4-Schichten Flight Cockpit.
- Streamt echte 3D-Kamerabilder (640x360 RGB, freie Sicht vor der Drohnennase) direkt ins Kamerafeld.
- Führt ALLE 3D-Steuerbefehle (takeoff, land, turn_by, move_forward, set_gimbal, hover)
  über einen dedizierten Single-Thread-RPC-Worker mit eigenem Event-Loop aus (100% thread-safe!).
"""

import asyncio
import logging
import math
import os
import queue
import random
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

try:
    import airsim
except Exception:
    airsim = None  # type: ignore

logger = logging.getLogger(__name__)

VEHICLE_NAME = "MavicSim"
CAMERA_NAME = "front_center"
CAM_POS = (0.55, 0.0, 0.15)  # Frei vor der Drohnennase – kein Rahmen im Bild!


class AirSimBridge:
    """Thread-sichere Live-Anbindung an AirSim (AirSimNH / CityEnviron) für Kamera + echte 3D-Steuerung."""

    MAX_SIM_ALT_M = 55.0  # CityEnviron Hochhäuser bis ~50m + AirSimNH Dachanflüge

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.running = False
        self.connected = False
        self.latest_frame: Optional[np.ndarray] = None
        self.last_frame_time: float = 0.0
        self.gimbal_pitch_deg: float = -10.0
        self.target_alt_m: float = 3.5  # Feste Soll-Flughöhe -> verhindert Aufschaukeln/Steigen bei move_forward!
        self.alt_m: float = 0.0
        self.yaw_deg: float = 0.0
        self.lat: float = 47.641468
        self.lon: float = -122.140165
        self.armed: bool = False
        self.collided: bool = False
        self.collision_object: str = ""
        self.collision_count: int = 0
        self._last_col_ts: int = 0
        self._in_contact: bool = False
        self._last_col_ts_seen_floor: int = 0  # Kollisionen vor diesem Sim-Zeitstempel (z.B. vor Reset) ignorieren
        self._reset_gen: int = 0  # FIX-3: Kamera-Loop verwirft Telemetrie, die vor einem Reset gelesen wurde
        self.sim_level: str = "auto"  # Automatisch erkannt: "AirSimNH" | "CityEnviron"
        # Phase 1.1 Sim-Realismus-Modus (`SIM_REALISM=1` Standard):
        # Echter 20-Hz-Velocity-Pfad (ohne 4.5x-Sprung), GPS/Baro/Yaw-Rauschen, Wind & echte Akku-Entladung!
        self.sim_realism: bool = os.getenv("SIM_REALISM", "1").strip().lower() not in ("0", "false", "no", "off")
        self._rng = random.Random(42)
        self._gps_drift_e: float = 0.0
        self._gps_drift_n: float = 0.0
        self.battery_pct: float = 100.0
        self.wind_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_bat_ts: float = time.monotonic()
        self._last_gt_pos: Optional[Tuple[float, float, float]] = None
        # Ground-Truth NUR für metrics.py (wird NIEMALS in den Flug-Stack zurückgegeben!)
        self._gt_enu: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._gt_yaw_deg: float = 0.0
        # Sim-to-Real Parität: NUR reale Mavic-Pro-Sensoren (KEIN GT DepthPlanar im Live-Flug!)
        self.front_stereo_m: Optional[float] = None      # 0.7..30.0 m (FrontStereoRangefinder)
        self.downward_ultrasonic_m: Optional[float] = None  # 0.1..8.0 m (DownwardUltrasonic)
        self.front_dist_m: Optional[float] = None        # Alias für front_stereo_m
        self.live_use_gt_depth: bool = False             # Strikte Sim-to-Real-Parität: GT Depth im Live-Flug AUS
        self._cam_client: Any = None
        self._ctrl_api_enabled: bool = False
        self._cam_thread: Optional[threading.Thread] = None
        self._ctrl_thread: Optional[threading.Thread] = None
        # Jeder Queue-Eintrag trägt eine Deadline -> veraltete 20-Hz-Takte werden sofort verworfen (HN5)!
        self._cmd_q: "queue.Queue[Tuple[float, Callable[[Any], Dict[str, Any]], queue.Queue]]" = queue.Queue()

    @staticmethod
    def _detect_sim_level(client: Any) -> str:
        try:
            objs = client.simListSceneObjects(".*") or []
            sample = " ".join(objs[:600]).lower()
            if any(k in sample for k in ("skyscraper", "city", "streetlamp", "highrise", "downtown", "officebuilding", "bldg", "building_")):
                return "CityEnviron"
            if any(k in sample for k in ("house_", "fence_", "hedge", "birch", "fir_")):
                return "AirSimNH"
            return "CityEnviron" if len(objs) > 900 else "AirSimNH"
        except Exception:
            return "auto"

    def start(self) -> None:
        if self.running or airsim is None:
            return
        self.running = True
        self._cam_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._cam_thread.start()
        self._ctrl_thread = threading.Thread(target=self._ctrl_loop, daemon=True)
        self._ctrl_thread.start()

    def stop(self) -> None:
        self.running = False

    def _apply_gimbal_on_client(self, client: Any, pitch_deg: float) -> None:
        pose = airsim.Pose(
            airsim.Vector3r(*CAM_POS),
            airsim.to_quaternion(math.radians(pitch_deg), 0.0, 0.0),
        )
        client.simSetCameraPose(CAMERA_NAME, pose, vehicle_name=VEHICLE_NAME)

    def _camera_loop(self) -> None:
        asyncio.set_event_loop(asyncio.new_event_loop())
        cam_err_streak = 0
        while self.running:
            try:
                with self.lock:
                    gen0 = self._reset_gen
                if self._cam_client is None:
                    c = airsim.MultirotorClient()
                    c.confirmConnection()
                    self._apply_gimbal_on_client(c, self.gimbal_pitch_deg)
                    detected_lvl = self._detect_sim_level(c)
                    self._cam_client = c
                    with self.lock:
                        self.connected = True
                        self.sim_level = detected_lvl
                    logger.info("AirSimBridge: Live-Kamera mit %s verbunden!", detected_lvl)

                # Strikte Sim-to-Real-Parität: Im Live-Flug wird NUR der RGB-Videostream abgerufen
                # (KEIN DepthPlanar / KEIN Segmentation GT — exakt wie über RosettaDrone!).
                responses = self._cam_client.simGetImages(
                    [
                        airsim.ImageRequest(CAMERA_NAME, airsim.ImageType.Scene, False, False),
                    ],
                    vehicle_name=VEHICLE_NAME,
                )
                if responses and responses[0].width > 0:
                    r0 = responses[0]
                    frame = (
                        np.frombuffer(r0.image_data_uint8, dtype=np.uint8)
                        .reshape(r0.height, r0.width, 3)
                        .copy()
                    )

                    # Reale Mavic-Pro-Distanzsensoren (HN4: kein Echo in Reichweite = Maximalreichweite, nur Ausfall = None!)
                    front_stereo: Optional[float] = None
                    down_ultra: Optional[float] = None
                    try:
                        ds_f = self._cam_client.getDistanceSensorData(
                            distance_sensor_name="FrontStereoRangefinder",
                            vehicle_name=VEHICLE_NAME,
                        )
                        if ds_f is not None and ds_f.distance is not None and ds_f.distance >= 0.5:
                            front_stereo = round(min(30.0, float(ds_f.distance)), 2)
                    except Exception as exc:
                        logger.debug("FrontStereoRangefinder Ausfall: %s", exc)
                    try:
                        ds_d = self._cam_client.getDistanceSensorData(
                            distance_sensor_name="DownwardUltrasonic",
                            vehicle_name=VEHICLE_NAME,
                        )
                        if ds_d is not None and ds_d.distance is not None and ds_d.distance >= 0.05:
                            down_ultra = round(min(8.0, float(ds_d.distance)), 2)
                    except Exception as exc:
                        logger.debug("DownwardUltrasonic Ausfall: %s", exc)

                    lat_val = self.lat
                    lon_val = self.lon
                    try:
                        gps = self._cam_client.getGpsData(gps_name="Gps", vehicle_name=VEHICLE_NAME)
                        if gps is not None and gps.gnss is not None:
                            gp = gps.gnss.geo_point
                            if gp.latitude != 0.0 or gp.longitude != 0.0:
                                lat_val = round(float(gp.latitude), 6)
                                lon_val = round(float(gp.longitude), 6)
                    except Exception:
                        pass

                    st = self._cam_client.getMultirotorState(vehicle_name=VEHICLE_NAME)
                    col = self._cam_client.simGetCollisionInfo(vehicle_name=VEHICLE_NAME)
                    pos = st.kinematics_estimated.position
                    _, _, yaw_rad = airsim.to_eularian_angles(st.kinematics_estimated.orientation)
                    raw_alt = max(0.0, -float(pos.z_val))
                    raw_yaw = (math.degrees(yaw_rad) + 360.0) % 360.0
                    # AirSim NED -> ENU Ground-Truth (nur für metrics.py!)
                    gt_e = float(pos.y_val)
                    gt_n = float(pos.x_val)
                    gt_u = raw_alt

                    now_m = time.monotonic()
                    with self.lock:
                        if gen0 != self._reset_gen:
                            # FIX-3: Während dieses Durchlaufs wurde resettet -> veraltete Daten verwerfen.
                            continue
                        self.latest_frame = frame
                        self.last_frame_time = now_m
                        self.connected = True
                        self._gt_enu = (round(gt_e, 3), round(gt_n, 3), round(gt_u, 3))
                        self._gt_yaw_deg = round(raw_yaw, 2)
                        self.armed = (st.landed_state != airsim.LandedState.Landed) and (raw_alt > 0.3)
                        self._apply_realism_locked(lat_val, lon_val, raw_alt, raw_yaw, gt_e, gt_n, gt_u, now_m)
                        # FIX-6: Kontakt = Kollision mit frischem Zeitstempel (<0.3 s Sim-Zeit). Gezählt wird nur der
                        # BEGINN eines Kontakts – vorher zählte jeder Frame im Dauerkontakt als neue Kollision (69x).
                        col_ts = int(col.time_stamp)
                        try:
                            sim_now = int(st.timestamp)
                        except Exception:
                            sim_now = col_ts
                        fresh = bool(col.has_collided) and col_ts > self._last_col_ts_seen_floor and (sim_now - col_ts) < 300_000_000
                        is_col = fresh and self.armed
                        if is_col and not self._in_contact:
                            self.collision_count += 1
                        self._in_contact = is_col
                        if col_ts > self._last_col_ts:
                            self._last_col_ts = col_ts
                        self.collided = is_col
                        self.collision_object = str(col.object_name or "") if is_col else ""
                        self.front_stereo_m = front_stereo
                        self.downward_ultrasonic_m = down_ultra
                        self.front_dist_m = front_stereo
                    cam_err_streak = 0
                time.sleep(0.04)  # ~15-20 FPS Live-Stream
            except Exception as exc:
                cam_err_streak += 1
                logger.warning("AirSimBridge Kamera-Loop Fehler (#%d): %s", cam_err_streak, exc)
                self._cam_client = None
                # Erst nach 3 Fehlern in Folge connected=False setzen (verhindert 1-Frame-Flackern & Fake-[SIM]-Fallbacks!)
                if cam_err_streak >= 3:
                    with self.lock:
                        self.connected = False
                time.sleep(0.35 if cam_err_streak < 3 else 1.2)

    def _apply_realism_locked(
        self, lat_val: float, lon_val: float, raw_alt: float, raw_yaw: float, gt_e: float, gt_n: float, gt_u: float, now_m: float
    ) -> None:
        """HN6: Eigene Realismus-Methode mit eigenem try/warning -> kein stilles connected=False-Flackern!"""
        try:
            if self.sim_realism:
                self._gps_drift_e = max(-3.5, min(3.5, self._gps_drift_e + self._rng.gauss(0.0, 0.04)))
                self._gps_drift_n = max(-3.5, min(3.5, self._gps_drift_n + self._rng.gauss(0.0, 0.04)))
                n_e = self._gps_drift_e + self._rng.gauss(0.0, 0.6)
                n_n = self._gps_drift_n + self._rng.gauss(0.0, 0.6)
                cos_lat = max(0.1, math.cos(math.radians(lat_val)))
                self.lat = round(lat_val + (n_n / 110540.0), 6)
                self.lon = round(lon_val + (n_e / (111320.0 * cos_lat)), 6)
                self.alt_m = round(max(0.0, raw_alt + self._rng.gauss(0.0, 0.15)), 2)
                self.yaw_deg = round((raw_yaw + self._rng.gauss(0.0, 1.0) + 360.0) % 360.0, 1)
                dt_b = max(0.0, min(1.0, now_m - self._last_bat_ts))
                if self.armed:
                    step_m = 0.0
                    if self._last_gt_pos is not None:
                        step_m = math.hypot(gt_e - self._last_gt_pos[0], gt_n - self._last_gt_pos[1])
                    self.battery_pct = max(5.0, self.battery_pct - (dt_b * 0.08 + step_m * 0.03))
                self._last_bat_ts = now_m
                self._last_gt_pos = (gt_e, gt_n, gt_u)
            else:
                self.alt_m = round(raw_alt, 2)
                self.yaw_deg = round(raw_yaw, 1)
                self.lat = lat_val
                self.lon = lon_val
        except Exception as exc:
            logger.warning("AirSimBridge Realismus-Update Fehler: %s", exc)
            self.alt_m = round(raw_alt, 2)
            self.yaw_deg = round(raw_yaw, 1)
            self.lat = lat_val
            self.lon = lon_val

    def _ctrl_loop(self) -> None:
        """Einziger Thread für alle Steuer-RPCs mit Deadline-Prüfung (HN5: abgelaufene 20-Hz-Takte verwerfen!)."""
        asyncio.set_event_loop(asyncio.new_event_loop())
        client: Any = None
        while self.running:
            try:
                deadline, fn, reply_q = self._cmd_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if time.monotonic() > deadline:
                reply_q.put({"ok": False, "expired": True, "error": "AirSim-Befehl abgelaufen (Deadline überschritten)."})
                continue
            try:
                if client is None:
                    client = airsim.MultirotorClient()
                    client.confirmConnection()
                    client.enableApiControl(True, vehicle_name=VEHICLE_NAME)
                    self._ctrl_api_enabled = True
                res = fn(client)
                reply_q.put(res)
            except Exception as exc:
                logger.warning("AirSimBridge Steuer-RPC Fehler: %s", exc)
                client = None
                self._ctrl_api_enabled = False
                reply_q.put({"ok": False, "error": str(exc)})

    def _run_ctrl(self, fn: Callable[[Any], Dict[str, Any]], timeout: float = 12.0) -> Dict[str, Any]:
        if not self.running or airsim is None:
            return {"ok": False, "error": "AirSimBridge nicht aktiv."}
        reply_q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=1)
        deadline = time.monotonic() + max(0.15, float(timeout))
        self._cmd_q.put((deadline, fn, reply_q))
        try:
            return reply_q.get(timeout=timeout)
        except queue.Empty:
            return {"ok": False, "error": "AirSim Steuerbefehl Timeout."}

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self.lock:
            if self.latest_frame is None:
                return None
            if time.monotonic() - self.last_frame_time > 8.0:
                return None
            return self.latest_frame.copy()

    def is_connected(self) -> bool:
        with self.lock:
            return self.connected and (time.monotonic() - self.last_frame_time) < 8.0

    def get_ground_truth_pose(self) -> Dict[str, Any]:
        """NUR für metrics.py zur Auswertung des Positionsfehlers — wird NIEMALS in den Flug-Stack gespeist!"""
        with self.lock:
            return {
                "gt_enu_m": list(self._gt_enu),
                "gt_yaw_deg": self._gt_yaw_deg,
                "collision_count": self.collision_count,
            }

    def set_realism_config(
        self,
        sim_realism: Optional[bool] = None,
        seed: Optional[int] = None,
        wind_mps: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if sim_realism is not None:
                self.sim_realism = bool(sim_realism)
            if seed is not None:
                self._rng = random.Random(int(seed))
                self._gps_drift_e = 0.0
                self._gps_drift_n = 0.0
            if wind_mps is not None:
                self.wind_vec = (float(wind_mps[0]), float(wind_mps[1]), float(wind_mps[2]))
        if wind_mps is not None:
            def _do_wind(c: Any) -> Dict[str, Any]:
                c.simSetWind(airsim.Vector3r(*self.wind_vec))
                return {"ok": True, "wind_mps": list(self.wind_vec)}
            self._run_ctrl(_do_wind, timeout=5.0)
        return {"ok": True, "sim_realism": self.sim_realism, "wind_mps": list(self.wind_vec)}

    def move_velocity_body_step(
        self, vx_fwd: float, vy_right: float, vz_ned: float, yaw_dps: float, duration_s: float = 0.08
    ) -> Dict[str, Any]:
        """Startet einen Body-Frame-Velocity-Flug in AirSim (hält Sollhöhe bei vz==0 über moveByVelocityZBodyFrameAsync!)."""
        def _do(c: Any) -> Dict[str, Any]:
            if not self._ctrl_api_enabled:
                c.enableApiControl(True, vehicle_name=VEHICLE_NAME)
                self._ctrl_api_enabled = True
            ym = airsim.YawMode(is_rate=True, yaw_or_rate=float(yaw_dps))
            dur = max(0.15, float(duration_s))
            if abs(float(vz_ned)) < 0.05:
                with self.lock:
                    fixed_z = -max(1.5, min(self.MAX_SIM_ALT_M, self.target_alt_m))
                c.moveByVelocityZBodyFrameAsync(
                    float(vx_fwd),
                    float(vy_right),
                    fixed_z,
                    dur,
                    yaw_mode=ym,
                    vehicle_name=VEHICLE_NAME,
                )
            else:
                c.moveByVelocityBodyFrameAsync(
                    float(vx_fwd),
                    float(vy_right),
                    float(vz_ned),
                    dur,
                    yaw_mode=ym,
                    vehicle_name=VEHICLE_NAME,
                )
                # AP2: Nach vz != 0 Ist-Höhe nachführen -> kein Höhen-Gummiband beim nächsten Hover!
                try:
                    cur_alt = max(0.2, -c.getMultirotorState(vehicle_name=VEHICLE_NAME).kinematics_estimated.position.z_val)
                    with self.lock:
                        self.target_alt_m = round(min(self.MAX_SIM_ALT_M, cur_alt), 2)
                        self._last_vel_had_vz = True
                except Exception:
                    with self.lock:
                        self._last_vel_had_vz = True
            # WICHTIG: msgpackrpc flusht call_async erst beim nächsten sync-Aufruf oder .join()!
            c.ping()
            return {"ok": True}
        return self._run_ctrl(_do, timeout=1.0)

    def sync_target_alt_to_current(self) -> Optional[float]:
        """AP2: Synchronisiert `target_alt_m` exakt auf die aktuelle Ist-Höhe (verhindert Höhen-Gummiband)."""
        def _do(c: Any) -> Dict[str, Any]:
            cur_alt = max(0.2, -c.getMultirotorState(vehicle_name=VEHICLE_NAME).kinematics_estimated.position.z_val)
            with self.lock:
                self.target_alt_m = round(min(self.MAX_SIM_ALT_M, cur_alt), 2)
                self._last_vel_had_vz = False
            return {"ok": True, "alt_m": self.target_alt_m}
        res = self._run_ctrl(_do, timeout=2.0)
        return float(res["alt_m"]) if isinstance(res, dict) and res.get("ok") else None

    def get_telemetry(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "connected": self.is_connected(),
                "alt_m": self.alt_m,
                "yaw_deg": self.yaw_deg,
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

    def reset_sim(self) -> Dict[str, Any]:
        """Setzt den 3D-Simulator sauber auf die kollisionsfreie Startposition zurück."""
        with self.lock:
            self.target_alt_m = 3.5
            self.gimbal_pitch_deg = -10.0
            self.armed = False
            self.collided = False
            self.collision_object = ""
            self.collision_count = 0
            self.battery_pct = 100.0
            self._gps_drift_e = 0.0
            self._gps_drift_n = 0.0
            self._last_gt_pos = None
            self._last_bat_ts = time.monotonic()

        def _do(c: Any) -> Dict[str, Any]:
            c.reset()
            time.sleep(0.35)
            with self.lock:
                self._reset_gen += 1
                self._last_col_ts = int(c.simGetCollisionInfo(vehicle_name=VEHICLE_NAME).time_stamp)
                self._last_col_ts_seen_floor = self._last_col_ts
                self._in_contact = False
                try:
                    gp = c.getGpsData(gps_name="Gps", vehicle_name=VEHICLE_NAME).gnss.geo_point
                    if gp.latitude != 0.0 or gp.longitude != 0.0:
                        self.lat = round(float(gp.latitude), 6)
                        self.lon = round(float(gp.longitude), 6)
                except Exception:
                    pass
            self._apply_gimbal_on_client(c, -10.0)
            return {
                "ok": True,
                "message": f"[AirSim {self.sim_level}] Simulator sauber auf Startposition zurückgesetzt (kollisionsfrei).",
            }

        return self._run_ctrl(_do, timeout=10.0)

    # --- Echte 3D-Flugbefehle in AirSimNH ---
    def set_gimbal(self, pitch_deg: float, smooth: bool = True) -> Dict[str, Any]:
        target_pitch = max(-90.0, min(15.0, float(pitch_deg)))
        with self.lock:
            start_pitch = float(self.gimbal_pitch_deg)

        def _do(c: Any) -> Dict[str, Any]:
            delta = target_pitch - start_pitch
            if smooth and abs(delta) >= 4.0:
                # Sanfter motorisierter DJI-Gimbal-Schwenk (Cosine Ease-In-Out über 0.25-0.55 s)
                steps = max(6, min(16, int(abs(delta) / 3.5)))
                for si in range(1, steps + 1):
                    frac = 0.5 * (1.0 - math.cos(math.pi * si / steps))
                    p_now = start_pitch + delta * frac
                    self._apply_gimbal_on_client(c, p_now)
                    with self.lock:
                        self.gimbal_pitch_deg = round(p_now, 1)
                    time.sleep(0.032)
            else:
                self._apply_gimbal_on_client(c, target_pitch)
                with self.lock:
                    self.gimbal_pitch_deg = round(target_pitch, 1)
            return {"ok": True, "pitch_deg": target_pitch, "message": f"[AirSim] Gimbal sanft auf {target_pitch:.1f}° geschwenkt."}

        return self._run_ctrl(_do, timeout=5.0)

    def takeoff(self, altitude_m: float = 3.0, max_vert_mps: float = 1.0) -> Dict[str, Any]:
        alt = max(1.5, min(14.0, float(altitude_m)))
        with self.lock:
            self.target_alt_m = alt

        def _do(c: Any) -> Dict[str, Any]:
            st = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
            col = c.simGetCollisionInfo(vehicle_name=VEHICLE_NAME)
            cur_alt = -st.kinematics_estimated.position.z_val
            # Wenn am Boden oder nach Kollision feststeckend -> sauber starten (auf Dach nur abheben ohne Reset!)
            # FIX-6: has_collided bleibt nach JEDER früheren Kollision gesetzt -> nur bei aktuellem Kontakt resetten
            fresh_contact = bool(col.has_collided) and (int(st.timestamp) - int(col.time_stamp)) < 300_000_000
            if cur_alt < 0.6 and fresh_contact:
                c.reset()
                time.sleep(0.25)
            c.enableApiControl(True, vehicle_name=VEHICLE_NAME)
            c.armDisarm(True, vehicle_name=VEHICLE_NAME)
            c.takeoffAsync(timeout_sec=5.0, vehicle_name=VEHICLE_NAME).join()
            # FIX-2: Steigflug mit realer Vertikalgrenze statt moveToZ (ignoriert velocity)
            res = self._climb_loop_on_client(c, alt, max_vert_mps)
            self._apply_gimbal_on_client(c, self.gimbal_pitch_deg)
            if not res.get("ok"):
                return res
            return {"ok": True, "altitude_m": alt, "message": f"[AirSim] 3D-Takeoff auf {alt:.1f} m abgeschlossen."}

        return self._run_ctrl(_do, timeout=min(60.0, alt / max(0.2, float(max_vert_mps)) + 20.0))

    def land(self) -> Dict[str, Any]:
        with self.lock:
            start_alt_est = max(5.0, float(self.alt_m or self.target_alt_m or 10.0))
        ctrl_timeout = max(50.0, min(140.0, start_alt_est / 0.55 + 24.0))

        def _do(c: Any) -> Dict[str, Any]:
            c.enableApiControl(True, vehicle_name=VEHICLE_NAME)
            # AP1: Kontinuierliches Absinken mit strikter Aufsetz-Verifikation (kein Disarm mitten in der Luft!)
            st0 = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
            start_z = max(1.0, -st0.kinematics_estimated.position.z_val)
            base_col_ts = c.simGetCollisionInfo(vehicle_name=VEHICLE_NAME).time_stamp
            t_end = time.monotonic() + max(42.0, start_z / 0.58 + 16.0)
            last_z = None
            still_ticks = 0
            last_cmd_t = 0.0
            cur_vz = 0.0
            ym_zero = airsim.YawMode(is_rate=True, yaw_or_rate=0.0)

            while time.monotonic() < t_end:
                st = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
                col = c.simGetCollisionInfo(vehicle_name=VEHICLE_NAME)
                cur_z = max(0.0, -st.kinematics_estimated.position.z_val)
                with self.lock:
                    u_now = self.downward_ultrasonic_m

                if st.landed_state == airsim.LandedState.Landed:
                    break
                if col.has_collided and col.time_stamp > base_col_ts and (
                    (u_now is not None and u_now < 0.8) or cur_z <= 0.6
                ):
                    break
                if cur_z <= 0.35:
                    break
                # AP1: Pause-Erkennung NUR wenn Ultraschall < 0.6m ODER Landed! (Kein Mid-Air-Disarm bei 24m!)
                if last_z is not None and abs(cur_z - last_z) < 0.03:
                    still_ticks += 1
                    if still_ticks >= 4 and (
                        (u_now is not None and u_now < 0.6)
                        or st.landed_state == airsim.LandedState.Landed
                    ):
                        break
                else:
                    still_ticks = 0
                last_z = cur_z

                # Sanftes Abbremsen im letzten 1.8m-Bodeneffekt vor dem Aufsetzen!
                want_vz = 0.42 if (u_now is not None and u_now < 1.8) or cur_z < 1.8 else 0.95
                now_t = time.monotonic()
                if abs(want_vz - cur_vz) > 0.15 or (now_t - last_cmd_t) > 1.2:
                    c.moveByVelocityAsync(0.0, 0.0, want_vz, 2.2, yaw_mode=ym_zero, vehicle_name=VEHICLE_NAME)
                    c.ping()
                    cur_vz = want_vz
                    last_cmd_t = now_t
                time.sleep(0.16)

            st_touch = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
            touch_alt = max(0.0, -st_touch.kinematics_estimated.position.z_val)
            with self.lock:
                u_end = self.downward_ultrasonic_m

            if touch_alt <= 1.2 and st_touch.landed_state != airsim.LandedState.Landed:
                c.landAsync(timeout_sec=3.0, vehicle_name=VEHICLE_NAME).join()
                st_touch = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
                touch_alt = max(0.0, -st_touch.kinematics_estimated.position.z_val)
                with self.lock:
                    u_end = self.downward_ultrasonic_m

            # AP1: armDisarm(False) STRIKT nur bei Ultraschall < 0.5m ODER Landed (oder Bodennähe <= 0.4m)!
            confirmed = (
                st_touch.landed_state == airsim.LandedState.Landed
                or (u_end is not None and u_end < 0.5)
                or touch_alt <= 0.40
            )
            if not confirmed:
                # Nicht sicher aufgesetzt -> Motoren AN lassen, sicher schweben & Fehler melden!
                with self.lock:
                    self.target_alt_m = round(max(1.0, min(self.MAX_SIM_ALT_M, touch_alt)), 2)
                    fixed_z = -self.target_alt_m
                c.moveByVelocityZBodyFrameAsync(0.0, 0.0, fixed_z, 0.5, yaw_mode=ym_zero, vehicle_name=VEHICLE_NAME)
                c.ping()
                return {
                    "ok": False,
                    "error": f"Landung nicht bestätigt (Höhe {touch_alt:.2f} m, Ultraschall {u_end} m, nicht Landed) – schwebe sicher weiter!",
                }

            if touch_alt > 1.2:
                c.moveByVelocityAsync(0.0, 0.0, 0.0, 0.3, yaw_mode=ym_zero, vehicle_name=VEHICLE_NAME)
                c.ping()
                time.sleep(0.15)
            c.armDisarm(False, vehicle_name=VEHICLE_NAME)
            final_alt = round(max(0.0, -c.getMultirotorState(vehicle_name=VEHICLE_NAME).kinematics_estimated.position.z_val), 2)
            # AP1: Nach Aufsetzen auf Erhöhung (Dach/Auto) target_alt_m auf Aufsetzhöhe setzen!
            with self.lock:
                self.target_alt_m = final_alt
                self._last_vel_had_vz = False
            return {"ok": True, "altitude_m": final_alt, "message": f"[AirSim] 3D-Landung sanft aufgesetzt (Höhe {final_alt} m)."}

        return self._run_ctrl(_do, timeout=ctrl_timeout)

    def hover(self) -> Dict[str, Any]:
        def _do(c: Any) -> Dict[str, Any]:
            # AP2: Falls zuvor vz != 0 aktiv war, erst Ist-Höhe übernehmen (kein Höhen-Gummiband!)
            if getattr(self, "_last_vel_had_vz", False):
                try:
                    cur_alt = max(0.5, -c.getMultirotorState(vehicle_name=VEHICLE_NAME).kinematics_estimated.position.z_val)
                    with self.lock:
                        self.target_alt_m = round(min(self.MAX_SIM_ALT_M, cur_alt), 2)
                        self._last_vel_had_vz = False
                except Exception:
                    pass
            with self.lock:
                fixed_z = -max(0.5, min(self.MAX_SIM_ALT_M, self.target_alt_m))
            ym_zero = airsim.YawMode(is_rate=True, yaw_or_rate=0.0)
            c.moveByVelocityZBodyFrameAsync(0.0, 0.0, fixed_z, 0.4, yaw_mode=ym_zero, vehicle_name=VEHICLE_NAME)
            c.ping()
            return {"ok": True, "message": "[AirSim] Sanfter Hover aktiv."}

        return self._run_ctrl(_do, timeout=5.0)

    def turn_by(self, degrees: float, yaw_rate_dps: float = 24.0) -> Dict[str, Any]:
        """Sanfte, überschwingfreie Drehung über kontrollierte Gierrate (kein rotateToYaw-Zurückschwenken!)."""
        deg = max(-180.0, min(180.0, float(degrees)))
        if abs(deg) < 1.5:
            return {"ok": True, "message": "[AirSim] Drehung < 1.5° übersprungen."}

        def _do(c: Any) -> Dict[str, Any]:
            c.enableApiControl(True, vehicle_name=VEHICLE_NAME)
            st0 = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
            _, _, yaw0_rad = airsim.to_eularian_angles(st0.kinematics_estimated.orientation)
            start_yaw = math.degrees(yaw0_rad)
            target_yaw = start_yaw + deg
            with self.lock:
                fixed_z = -max(1.5, min(self.MAX_SIM_ALT_M, self.target_alt_m))
            max_rate = max(12.0, min(35.0, abs(float(yaw_rate_dps))))
            t_end = time.monotonic() + max(2.0, abs(deg) / max_rate + 2.8)
            last_rate = 0.0
            last_send = 0.0
            while time.monotonic() < t_end:
                st = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
                _, _, cur_rad = airsim.to_eularian_angles(st.kinematics_estimated.orientation)
                cur_yaw = math.degrees(cur_rad)
                err = ((target_yaw - cur_yaw + 180.0) % 360.0) - 180.0
                if abs(err) <= 2.5:
                    break
                # Sanftes proportionales Abbremsen in den letzten 18° -> 0° Überschwingen, 0° Zurückschwenken!
                rate = max(-max_rate, min(max_rate, err * 1.35))
                if abs(rate) < 6.0:
                    rate = 6.0 if err > 0 else -6.0
                now_t = time.monotonic()
                if abs(rate - last_rate) > 3.5 or (now_t - last_send) > 0.75:
                    ym = airsim.YawMode(is_rate=True, yaw_or_rate=rate)
                    c.moveByVelocityZBodyFrameAsync(0.0, 0.0, fixed_z, 1.2, yaw_mode=ym, vehicle_name=VEHICLE_NAME)
                    c.ping()
                    last_rate = rate
                    last_send = now_t
                time.sleep(0.08)
            # Gierrate weich auf 0 setzen -> Drohne steht exakt auf Zielkurs ohne Nachpendeln!
            c.moveByVelocityZBodyFrameAsync(
                0.0, 0.0, fixed_z, 0.4, yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=0.0), vehicle_name=VEHICLE_NAME
            )
            c.ping()
            return {"ok": True, "message": f"[AirSim] Sanfte 3D-Drehung um {deg:+.1f}° abgeschlossen."}

        return self._run_ctrl(_do, timeout=16.0)

    def _climb_loop_on_client(self, c: Any, alt: float, max_vert_mps: float) -> Dict[str, Any]:
        """FIX-2: Geregelter Steig-/Sinkflug mit echter Vertikal-Obergrenze (moveToPosition ignoriert `velocity` für Z)."""
        vmax = max(0.2, min(5.0, float(max_vert_mps)))
        base_col_ts = c.simGetCollisionInfo(vehicle_name=VEHICLE_NAME).time_stamp
        start_z = -c.getMultirotorState(vehicle_name=VEHICLE_NAME).kinematics_estimated.position.z_val
        t_end = time.monotonic() + min(90.0, abs(alt - start_z) / vmax + 8.0)
        ym_zero = airsim.YawMode(is_rate=True, yaw_or_rate=0.0)
        reached = False
        while time.monotonic() < t_end and self.running:
            st = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
            cur = -st.kinematics_estimated.position.z_val
            err = alt - cur
            if abs(err) <= 0.25:
                reached = True
                break
            col = c.simGetCollisionInfo(vehicle_name=VEHICLE_NAME)
            if col.has_collided and col.time_stamp > base_col_ts:
                c.hoverAsync(vehicle_name=VEHICLE_NAME)
                return {
                    "ok": False,
                    "collided": True,
                    "collision_object": str(col.object_name or ""),
                    "error": f"[AirSim] Kollision bei Höhenänderung mit '{col.object_name}' -> Hover! Nutze bei Feststecken sim_reset.",
                }
            # P-Regler mit Mindesttempo, sanft abbremsen in den letzten Metern
            v_up = max(-vmax, min(vmax, err * 0.9))
            if abs(v_up) < 0.25:
                v_up = 0.25 if err > 0 else -0.25
            c.moveByVelocityAsync(0.0, 0.0, -v_up, 0.4, yaw_mode=ym_zero, vehicle_name=VEHICLE_NAME)
            c.ping()
            time.sleep(0.1)
        with self.lock:
            self.target_alt_m = alt
        c.moveByVelocityZBodyFrameAsync(0.0, 0.0, -alt, 0.4, yaw_mode=ym_zero, vehicle_name=VEHICLE_NAME)
        c.ping()
        if not reached:
            return {"ok": False, "altitude_m": alt, "error": f"[AirSim] Zielhöhe {alt:.1f} m nicht rechtzeitig erreicht."}
        return {"ok": True, "altitude_m": alt, "message": f"[AirSim] Flughöhe sauber auf {alt:.1f} m angepasst (max {vmax:.1f} m/s)."}

    def set_altitude(self, altitude_m: float, max_vert_mps: float = 1.0, max_alt_m: Optional[float] = None) -> Dict[str, Any]:
        cap = self.MAX_SIM_ALT_M if max_alt_m is None else max(1.5, min(self.MAX_SIM_ALT_M, float(max_alt_m)))
        alt = max(1.5, min(cap, float(altitude_m)))

        def _do(c: Any) -> Dict[str, Any]:
            st = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
            cur = -st.kinematics_estimated.position.z_val
            # FIX-2: Kein versteckter Start mehr – am Boden muss ausdrücklich `takeoff` genutzt werden.
            if st.landed_state == airsim.LandedState.Landed or cur < 0.5:
                return {"ok": False, "error": "Drohne steht am Boden – set_altitude startet nicht. Erst 'takeoff' (Pilot-Auftrag)."}
            c.enableApiControl(True, vehicle_name=VEHICLE_NAME)
            return self._climb_loop_on_client(c, alt, max_vert_mps)

        timeout = min(100.0, abs(alt - float(self.alt_m or 0.0)) / max(0.2, float(max_vert_mps)) + 15.0)
        return self._run_ctrl(_do, timeout=timeout)

    def move_forward(self, meters: float) -> Dict[str, Any]:
        dist = max(-4.5, min(4.5, float(meters)))

        def _do(c: Any) -> Dict[str, Any]:
            c.enableApiControl(True, vehicle_name=VEHICLE_NAME)
            st = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
            pos = st.kinematics_estimated.position
            _, _, yaw_rad = airsim.to_eularian_angles(st.kinematics_estimated.orientation)
            base_col_ts = c.simGetCollisionInfo(vehicle_name=VEHICLE_NAME).time_stamp
            # Immer exakt auf der gespeicherten Soll-Flughöhe bleiben -> KEIN Höhen-Aufschaukeln mehr!
            with self.lock:
                fixed_z = -max(2.0, min(self.MAX_SIM_ALT_M, self.target_alt_m))
            nx = pos.x_val + math.cos(yaw_rad) * dist
            ny = pos.y_val + math.sin(yaw_rad) * dist
            c.moveToPositionAsync(nx, ny, fixed_z, velocity=3.2, timeout_sec=6.0, vehicle_name=VEHICLE_NAME).join()
            col = c.simGetCollisionInfo(vehicle_name=VEHICLE_NAME)
            if col.has_collided and col.time_stamp > base_col_ts:
                # Automatische Kollisions-Befreiung: 1.8 m entgegen der Flugrichtung + 1.5 m nach oben absetzen!
                back_sign = -1.0 if dist >= 0 else 1.0
                esc_x = pos.x_val + math.cos(yaw_rad) * (back_sign * 1.8)
                esc_y = pos.y_val + math.sin(yaw_rad) * (back_sign * 1.8)
                esc_z = max(-self.MAX_SIM_ALT_M, fixed_z - 1.5)
                try:
                    c.moveToPositionAsync(esc_x, esc_y, esc_z, velocity=2.0, timeout_sec=3.0, vehicle_name=VEHICLE_NAME).join()
                    with self.lock:
                        self.target_alt_m = round(-esc_z, 1)
                except Exception:
                    pass
                c.hoverAsync(vehicle_name=VEHICLE_NAME)
                return {
                    "ok": False,
                    "collided": True,
                    "collision_object": str(col.object_name or ""),
                    "error": f"[AirSim] Kollision mit '{col.object_name}' -> automatisch 1.8 m zurückgezogen & +1.5 m gestiegen!",
                }
            return {"ok": True, "message": f"[AirSim] 3D-Flug um {dist:+.2f} m (Höhe fix {-fixed_z:.1f}m) -> Hover."}

        return self._run_ctrl(_do, timeout=12.0)
