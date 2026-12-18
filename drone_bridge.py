#!/usr/bin/env python3
"""
RosettaDrone PC-Brücke (MAVLink UDP 14550 + H.264 Video UDP 5600 + Gimbal).
Empfängt Telemetrie & Videobilder von der RosettaDrone Android-App
und steuert in Stufe 1 sicher den Gimbal (Motoren bleiben gesperrt).
"""

import base64
import logging
import math
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from pymavlink import mavutil

from safety_gate import SafetyGate

logger = logging.getLogger("drone_bridge")
MAV_FRAME_BODY_FRD = 12  # Exakter Frame, den RosettaDrone DroneModel.java unterstützt!


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class RosettaDroneBridge:
    """Thread-sichere MAVLink-, Gimbal- und Video-Brücke zu RosettaDrone."""

    def __init__(
        self,
        mavlink_port: int = 14550,
        video_url: str = "udp://0.0.0.0:5600",
        airsim_bridge: Any = None,
        depth_estimator: Any = None,
    ) -> None:
        self.mavlink_port = mavlink_port
        self.video_url = video_url.strip()
        self.local_ip = get_local_ip()
        self.airsim = airsim_bridge
        self.depth_estimator = depth_estimator

        self.lock = threading.Lock()
        self.running = False
        self.video_enabled = False
        self.mav = None
        self._mav_thread: Optional[threading.Thread] = None
        self._vid_thread: Optional[threading.Thread] = None

        # Telemetrie-Status (inkl. sauberer Trocken-/Simulationswerte wenn Drohne getrennt)
        self.last_heartbeat: float = 0.0
        self.flight_mode: str = "SIM_READY"
        self.armed: bool = False
        self.battery_pct: Optional[int] = 100
        self.voltage_v: Optional[float] = None
        self.rel_alt_m: Optional[float] = 0.0
        self.heading_deg: Optional[float] = 0.0
        self.lat: Optional[float] = None
        self.lon: Optional[float] = None
        self.gps_satellites: int = 0
        self.gps_hdop: float = 99.9
        self.gimbal_pitch_deg: float = 0.0
        self._world_model_ref: Any = None
        # Reale Mavic-Pro-Distanzsensoren via MAVLink DISTANCE_SENSOR & OBSTACLE_DISTANCE (M5)
        self.downward_ultrasonic_m: Optional[float] = None
        self.downward_ultrasonic_ts: float = 0.0
        self.front_stereo_m: Optional[float] = None
        self.front_stereo_ts: float = 0.0
        self.front_obstacle_sectors_m: List[Optional[float]] = [None, None, None, None]
        self.dji_is_braking: bool = False
        # M1/M2/M4/M6 RosettaDrone-Protokollzustand
        self._last_gcs_hb_sent: float = 0.0
        self._limits_synced_for_conn: bool = False
        self.rosetta_params: Dict[str, float] = {}
        self.pilot_override_active: bool = False
        self.pilot_override_ts: float = 0.0
        self._on_pilot_override_cb: Any = None
        self.drone_boot_offset_ms: Optional[float] = None
        self.last_attitude_boot_ms: Optional[int] = None
        self.last_gimbal_boot_ms: Optional[int] = None
        self.sim_zoom: float = 1.0
        self.mav_error: Optional[str] = None

        # PC-Safety-Gate: unveränderliche Sicherheitsgrenzen + Freigabeschalter
        self.flight_commands_enabled: bool = True
        self.safety = SafetyGate()
        self._desk_mode_fn: Any = None

        # Hover-Watchdog: hält die Drohne von selbst in der Luft, wenn >0.6s kein neuer Fahrbefehl kommt
        self.is_moving: bool = False
        self.last_motion_cmd_time: float = 0.0
        self.watchdog_hover_count: int = 0
        self._wd_thread: Optional[threading.Thread] = None

        # Video-Frame-Buffer + SPS/PPS Cache für sofortigen H.264-Resync
        self.latest_jpeg: Optional[bytes] = None
        self.video_connected: bool = False
        self.last_frame_time: float = 0.0
        self.last_udp_packet_time: float = 0.0
        self.udp_video_packets: int = 0
        self.frame_seq: int = 0
        self._frame_cond = threading.Condition()
        self._ffmpeg_proc: Optional[subprocess.Popen] = None
        self._cached_sps: Optional[bytes] = None
        self._cached_pps: Optional[bytes] = None
        self._video_reset_requested: bool = False

    def attach_desk_mode_fn(self, fn: Any) -> None:
        """Bindet eine Live-Abfrage für DESK_MODE, damit auch laufende 20-Hz-Loops sofort abbrechen."""
        self._desk_mode_fn = fn

    def attach_world_model(self, wm: Any) -> None:
        """Bindet WorldModel3D für 20-Hz-Seiten-/Rückwärts-Radar-Prüfung (Phase 0.3)."""
        self._world_model_ref = wm

    def attach_pilot_override_cb(self, cb: Any) -> None:
        """M4: Callback (z.B. skill_runner.stop), wenn der Pilot in RosettaDrone die RC-Knüppel bewegt."""
        self._on_pilot_override_cb = cb

    def _is_desk_live(self, fallback: bool = False) -> bool:
        """H11-Fix: Explizites desk_mode=True darf NIE durch die Live-Callback auf False überschrieben werden!"""
        if bool(fallback):
            return True
        if self._desk_mode_fn is not None:
            try:
                return bool(self._desk_mode_fn())
            except Exception:
                pass
        return False

    def _mav_live(self) -> bool:
        """HN1-Fix: Einzige Wahrheitsquelle zwischen echtem MAVLink (Heartbeat < 5s) und AirSim/Sim."""
        with self.lock:
            return bool(self.mav is not None and self.last_heartbeat > 0 and (time.monotonic() - self.last_heartbeat) < 5.0)

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self._mav_thread = threading.Thread(target=self._mavlink_loop, daemon=True)
        self._mav_thread.start()
        self._wd_thread = threading.Thread(target=self._hover_watchdog_loop, daemon=True)
        self._wd_thread.start()

    def _hover_watchdog_loop(self) -> None:
        """Stoppt jede aktive Bewegung automatisch nach 0.6s ohne neuen Befehl -> Schwebeflug."""
        while self.running:
            time.sleep(0.15)
            with self.lock:
                should_hover = (
                    self.is_moving
                    and self.last_motion_cmd_time > 0
                    and (time.monotonic() - self.last_motion_cmd_time) > 0.6
                )
            if should_hover:
                self.hover(from_watchdog=True)

    def start_video(self, url: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            if url is not None and url.strip():
                self.video_url = url.strip()
            if self.video_enabled:
                return {"ok": True, "video_url": self.video_url, "status": "bereits aktiv"}
            self.video_enabled = True
        self._vid_thread = threading.Thread(target=self._video_loop, daemon=True)
        self._vid_thread.start()
        return {"ok": True, "video_url": self.video_url, "status": "gestartet"}

    def stop_video(self) -> Dict[str, Any]:
        with self.lock:
            self.video_enabled = False
            self.video_connected = False
            proc = self._ffmpeg_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        return {"ok": True, "status": "gestoppt"}

    def stop(self) -> None:
        self.running = False
        self.video_enabled = False
        if self.mav is not None:
            try:
                self.mav.close()
            except Exception:
                pass

    def set_gimbal(self, pitch_deg: float, smooth: bool = True) -> Dict[str, Any]:
        """
        Neigt den Mavic-Pro-Gimbal sicher (-90° = senkrecht nach unten, 0° = geradeaus).
        Sendet MAV_CMD_DO_SERVO (H12) bzw. steuert AirSim-Gimbal (`smooth=False` für schnelles Tracking).
        """
        pitch = max(-90.0, min(15.0, float(pitch_deg)))
        with self.lock:
            self.gimbal_pitch_deg = round(pitch, 1)
            connected = (
                self.last_heartbeat > 0
                and (time.monotonic() - self.last_heartbeat) < 5.0
            )
            mav = self.mav

        if not connected or mav is None:
            if self.airsim is not None and self.airsim.is_connected():
                return self.airsim.set_gimbal(pitch, smooth=smooth)
            return {
                "ok": False,
                "pitch_deg": pitch,
                "message": (
                    f"Gimbal-Ziel {pitch}° vorgemerkt, aber RosettaDrone ist noch nicht "
                    f"auf UDP {self.mavlink_port} verbunden."
                ),
            }

        try:
            # H12-Fix: In RosettaDrone wirkt im Normalflug ausschließlich DO_SET_SERVO (Kanal 9 = Pitch, 1500 + pitch * 5.5).
            # DO_MOUNT_CONTROL (nur Missionen) und RC_CHANNELS_OVERRIDE (unbehandelt) entfernt!
            servo_val = max(1000.0, min(2000.0, 1500.0 + pitch * 5.5))
            mav.mav.command_long_send(
                mav.target_system or 1,
                mav.target_component or 1,
                mavutil.mavlink.MAV_CMD_DO_SET_SERVO,
                0,
                9.0,       # Kanal 9 = Pitch in RosettaDrone DroneModel.doSetGimbal
                servo_val,
                0, 0, 0, 0, 0,
            )
            return {
                "ok": True,
                "pitch_deg": pitch,
                "servo_pwm": round(servo_val, 1),
                "message": f"Gimbal auf {pitch}° gestellt.",
            }
        except Exception as exc:
            return {"ok": False, "pitch_deg": pitch, "error": str(exc)}

    def set_flight_commands_enabled(self, enabled: bool) -> Dict[str, Any]:
        with self.lock:
            self.flight_commands_enabled = bool(enabled)
        return {"ok": True, "flight_commands_enabled": self.flight_commands_enabled}

    def _check_mav_ready(self, require_flight_gate: bool = True) -> Optional[str]:
        with self.lock:
            connected = (
                self.last_heartbeat > 0
                and (time.monotonic() - self.last_heartbeat) < 5.0
            )
            gate_open = self.flight_commands_enabled
            mav = self.mav
        if not connected or mav is None:
            return f"RosettaDrone ist nicht auf UDP {self.mavlink_port} verbunden."
        if require_flight_gate and not gate_open:
            return "PC-Safety-Gate ist GESPERRT. Bitte im Web-UI freigeben."
        return None

    def takeoff(self, altitude_m: float = 1.5, desk_mode: bool = False) -> Dict[str, Any]:
        """
        Startet die Drohne über RosettaDrones gepatchtes, rein senkrechtes TakeOffAction()
        (geprüft durch SafetyGate).
        """
        st = self.get_status()
        ok, alt, reason = self.safety.check_takeoff(
            st, desk_mode=desk_mode, flight_commands_enabled=self.flight_commands_enabled, altitude_m=altitude_m
        )
        if not ok:
            return {"ok": False, "error": reason}

        if st.get("airsim_connected") and self.airsim is not None and not self._mav_live():
            return self.airsim.takeoff(alt, max_vert_mps=self.safety.SOFT_MAX_VERT_MPS)
        if not st["connected"] or self.mav is None:
            with self.lock:
                self.rel_alt_m = round(alt, 2)
                self.armed = True
                self.flight_mode = "SIM_FLYING"
            return {"ok": True, "altitude_m": alt, "simulated": True, "message": f"[SIM] Auto-Takeoff auf {alt:.1f} m ausgeführt."}

        has_gps = self.safety.has_valid_gps(st.get("lat"), st.get("lon"))
        # Ohne GPS zwingend <= 1.5m senden -> RosettaDrone führt rein senkrechtes DJI TakeOffAction() aus!
        cmd_alt = alt if has_gps else min(1.5, alt)
        try:
            self.mav.mav.command_long_send(
                self.mav.target_system or 1,
                self.mav.target_component or 1,
                mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                0,
                0, 0, 0, 0, 0, 0, cmd_alt,
            )
            warn = "" if has_gps else " (Kein GPS: reiner senkrechter DJI-Start auf ~1,2m; horizontale Bewegungen bleiben durch SafetyGate gesperrt!)"
            return {
                "ok": True,
                "altitude_m": cmd_alt,
                "has_gps": has_gps,
                "message": f"Senkrechter Startbefehl (TAKEOFF {cmd_alt:.1f} m) gesendet.{warn}",
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def land(self, desk_mode: bool = False) -> Dict[str, Any]:
        """Landet die Drohne sofort (oder im Trocken-Sim-Modus)."""
        with self.lock:
            connected = (
                self.last_heartbeat > 0
                and (time.monotonic() - self.last_heartbeat) < 5.0
            )
        if not connected or self.mav is None:
            if self.airsim is not None and (self.airsim.is_connected() or getattr(self.airsim, "running", False)):
                res_land = self.airsim.land()
                if not res_land.get("ok"):
                    return {"ok": False, "error": f"AirSim-Landung fehlgeschlagen: {res_land.get('error', 'unbekannt')}"}
                return res_land
            # H4-Fix: Niemals fälschlich 'Auto-Landung ausgeführt' mit ok=True melden, wenn gar keine Drohne/Sim verbunden ist!
            return {
                "ok": False,
                "error": "Keine aktive Drohnen- oder AirSim-Verbindung – Landung NICHT ausgeführt!",
            }
        try:
            # AP1 (echte Drohne): unter 1m / zur Landung an DJI-Autolandung übergeben und RD_-Status auswerten
            self.mav.mav.command_long_send(
                self.mav.target_system or 1,
                self.mav.target_component or 1,
                mavutil.mavlink.MAV_CMD_NAV_LAND,
                0,
                0, 0, 0, 0, 0, 0, 0,
            )
            # Kurz auf DJI-Landeschutz-Rückmeldung (RD_ STATUSTEXT) prüfen
            time.sleep(0.35)
            with self.lock:
                last_txt = str(getattr(self, "rosetta_last_status", "") or "")
            if any(k in last_txt.upper() for k in ("LAND_REJECT", "UNSAFE", "DENIED", "FAIL")):
                self.hover(from_watchdog=False)
                return {
                    "ok": False,
                    "error": f"DJI-Landeschutz hat Landung abgelehnt ({last_txt}) – Drohne bleibt sicher im Hover.",
                }
            return {"ok": True, "message": "Landebefehl (MAV_CMD_NAV_LAND) an DJI-Autolandung übergeben."}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def return_to_launch(self, desk_mode: bool = False) -> Dict[str, Any]:
        """Rückkehr zum Startpunkt (RTL)."""
        if desk_mode:
            return {"ok": False, "error": "BLOCKIERT: DESK_MODE ist aktiv."}
        with self.lock:
            connected = (
                self.last_heartbeat > 0
                and (time.monotonic() - self.last_heartbeat) < 5.0
            )
        if not connected or self.mav is None:
            with self.lock:
                self.rel_alt_m = 0.0
                self.armed = False
                self.sim_zoom = 1.0
                self.flight_mode = "SIM_RTL"
            return {"ok": True, "simulated": True, "message": "[SIM] Rückkehr zum Startpunkt (RTL) ausgeführt."}
        try:
            self.mav.mav.command_long_send(
                self.mav.target_system or 1,
                self.mav.target_component or 1,
                mavutil.mavlink.MAV_CMD_NAV_RETURN_TO_LAUNCH,
                0,
                0, 0, 0, 0, 0, 0, 0,
            )
            return {"ok": True, "message": "Rückkehrbefehl (RTL) gesendet."}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def turn_by(self, degrees: float, desk_mode: bool = False) -> Dict[str, Any]:
        """
        Echte 20-Hz-Kompass-Regelschleife über MAV_FRAME_BODY_FRD (statt wirkungslosem CONDITION_YAW).
        Sanft begrenzt (max ±35° pro Befehl, max ±15°/s, Deadband ±3°), danach sofort Hover!
        """
        st = self.get_status()
        if st.get("pilot_override_active"):
            return {"ok": False, "error": "PILOT_OVERRIDE: Fernsteuerung hat Vorrang (M4) – Bewegung abgebrochen."}
        ok, reason = self.safety.check_air_motion(
            st, desk_mode=desk_mode, flight_commands_enabled=self.flight_commands_enabled
        )
        if not ok:
            return {"ok": False, "error": reason}

        if st.get("airsim_connected") and self.airsim is not None and not self._mav_live():
            # Im 3D-Simulator flüssige Einzeldrehung bis ±180° mit sanfter Gierrate (kein gestückeltes Ruckeln!)
            sim_deg = max(-180.0, min(180.0, float(degrees)))
            return self.airsim.turn_by(sim_deg)
        deg = max(-self.safety.SOFT_MAX_TURN_DEG, min(self.safety.SOFT_MAX_TURN_DEG, float(degrees)))
        if not st["connected"] or self.mav is None:
            with self.lock:
                self.heading_deg = round(((self.heading_deg or 0.0) + deg) % 360.0, 1)
            return {"ok": True, "simulated": True, "message": f"[SIM] 20Hz-Kompassdrehung um {deg:+.1f}° (Kurs: {self.heading_deg}°)."}

        start_hdg = float(st.get("heading_deg") or 0.0)
        target_hdg = (start_hdg + deg) % 360.0
        timeout_t = time.monotonic() + min(5.0, abs(deg) / 8.0 + 1.5)
        type_mask = 0x05C7  # Velocity + YawRate only

        try:
            with self.lock:
                self.is_moving = True
                self.last_motion_cmd_time = time.monotonic()

            while time.monotonic() < timeout_t and self.running:
                live_st = self.get_status()
                ok_tick, tick_reason = self.safety.check_live_motion_tick(
                    live_st,
                    desk_mode=self._is_desk_live(desk_mode),
                    flight_commands_enabled=self.flight_commands_enabled,
                )
                if not ok_tick:
                    self.hover(from_watchdog=False)
                    return {"ok": False, "error": tick_reason}
                with self.lock:
                    cur_hdg = float(self.heading_deg if self.heading_deg is not None else start_hdg)
                # Kürzester Winkelfehler (-180 bis +180)
                err = ((target_hdg - cur_hdg + 540.0) % 360.0) - 180.0
                if abs(err) <= 3.0:
                    break
                # Proportional gedrosselte Drehrate (sanft abbremsen vor dem Ziel!)
                yaw_dps = max(-self.safety.SOFT_MAX_YAW_DPS, min(self.safety.SOFT_MAX_YAW_DPS, err * 0.6))
                if abs(yaw_dps) < 4.0:
                    yaw_dps = 4.0 if err > 0 else -4.0
                yaw_rad_s = yaw_dps * 3.14159265 / 180.0
                self.mav.mav.set_position_target_local_ned_send(
                    0,
                    self.mav.target_system or 1,
                    self.mav.target_component or 1,
                    MAV_FRAME_BODY_FRD,
                    type_mask,
                    0, 0, 0,
                    0.0, 0.0, 0.0,
                    0, 0, 0,
                    0.0, yaw_rad_s,
                )
                with self.lock:
                    self.last_motion_cmd_time = time.monotonic()
                time.sleep(0.05)  # 20 Hz Regelkreis!

            self.hover(from_watchdog=False)
            final_hdg = self.get_status().get("heading_deg")
            return {
                "ok": True,
                "message": f"20Hz-Kompassdrehung um {deg:+.1f}° abgeschlossen (Ziel {target_hdg:.0f}°, Ist {final_hdg}°) -> Hover.",
            }
        except Exception as exc:
            self.hover(from_watchdog=False)
            return {"ok": False, "error": str(exc)}

    def move_forward(self, meters: float, desk_mode: bool = False) -> Dict[str, Any]:
        """Sanfte, gekapselte Vorwärtsbewegung (max ±0.8m, Soft-Rampe max 0.35 m/s) -> sofort Hover."""
        st = self.get_status()
        if st.get("pilot_override_active"):
            return {"ok": False, "error": "PILOT_OVERRIDE: Fernsteuerung hat Vorrang (M4) – Bewegung abgebrochen."}
        ok, reason = self.safety.check_air_motion(
            st,
            desk_mode=self._is_desk_live(desk_mode),
            flight_commands_enabled=self.flight_commands_enabled,
            moving_forward=(float(meters) > 0.0),
            speed_mps=self.safety.SOFT_MAX_SPEED_MPS,
            step_m=abs(float(meters)),
        )
        if not ok:
            return {"ok": False, "error": reason}

        dist = max(-self.safety.SOFT_MAX_STEP_M, min(self.safety.SOFT_MAX_STEP_M, float(meters)))
        if st.get("airsim_connected") and self.airsim is not None and not getattr(self.airsim, "sim_realism", False):
            # FIX-4: kein 4.5x-Sprung mehr – AirSim fliegt exakt die angeforderte Strecke.
            return self.airsim.move_forward(dist)
        if not self._mav_live() and not (st.get("airsim_connected") and self.airsim is not None):
            with self.lock:
                self.sim_zoom = max(0.8, min(2.2, self.sim_zoom + dist * 0.18))
            return {"ok": True, "simulated": True, "message": f"[SIM] Soft-Vorwärtsbewegung um {dist:+.2f} m -> Hover."}

        # HN3-Fix: Dauer aus der TATSÄCHLICH geklemmten Geschwindigkeit (+ Rampen-Ausgleich) berechnen!
        has_fresh_depth = st.get("front_dist_m") is not None
        req_v = self.safety.SOFT_MAX_SPEED_MPS if dist >= 0 else -self.safety.SOFT_MAX_SPEED_MPS
        clamped_vx, _, _, _ = self.safety.clamp_velocity(req_v, 0.0, 0.0, 0.0, has_fresh_depth=has_fresh_depth)
        eff_speed = max(0.15, abs(clamped_vx))
        # FIX-4: Gemessen in AirSim: Strecke ≈ v·(dur − 0.26 s) (Anlauf-Verzug minus Auslauf-Rampe).
        # Das alte Polster von 0.75 s ließ 0.8-m-Schritte real ~1.8 m fliegen (2.2x Überschuss).
        ramp_pad = 0.26 if (not self._mav_live() and st.get("airsim_connected")) else 0.25
        dur = max(0.3, min(4.0, (abs(dist) / eff_speed) + ramp_pad))
        return self.move_velocity(forward_mps=clamped_vx, duration_s=dur, desk_mode=self._is_desk_live(desk_mode))

    def sync_rosetta_limits(self) -> bool:
        """M2: Synchronisiert RD_MAX_HSPD / RD_MAX_VSPD / RD_MAX_YAWR per MAVLink PARAM_SET mit RosettaDrone."""
        if not self._mav_live() or self.mav is None:
            return False
        lim = self.safety.limits
        pairs = (
            (b"RD_MAX_HSPD", float(lim.max_speed_mps)),
            (b"RD_MAX_VSPD", float(lim.max_vert_mps)),
            (b"RD_MAX_YAWR", float(lim.max_yaw_dps)),
        )
        try:
            sysid = self.mav.target_system or 1
            compid = self.mav.target_component or 1
            for pid, val in pairs:
                self.mav.mav.param_set_send(
                    sysid,
                    compid,
                    pid,
                    val,
                    mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
                )
            return True
        except Exception as exc:
            logger.debug("sync_rosetta_limits Fehler: %s", exc)
            return False

    def set_flight_profile(self, profile: str) -> Dict[str, Any]:
        """Schaltet sicher zwischen 'garden_safe' (0.35 m/s, 6 m, 15 m) und 'outdoor_free' (2.0 m/s, 25 m, 80 m)."""
        with self.lock:
            chosen = self.safety.set_flight_profile(profile)
            info = self.safety.get_profile_info()
        synced = self.sync_rosetta_limits()
        return {"ok": True, **info, "rosetta_synced": synced, "message": f"Flugprofil auf '{chosen}' gestellt."}

    def get_step_scale(self) -> float:
        """Im SIM_REALISM=1 Modus & auf echter Mavic Pro immer 1.0x echte Meter (kein 4.5x-Sprung!)."""
        # FIX-4: move_forward fliegt jetzt überall echte Meter (kein 4.5x mehr) -> Skills skalieren nicht mehr.
        return 1.0

    def set_altitude(self, altitude_m: float, desk_mode: bool = False) -> Dict[str, Any]:
        """
        Geschlossener 20-Hz-Höhen-Regelkreis (Baro/Ultraschall) für die echte Mavic Pro
        (analog zu `turn_by` mit Kompass -> steigt/sinkt sauber bis ±0.25m Zielhöhe + Hover!).
        """
        if desk_mode:
            return {"ok": False, "error": "BLOCKIERT: DESK_MODE ist aktiv."}
        st = self.get_status()
        airsim_avail = bool(self.airsim is not None and (st.get("airsim_connected") or getattr(self.airsim, "running", False)))
        # FIX-2: Gleiches SafetyGate für Sim & echte Drohne (Profil-Höhe, kein versteckter Start, Akku).
        ok_alt, alt, reason_alt = self.safety.check_altitude_change(
            st, desk_mode=self._is_desk_live(desk_mode), flight_commands_enabled=self.flight_commands_enabled,
            target_alt_m=altitude_m,
        )
        if not ok_alt:
            return {"ok": False, "error": reason_alt}
        if airsim_avail and not self._mav_live():
            res = self.airsim.set_altitude(
                alt, max_vert_mps=self.safety.SOFT_MAX_VERT_MPS, max_alt_m=self.safety.max_altitude_for(st)
            )
            if res.get("ok") and reason_alt != "OK":
                res["message"] = f"{res.get('message', '')} {reason_alt[3:].strip()}"
            return res
        if not self._mav_live() or self.mav is None:
            return {"ok": False, "error": "Keine aktive Drohnen- oder AirSim-Verbindung – Höhe NICHT geändert!"}

        start_alt = float(st.get("rel_alt_m") or 0.0)
        if alt > start_alt + 0.25:
            # Steigen braucht zusätzlich GPS/Geofence-Freigabe; Sinken ist immer erlaubt (FIX-2).
            ok, reason = self.safety.check_air_motion(
                st, desk_mode=desk_mode, flight_commands_enabled=self.flight_commands_enabled
            )
            if not ok:
                return {"ok": False, "error": reason}

        if abs(alt - start_alt) <= 0.25:
            return {"ok": True, "message": f"Höhe bereits bei {start_alt:.1f} m."}

        max_v = max(0.20, float(self.safety.SOFT_MAX_VERT_MPS))
        timeout_t = time.monotonic() + min(22.0, abs(alt - start_alt) / max_v + 4.0)
        type_mask = 0x05C7
        try:
            with self.lock:
                self.is_moving = True
                self.last_motion_cmd_time = time.monotonic()

            while time.monotonic() < timeout_t and self.running:
                live_st = self.get_status()
                # STRIKT auf Barometer-Höhe (`rel_alt_m`) regeln!
                # Ultraschall wird NICHT als Ist-Höhe eingemischt (sonst steigt die Drohne über einer 2m-Hecke über das Höhenlimit!),
                # sondern nur als Schutz-Untergrenze beim Sinken über `check_live_motion_tick` geprüft.
                cur_alt = float(live_st.get("rel_alt_m") if live_st.get("rel_alt_m") is not None else start_alt)

                err = alt - cur_alt
                if abs(err) <= 0.25:
                    break
                # Proportional gedämpfte Steig-/Sinkrate (sanftes Abbremsen vor Zielhöhe)
                up_mps = max(-max_v, min(max_v, err * 0.70))
                if abs(up_mps) < 0.15:
                    up_mps = 0.15 if err > 0 else -0.15

                ok_tick, tick_reason = self.safety.check_live_motion_tick(
                    live_st,
                    desk_mode=self._is_desk_live(desk_mode),
                    flight_commands_enabled=self.flight_commands_enabled,
                    up_mps=up_mps,
                )
                if not ok_tick:
                    # Falls über MAX_ALTITUDE_HARD -> aktiv mit 0.5 m/s sinken statt nur blockieren!
                    hard_max = self.safety.MAX_ALTITUDE_HARD_M
                    if cur_alt > hard_max and up_mps >= 0.0:
                        vz_ned = 0.5  # BODY_FRD positiv = 0.5 m/s sinken!
                    else:
                        self.hover(from_watchdog=False)
                        return {"ok": False, "error": tick_reason}
                else:
                    vz_ned = -up_mps  # BODY_FRD: negativ = steigen, positiv = sinken
                self.mav.mav.set_position_target_local_ned_send(
                    0,
                    self.mav.target_system or 1,
                    self.mav.target_component or 1,
                    MAV_FRAME_BODY_FRD,
                    type_mask,
                    0, 0, 0,
                    0.0, 0.0, vz_ned,
                    0, 0, 0,
                    0.0, 0.0,
                )
                with self.lock:
                    self.last_motion_cmd_time = time.monotonic()
                time.sleep(0.05)  # 20 Hz Regelkreis!

            self.hover(from_watchdog=False)
            final_alt = self.get_status().get("rel_alt_m")
            return {
                "ok": True,
                "altitude_m": alt,
                "message": f"20Hz-Höhenregelung auf {alt:.1f} m abgeschlossen (Ist: {final_alt} m) -> Hover.",
            }
        except Exception as exc:
            self.hover(from_watchdog=False)
            return {"ok": False, "error": str(exc)}

    def move_backward(self, meters: float, desk_mode: bool = False) -> Dict[str, Any]:
        """Sanfte, gekapselte Rückwärtsbewegung (immer strikt negativ, nie verwechselbar)."""
        return self.move_forward(-abs(float(meters)), desk_mode=desk_mode)

    def track_target(self, state: Any, target_id: Optional[int]) -> Dict[str, Any]:
        """Aktiviert oder beendet das 10-20 Hz Live-Tracking auf Objekt #id in Layer 0.5."""
        with state.lock:
            state.active_track_id = target_id
        if target_id is None:
            return {"ok": True, "message": "Live-Tracking beendet."}
        return {"ok": True, "message": f"Live-Tracking auf Objekt #{target_id} aktiviert."}

    def take_photo(self, raw_frame: Any = None) -> Dict[str, Any]:
        """Speichert ein sauberes Rohbild in photos/ und obsidian_brain/Orte/Bilder/."""
        frame = raw_frame
        if frame is None:
            jpeg = self.get_latest_jpeg()
            if jpeg:
                arr = np.frombuffer(jpeg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"ok": False, "error": "Kein Kamerabild verfügbar."}

        photos_dir = Path(__file__).resolve().parent / "photos"
        photos_dir.mkdir(parents=True, exist_ok=True)
        fname = f"shot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        path = photos_dir / fname
        cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        # Auch im Obsidian-Bilderordner ablegen
        obs_dir = Path(__file__).resolve().parent / "obsidian_brain" / "Orte" / "Bilder"
        obs_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(obs_dir / fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return {"ok": True, "path": f"photos/{fname}", "filename": fname, "message": f"Foto gespeichert unter photos/{fname}."}

    def hover(self, from_watchdog: bool = False) -> Dict[str, Any]:
        """Stoppt jede Bewegung sofort -> Drohne bleibt ruhig auf der Stelle in der Luft stehen."""
        with self.lock:
            self.is_moving = False
            if from_watchdog:
                self.watchdog_hover_count += 1
            connected = (
                self.last_heartbeat > 0
                and (time.monotonic() - self.last_heartbeat) < 5.0
            )
            mav = self.mav

        if not connected or mav is None:
            if self.airsim is not None and self.airsim.is_connected():
                return self.airsim.hover()
            return {"ok": True, "message": "Hover-Zustand aktiv (Drohne aktuell nicht verbunden)."}

        try:
            # MAV_FRAME_BODY_FRD (12), Velocity-Only Mask (vx, vy, vz, yaw_rate = 0)
            # In gepatchter RosettaDrone.apk schaltet 0/0/0/0 Virtual Sticks wieder sauber an DJI ab!
            type_mask = 0x05C7
            for _ in range(2):
                mav.mav.set_position_target_local_ned_send(
                    0,
                    mav.target_system or 1,
                    mav.target_component or 1,
                    MAV_FRAME_BODY_FRD,
                    type_mask,
                    0, 0, 0,
                    0.0, 0.0, 0.0,
                    0, 0, 0,
                    0.0, 0.0,
                )
                time.sleep(0.05)
            return {"ok": True, "message": "Hover aktiv – Virtual Sticks auf 0, DJI hält Position."}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def move_velocity(
        self,
        forward_mps: float = 0.0,
        right_mps: float = 0.0,
        up_mps: float = 0.0,
        yaw_rate_dps: float = 0.0,
        duration_s: float = 0.8,
        desk_mode: bool = False,
        stop_cb: Optional[Callable[[Dict[str, Any]], bool]] = None,
        yaw_cb: Optional[Callable[[Dict[str, Any]], float]] = None,
        vel_cb: Optional[Callable[[Dict[str, Any]], Optional[Tuple[float, float, float, float]]]] = None,
    ) -> Dict[str, Any]:
        """
        Sanfter, kontinuierlicher Bewegungsflug mit weicher Abbremsrampe und 20-Hz-Safety-Check
        über MAV_FRAME_BODY_FRD (12) bzw. AirSim-Velocity-Steuerung.
        AP2: `vel_cb(telem) -> (vx_fwd, vy_right, vz_ned, yaw_dps) | None` erlaubt geschlossene 20-Hz-Regler
        (z.B. Nadir-Visual-Servoing) bei voller SafetyGate-Prüfung!
        """
        st = self.get_status()
        if st.get("pilot_override_active"):
            return {"ok": False, "error": "PILOT_OVERRIDE: Fernsteuerung hat Vorrang (M4) – Bewegung abgebrochen."}
        ok, reason = self.safety.check_air_motion(
            st,
            desk_mode=self._is_desk_live(desk_mode),
            flight_commands_enabled=self.flight_commands_enabled,
            moving_forward=(float(forward_mps) > 0.0),
            speed_mps=float(forward_mps),
        )
        if not ok:
            return {"ok": False, "error": reason}
        # HN1-Fix: _mav_live() entscheidet eindeutig zwischen echtem MAVLink und AirSim!
        mav_live = self._mav_live()
        use_airsim_vel = bool((not mav_live) and st.get("airsim_connected") and self.airsim is not None)
        if not mav_live and not use_airsim_vel:
            return {"ok": True, "simulated": True, "message": "[SIM] Soft-Velocity-Impuls -> Hover."}

        # FIX-5: Bei bestehendem Kontakt nur Befreiungsbewegungen (rückwärts/seitlich/steigen) zulassen –
        # vorher schob jeder weitere Vorwärtsbefehl die Drohne tiefer in das Hindernis.
        col_at_start = bool(use_airsim_vel and st.get("airsim_collided"))
        escaping = float(forward_mps) < -0.05 or float(up_mps) > 0.05 or abs(float(right_mps)) > 0.05 or (vel_cb is not None)
        if col_at_start and not escaping:
            self.hover(from_watchdog=False)
            return {
                "ok": False,
                "collided": True,
                "collision_object": st.get("airsim_collision_object", ""),
                "error": (
                    f"Drohne steckt in Kollision ({st.get('airsim_collision_object', '')}). Vorwärts gesperrt – "
                    "nur rückwärts/seitlich/steigen oder sim_reset."
                ),
            }

        has_fresh_depth = st.get("front_dist_m") is not None
        vx_max, vy_max, vz_max, yaw_max = self.safety.clamp_velocity(
            forward_mps, right_mps, up_mps, yaw_rate_dps, has_fresh_depth=has_fresh_depth
        )
        max_dur = (45.0 if vel_cb is not None else 22.0) if use_airsim_vel else (35.0 if vel_cb is not None else 2.5)
        dur = max(0.3, min(max_dur, float(duration_s)))
        ramp = min(0.35, dur / 3.0)

        type_mask = 0x05C7
        t_start = time.monotonic()
        end_t = t_start + dur
        last_airsim_cmd_t = 0.0
        cur_vx_cmd, cur_vy_cmd, cur_vz_cmd, cur_yaw_cmd = vx_max, vy_max, vz_max, yaw_max
        ever_had_vz = abs(vz_max) >= 0.05
        stopped_by_cb = False
        try:
            with self.lock:
                self.is_moving = True
                self.last_motion_cmd_time = t_start
            while self.running:
                now = time.monotonic()
                if now >= end_t:
                    break
                elapsed = now - t_start
                rem = end_t - now
                # Sanfte Rampe beim Anfahren und Abbremsen (für echte Mavic Pro MAVLink-20-Hz-Steuerung)
                scale = 1.0
                if vel_cb is None:
                    if elapsed < ramp:
                        scale = max(0.25, elapsed / ramp)
                    elif rem < ramp:
                        scale = max(0.25, rem / ramp)

                live_st = self.get_status()
                if live_st.get("pilot_override_active"):
                    self.hover(from_watchdog=False)
                    return {"ok": False, "error": "PILOT_OVERRIDE: Fernsteuerung hat Vorrang (M4) – Bewegung abgebrochen."}

                # AP2: 20-Hz-Geschwindigkeits-Callback VOR SafetyGate auswerten!
                want_vx, want_vy, want_vz, want_yaw = vx_max, vy_max, vz_max, cur_yaw_cmd
                if vel_cb is not None:
                    try:
                        cb_out = vel_cb(live_st)
                    except Exception as cb_exc:
                        self.hover(from_watchdog=False)
                        return {"ok": False, "error": f"vel_cb Fehler: {cb_exc}"}
                    if cb_out is None:
                        stopped_by_cb = True
                        break
                    req_vx, req_vy, req_vz_ned, req_yaw = (
                        float(cb_out[0]),
                        float(cb_out[1]),
                        float(cb_out[2]),
                        float(cb_out[3]),
                    )
                    # clamp_velocity erwartet up_mps (= -vz_ned) und gibt vz_ned zurück!
                    want_vx, want_vy, want_vz, want_yaw = self.safety.clamp_velocity(
                        req_vx,
                        req_vy,
                        -req_vz_ned,
                        req_yaw,
                        has_fresh_depth=(live_st.get("front_dist_m") is not None),
                    )
                    if abs(want_vz) >= 0.05:
                        ever_had_vz = True

                # 20-Hz-Echtzeit-Sicherheitsprüfung bei JEDEM 50-ms-Takt (Hindernis, Seiten/Rück-Radar, Geofence, Höhe, DESK_MODE)!
                r8 = self._world_model_ref.get_radar_8() if self._world_model_ref is not None else None
                ok_tick, tick_reason = self.safety.check_live_motion_tick(
                    live_st,
                    desk_mode=self._is_desk_live(desk_mode),
                    flight_commands_enabled=self.flight_commands_enabled,
                    forward_mps=want_vx if (use_airsim_vel or vel_cb is not None) else want_vx * scale,
                    right_mps=want_vy if (use_airsim_vel or vel_cb is not None) else want_vy * scale,
                    up_mps=(-want_vz) if (use_airsim_vel or vel_cb is not None) else (-want_vz) * scale,
                    radar_8=r8,
                )
                if not ok_tick:
                    if use_airsim_vel and ever_had_vz and self.airsim is not None:
                        self.airsim.sync_target_alt_to_current()
                    self.hover(from_watchdog=False)
                    return {"ok": False, "error": tick_reason}

                # FIX-5: Kollision VOR jedem Steuerbefehl prüfen (früher erst im elif nach dem ersten Befehl).
                if use_airsim_vel and live_st.get("airsim_collided") and not (col_at_start and escaping):
                    if ever_had_vz and self.airsim is not None:
                        self.airsim.sync_target_alt_to_current()
                    self.hover(from_watchdog=False)
                    return {
                        "ok": False,
                        "collided": True,
                        "collision_object": live_st.get("airsim_collision_object", ""),
                        "error": f"AirSim-Kollision während Bewegung ({live_st.get('airsim_collision_object', '')}) -> Hover!",
                    }

                if stop_cb is not None:
                    try:
                        if stop_cb(live_st):
                            stopped_by_cb = True
                            break
                    except Exception:
                        pass

                if vel_cb is None and yaw_cb is not None and (now - last_airsim_cmd_t) >= 0.45:
                    try:
                        raw_y = float(yaw_cb(live_st))
                        want_yaw = max(-16.0, min(16.0, raw_y))
                    except Exception:
                        want_yaw = cur_yaw_cmd

                if use_airsim_vel and self.airsim is not None:
                    if vel_cb is not None:
                        # Bei geschlossenem vel_cb: sanfte Updates alle >=0.20 s bei Änderung >=0.06 m/s (oder alle 1.8s)
                        vel_changed = (
                            abs(want_vx - cur_vx_cmd) >= 0.06
                            or abs(want_vy - cur_vy_cmd) >= 0.06
                            or abs(want_vz - cur_vz_cmd) >= 0.06
                            or abs(want_yaw - cur_yaw_cmd) >= 3.0
                        )
                        need_upd = (
                            last_airsim_cmd_t == 0.0
                            or (now - last_airsim_cmd_t) >= 1.8
                            or (vel_changed and (now - last_airsim_cmd_t) >= 0.20)
                        )
                    else:
                        need_yaw_upd = (abs(want_yaw - cur_yaw_cmd) >= 3.5) and ((now - last_airsim_cmd_t) >= 0.5)
                        need_upd = last_airsim_cmd_t == 0.0 or (now - last_airsim_cmd_t) >= 2.4 or need_yaw_upd

                    if need_upd:
                        seg_dur = min(3.6 if vel_cb is None else 2.2, rem + 0.6)
                        cur_vx_cmd, cur_vy_cmd, cur_vz_cmd, cur_yaw_cmd = want_vx, want_vy, want_vz, want_yaw
                        self.airsim.move_velocity_body_step(
                            cur_vx_cmd, cur_vy_cmd, cur_vz_cmd, cur_yaw_cmd, duration_s=seg_dur
                        )
                        last_airsim_cmd_t = now
                else:
                    self.mav.mav.set_position_target_local_ned_send(
                        0,
                        self.mav.target_system or 1,
                        self.mav.target_component or 1,
                        MAV_FRAME_BODY_FRD,
                        type_mask,
                        0, 0, 0,
                        want_vx * scale, want_vy * scale, want_vz * scale,
                        0, 0, 0,
                        0.0, (want_yaw * 3.14159265 / 180.0) * scale,
                    )
                with self.lock:
                    self.last_motion_cmd_time = now
                time.sleep(0.05)  # 20 Hz!
            # AP2: Nach vertikaler Bewegung Ist-Höhe übernehmen BEVOR Hover einsetzt (kein Höhen-Gummiband!)
            if use_airsim_vel and self.airsim is not None:
                if ever_had_vz:
                    self.airsim.sync_target_alt_to_current()
                if vel_cb is None and (abs(cur_vx_cmd) > 0.4 or abs(cur_vy_cmd) > 0.4 or abs(cur_yaw_cmd) > 8.0):
                    self.airsim.move_velocity_body_step(
                        cur_vx_cmd * 0.35, cur_vy_cmd * 0.35, 0.0, cur_yaw_cmd * 0.30, duration_s=0.4
                    )
                    time.sleep(0.32)
            self.hover(from_watchdog=False)
            return {
                "ok": True,
                "stopped_by_cb": stopped_by_cb,
                "message": (
                    f"Soft-Bewegung (vor={cur_vx_cmd:+.2f}, rechts={cur_vy_cmd:+.2f}, "
                    f"hoch={-cur_vz_cmd:+.2f} m/s, yaw={cur_yaw_cmd:+.0f}°/s, {time.monotonic() - t_start:.1f}s) -> Hover."
                ),
            }
        except Exception as exc:
            if use_airsim_vel and ever_had_vz and self.airsim is not None:
                self.airsim.sync_target_alt_to_current()
            self.hover(from_watchdog=False)
            return {"ok": False, "error": str(exc)}

    def disarm(self) -> Dict[str, Any]:
        """Schaltet die Motoren aus (DISARM – immer erlaubt)."""
        err = self._check_mav_ready(require_flight_gate=False)
        if err:
            return {"ok": False, "error": err}
        try:
            self.mav.mav.command_long_send(
                self.mav.target_system or 1,
                self.mav.target_component or 1,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                0.0, 0, 0, 0, 0, 0, 0,
            )
            return {"ok": True, "message": "Disarm-Befehl (Motoren aus) gesendet."}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _send_gcs_heartbeat_if_due(self) -> None:
        """M1: Sendet 1-Hz GCS-Heartbeat an RosettaDrone (hält 1.5s-PC-Watchdog auf dem Handy wach!)."""
        now = time.monotonic()
        if (now - self._last_gcs_hb_sent) < 0.9:
            return
        if self.mav is None or self.last_heartbeat <= 0:
            return
        try:
            self.mav.mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_GCS,
                mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                0,
                0,
                mavutil.mavlink.MAV_STATE_ACTIVE,
            )
            self._last_gcs_hb_sent = now
        except Exception:
            pass

    def _handle_mavlink_msg(self, msg: Any) -> None:
        """Verarbeitet eine eingehende MAVLink-Nachricht von RosettaDrone (testbar & modular!)."""
        mtype = msg.get_type()
        fire_override_cb = False
        sync_limits_now = False
        with self.lock:
            if mtype == "HEARTBEAT":
                now_m = time.monotonic()
                was_dead = (self.last_heartbeat == 0.0) or ((now_m - self.last_heartbeat) >= 5.0)
                self.last_heartbeat = now_m
                self.armed = bool(
                    msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                )
                try:
                    self.flight_mode = mavutil.mode_string_v10(msg)
                except Exception:
                    self.flight_mode = str(msg.custom_mode)
                if was_dead or not self._limits_synced_for_conn:
                    self._limits_synced_for_conn = True
                    sync_limits_now = True
            elif mtype == "SYS_STATUS":
                if msg.battery_remaining >= 0:
                    self.battery_pct = int(msg.battery_remaining)
                if msg.voltage_battery > 0:
                    self.voltage_v = round(msg.voltage_battery / 1000.0, 2)
            elif mtype == "SYSTEM_TIME":
                # M6: Kopplung zwischen PC-Monotonic-Uhr und Drohnen-Boot-Uhr (elapsedRealtime)
                boot_ms = int(getattr(msg, "time_boot_ms", 0) or 0)
                if boot_ms > 0:
                    self.drone_boot_offset_ms = round(time.monotonic() * 1000.0 - boot_ms, 1)
            elif mtype == "ATTITUDE":
                boot_ms = int(getattr(msg, "time_boot_ms", 0) or 0)
                if boot_ms > 0:
                    self.last_attitude_boot_ms = boot_ms
                yaw_rad = getattr(msg, "yaw", None)
                if yaw_rad is not None:
                    self.heading_deg = round((math.degrees(float(yaw_rad)) + 360.0) % 360.0, 1)
            elif mtype == "GPS_RAW_INT":
                self.gps_satellites = int(getattr(msg, "satellites_visible", 0) or 0)
                eph = int(getattr(msg, "eph", 9999) or 9999)
                self.gps_hdop = round(eph / 100.0, 2) if eph < 9999 else 99.9
            elif mtype == "HOME_POSITION":
                h_lat = round(msg.latitude / 1e7, 6)
                h_lon = round(msg.longitude / 1e7, 6)
                self.safety.set_home(h_lat, h_lon)
            elif mtype == "GLOBAL_POSITION_INT":
                self.lat = round(msg.lat / 1e7, 6)
                self.lon = round(msg.lon / 1e7, 6)
                self.rel_alt_m = round(msg.relative_alt / 1000.0, 2)
                self.safety.update_home_if_needed(self.lat, self.lon)
                if msg.hdg != 65535:
                    self.heading_deg = round(msg.hdg / 100.0, 1)
            elif mtype == "VFR_HUD":
                if self.rel_alt_m is None:
                    self.rel_alt_m = round(float(msg.alt), 2)
                self.heading_deg = round(float(msg.heading), 1)
            elif mtype == "DISTANCE_SENSOR":
                # M5/HN4: Standard MAVLink DISTANCE_SENSOR inkl. max_distance + 1 = freie Sicht!
                cur_cm = int(getattr(msg, "current_distance", 0) or 0)
                min_cm = int(getattr(msg, "min_distance", 10) or 10)
                max_cm = int(getattr(msg, "max_distance", 3000) or 3000)
                orient = int(getattr(msg, "orientation", 0) or 0)
                now_s = time.monotonic()
                if cur_cm == max_cm + 1:
                    # Sensor gesund & kein Hindernis in Reichweite -> Maximalreichweite als frischen Messwert setzen!
                    dist_m = round(max_cm / 100.0, 2)
                elif min_cm <= cur_cm <= max_cm and cur_cm > 0:
                    dist_m = round(cur_cm / 100.0, 2)
                else:
                    dist_m = None
                if dist_m is not None:
                    if orient == 25:  # MAV_SENSOR_ROTATION_PITCH_270 (Downward Ultrasonic 0.1..8m)
                        self.downward_ultrasonic_m = dist_m
                        self.downward_ultrasonic_ts = now_s
                    elif orient == 0:  # MAV_SENSOR_ROTATION_NONE (Forward Stereo 0.7..30m)
                        self.front_stereo_m = dist_m
                        self.front_stereo_ts = now_s
            elif mtype == "OBSTACLE_DISTANCE":
                # M5: Sektor-genaue 4 Front-Stereo-Sektoren von RosettaDrone (-22.5°..+22.5°)
                dists = list(getattr(msg, "distances", []) or [])
                min_cm = int(getattr(msg, "min_distance", 70) or 70)
                max_cm = int(getattr(msg, "max_distance", 3000) or 3000)
                now_s = time.monotonic()
                parsed: List[Optional[float]] = []
                valid_vals: List[float] = []
                for idx in range(4):
                    raw_cm = int(dists[idx]) if idx < len(dists) else 65535
                    if raw_cm == 65535 or raw_cm <= 0:
                        parsed.append(None)
                    elif raw_cm == max_cm + 1:
                        v = round(max_cm / 100.0, 2)
                        parsed.append(v)
                        valid_vals.append(v)
                    elif min_cm <= raw_cm <= max_cm:
                        v = round(raw_cm / 100.0, 2)
                        parsed.append(v)
                        valid_vals.append(v)
                    else:
                        parsed.append(None)
                self.front_obstacle_sectors_m = parsed
                if valid_vals:
                    self.front_stereo_m = min(valid_vals)
                    self.front_stereo_ts = now_s
            elif mtype == "MOUNT_ORIENTATION":
                # Echtes Live-Gimbal-Pitch-Feedback (20 Hz, M8) inkl. Boot-Zeitstempel (M6)
                boot_ms = int(getattr(msg, "time_boot_ms", 0) or 0)
                if boot_ms > 0:
                    self.last_gimbal_boot_ms = boot_ms
                pitch = getattr(msg, "pitch", None)
                if pitch is not None and not np.isnan(float(pitch)):
                    self.gimbal_pitch_deg = round(max(-90.0, min(30.0, float(pitch))), 1)
            elif mtype == "PARAM_VALUE":
                # M2: Bestätigte RosettaDrone-Parameter (RD_MAX_HSPD/VSPD/YAWR) zurücklesen
                pid = getattr(msg, "param_id", "")
                if isinstance(pid, bytes):
                    pid = pid.decode("ascii", errors="ignore")
                pid = str(pid).rstrip("\x00").strip()
                if pid.startswith("RD_"):
                    self.rosetta_params[pid] = round(float(getattr(msg, "param_value", 0.0)), 3)
            elif mtype == "STATUSTEXT":
                # M4 & M5: Piloten-Übernahme, PC-Watchdog & DJI-Autobremse auswerten!
                txt = getattr(msg, "text", "")
                if isinstance(txt, bytes):
                    txt = txt.decode("utf-8", errors="ignore")
                txt = str(txt).rstrip("\x00").strip()
                if txt.startswith("RD_PILOT_OVERRIDE_CLEAR"):
                    self.pilot_override_active = False
                elif txt.startswith("RD_PILOT_OVERRIDE"):
                    self.pilot_override_active = True
                    self.pilot_override_ts = time.monotonic()
                    fire_override_cb = True
                elif txt.startswith("RD_DJI_BRAKING:1"):
                    self.dji_is_braking = True
                elif txt.startswith("RD_DJI_BRAKING:0"):
                    self.dji_is_braking = False
                elif txt.startswith("RD_WATCHDOG_TIMEOUT"):
                    logger.warning("RosettaDrone M1 PC-Watchdog ausgelöst: %s", txt)

        if sync_limits_now:
            self.sync_rosetta_limits()
        if fire_override_cb and self._on_pilot_override_cb is not None:
            try:
                self._on_pilot_override_cb("pilot_override")
            except Exception:
                pass

    def _mavlink_loop(self) -> None:
        conn_str = f"udpin:0.0.0.0:{self.mavlink_port}"
        try:
            self.mav = mavutil.mavlink_connection(conn_str)
            logger.info("RosettaDrone MAVLink-Brücke lauscht auf %s", conn_str)
        except Exception as exc:
            with self.lock:
                self.mav_error = f"Port {self.mavlink_port} Fehler: {exc}"
            logger.error("MAVLink-Start fehlgeschlagen: %s", exc)
            return

        while self.running:
            try:
                self._send_gcs_heartbeat_if_due()
                msg = self.mav.recv_match(blocking=True, timeout=0.5)
                if msg is None:
                    continue
                self._handle_mavlink_msg(msg)
            except Exception as exc:
                logger.debug("MAVLink-Lesefehler: %s", exc)
                time.sleep(0.2)

    def _video_loop(self) -> None:
        """
        Empfängt RosettaDrones RTP/H.264-Videostream (Payload 96, UDP 5600)
        direkt in Python (umgeht Windows-Firewall-Blockaden für ffmpeg.exe),
        entpackt RFC-6184 RTP-Pakete (Single NAL, STAP-A, FU-A) zu Annex-B H.264
        und dekodiert über FFmpeg stdin->stdout zu Live-JPEG-Frames.
        """
        ffmpeg_bin = shutil.which("ffmpeg")

        while self.running and self.video_enabled:
            with self.lock:
                url = self.video_url
            if not url:
                time.sleep(1.0)
                continue

            if url.startswith("udp://") and ffmpeg_bin is not None:
                try:
                    port = int(url.rsplit(":", 1)[-1].split("?")[0])
                except Exception:
                    port = 5600

                sock = None
                proc = None
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("0.0.0.0", port))
                    sock.settimeout(1.0)

                    cmd = [
                        ffmpeg_bin,
                        "-loglevel", "error",
                        "-fflags", "nobuffer+discardcorrupt",
                        "-flags", "low_delay",
                        "-err_detect", "ignore_err",
                        "-probesize", "32768",
                        "-analyzeduration", "200000",
                        "-f", "h264",
                        "-i", "pipe:0",
                        "-vf", "scale=1280:-2",
                        "-f", "image2pipe",
                        "-vcodec", "mjpeg",
                        "-q:v", "5",
                        "pipe:1",
                    ]
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                    )
                    with self.lock:
                        self._ffmpeg_proc = proc
                        self._video_reset_requested = False
                        init_sps = self._cached_sps
                        init_pps = self._cached_pps

                    start_code = b"\x00\x00\x00\x01"
                    if init_sps and init_pps:
                        try:
                            proc.stdin.write(start_code + init_sps + start_code + init_pps)
                        except Exception:
                            pass

                    def _reader() -> None:
                        buf = bytearray()
                        while self.running and self.video_enabled and proc.poll() is None:
                            chunk = proc.stdout.read(8192)
                            if not chunk:
                                break
                            buf.extend(chunk)
                            while True:
                                start = buf.find(b"\xff\xd8")
                                if start == -1:
                                    if len(buf) > 1024 * 1024:
                                        buf.clear()
                                    break
                                end = buf.find(b"\xff\xd9", start + 2)
                                if end == -1:
                                    if start > 0:
                                        del buf[:start]
                                    break
                                jpeg = bytes(buf[start : end + 2])
                                del buf[: end + 2]
                                with self.lock:
                                    self.latest_jpeg = jpeg
                                    self.video_connected = True
                                    self.last_frame_time = time.monotonic()
                                    self.frame_seq += 1
                                with self._frame_cond:
                                    self._frame_cond.notify_all()

                    reader_t = threading.Thread(target=_reader, daemon=True)
                    reader_t.start()

                    session_start = time.monotonic()
                    session_pkts = 0
                    fu_buf = bytearray()
                    fu_active = False
                    last_rtp_seq: Optional[int] = None

                    def _emit_nal(nal_bytes: bytes) -> bool:
                        if not nal_bytes:
                            return True
                        ntype = nal_bytes[0] & 0x1F
                        if ntype == 7:
                            with self.lock:
                                self._cached_sps = nal_bytes
                        elif ntype == 8:
                            with self.lock:
                                self._cached_pps = nal_bytes

                        chunk_out = bytearray()
                        if ntype == 5:
                            # Vor jedem IDR-Keyframe SPS+PPS injizieren -> sofortiger Decode nach Reconnect!
                            with self.lock:
                                sps = self._cached_sps
                                pps = self._cached_pps
                            if sps and pps:
                                chunk_out.extend(start_code)
                                chunk_out.extend(sps)
                                chunk_out.extend(start_code)
                                chunk_out.extend(pps)
                        chunk_out.extend(start_code)
                        chunk_out.extend(nal_bytes)
                        try:
                            proc.stdin.write(chunk_out)
                            return True
                        except Exception:
                            return False

                    while self.running and self.video_enabled and proc.poll() is None:
                        now_t = time.monotonic()
                        with self.lock:
                            last_ft = self.last_frame_time
                            reset_req = self._video_reset_requested
                            if last_ft > 0 and (now_t - last_ft) > 3.5:
                                self.video_connected = False
                        if reset_req:
                            logger.info("Manueller Video-Reset angefordert -> FFmpeg wird neu gestartet.")
                            break
                        if (
                            session_pkts > 80
                            and (now_t - session_start) > 7.0
                            and (now_t - last_ft) > 6.0
                        ):
                            logger.warning("FFmpeg Video-Stall (>6s kein Frame trotz UDP) -> Auto-Neustart.")
                            break

                        try:
                            data, _ = sock.recvfrom(65535)
                        except socket.timeout:
                            if session_pkts > 20 and last_ft > session_start and (time.monotonic() - last_ft) > 8.0:
                                logger.info("UDP-Video pausiert (>8s) -> FFmpeg-Decoder für sauberen Reconnect zurückgesetzt.")
                                break
                            continue
                        if len(data) <= 12:
                            continue
                        session_pkts += 1
                        with self.lock:
                            self.udp_video_packets += 1
                            self.last_udp_packet_time = time.monotonic()

                        rtp_seq = int.from_bytes(data[2:4], "big")
                        if last_rtp_seq is not None and ((last_rtp_seq + 1) & 0xFFFF) != rtp_seq:
                            # Paketverlust erkannt -> laufendes kaputtes FU-A sauber verwerfen
                            fu_buf.clear()
                            fu_active = False
                        last_rtp_seq = rtp_seq

                        # RTP-Header überspringen (inkl. CSRC & Extension)
                        csrc_count = data[0] & 0x0F
                        offset = 12 + csrc_count * 4
                        if data[0] & 0x10:  # Extension bit
                            if len(data) < offset + 4:
                                continue
                            ext_len = int.from_bytes(data[offset + 2 : offset + 4], "big")
                            offset += 4 + ext_len * 4
                        if offset >= len(data):
                            continue

                        payload = data[offset:]
                        nal_hdr = payload[0]
                        nal_type = nal_hdr & 0x1F

                        if 1 <= nal_type <= 23:
                            fu_buf.clear()
                            fu_active = False
                            if not _emit_nal(payload):
                                break
                        elif nal_type == 24:  # STAP-A (z.B. SPS + PPS)
                            fu_buf.clear()
                            fu_active = False
                            idx = 1
                            plen = len(payload)
                            ok_write = True
                            while idx + 2 <= plen:
                                sz = int.from_bytes(payload[idx : idx + 2], "big")
                                idx += 2
                                if idx + sz <= plen:
                                    if not _emit_nal(payload[idx : idx + sz]):
                                        ok_write = False
                                        break
                                idx += sz
                            if not ok_write:
                                break
                        elif nal_type == 28 and len(payload) >= 2:  # FU-A sauber zusammensetzen
                            fu_hdr = payload[1]
                            is_start = bool(fu_hdr & 0x80)
                            is_end = bool(fu_hdr & 0x40)
                            if is_start:
                                fu_buf.clear()
                                rec_nal = (nal_hdr & 0xE0) | (fu_hdr & 0x1F)
                                fu_buf.append(rec_nal)
                                fu_buf.extend(payload[2:])
                                fu_active = True
                            elif fu_active:
                                fu_buf.extend(payload[2:])
                            if is_end and fu_active:
                                nal_done = bytes(fu_buf)
                                fu_buf.clear()
                                fu_active = False
                                if not _emit_nal(nal_done):
                                    break
                except Exception as exc:
                    logger.warning("RTP-Video Fehler: %s", exc)
                finally:
                    if sock is not None:
                        try:
                            sock.close()
                        except Exception:
                            pass
                    if proc is not None and proc.poll() is None:
                        try:
                            proc.stdin.close()
                        except Exception:
                            pass
                        proc.terminate()
                        try:
                            proc.wait(timeout=2)
                        except Exception:
                            proc.kill()
                    with self.lock:
                        self.video_connected = False
                    time.sleep(1.0)
                continue

            # Fallback für RTSP/HTTP-Streams über OpenCV
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                with self.lock:
                    self.video_connected = False
                time.sleep(2.0)
                continue

            with self.lock:
                self.video_connected = True

            try:
                while self.running and self.video_enabled:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    h, w = frame.shape[:2]
                    if w > 1280:
                        scale = 1280.0 / w
                        frame = cv2.resize(frame, (1280, int(h * scale)))
                    ok_enc, buf = cv2.imencode(
                        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                    )
                    if ok_enc:
                        with self.lock:
                            self.latest_jpeg = buf.tobytes()
                            self.last_frame_time = time.monotonic()
            finally:
                cap.release()
                with self.lock:
                    self.video_connected = False
                time.sleep(1.0)

    def get_status(self) -> Dict[str, Any]:
        with self.lock:
            now = time.monotonic()
            age = round(now - self.last_heartbeat, 1) if self.last_heartbeat > 0 else None
            connected = age is not None and age < 5.0
            airsim_telem = (
                self.airsim.get_telemetry()
                if (not connected and self.airsim is not None and self.airsim.is_connected())
                else None
            )
            # Einheitliche Distanzsensoren (Mavic Pro Hardware via Rosetta ODER AirSim Digital Twin)
            hw_ultra = (
                self.downward_ultrasonic_m
                if (connected and (now - self.downward_ultrasonic_ts) < 0.8)
                else (airsim_telem.get("downward_ultrasonic_m") if airsim_telem else None)
            )
            hw_front_stereo = (
                self.front_stereo_m
                if (connected and (now - self.front_stereo_ts) < 0.6)
                else (airsim_telem.get("front_stereo_m") if airsim_telem else None)
            )
            ai_front = (
                self.depth_estimator.get_center_dist_m(max_age_s=0.30)
                if self.depth_estimator is not None
                else None
            )
            # Sicherheits-Fusion: konservatives Minimum aus Hardware-Front-Stereo & kalibrierter AI-Tiefe
            if hw_front_stereo is not None and ai_front is not None:
                fused_front = round(min(float(hw_front_stereo), float(ai_front)), 2)
            elif hw_front_stereo is not None:
                fused_front = round(float(hw_front_stereo), 2)
            else:
                fused_front = ai_front

            return {
                "connected": connected or (airsim_telem is not None),
                "airsim_connected": airsim_telem is not None,
                "sim_realism": bool(airsim_telem.get("sim_realism", False)) if airsim_telem else False,
                "wind_mps": float(airsim_telem.get("wind_mps", 0.0)) if airsim_telem else 0.0,
                "airsim_collided": bool(airsim_telem.get("collided", False)) if airsim_telem else False,
                "airsim_collision_object": airsim_telem.get("collision_object", "") if airsim_telem else "",
                "airsim_collision_count": int(airsim_telem.get("collision_count", 0)) if airsim_telem else 0,
                "sim_level": airsim_telem.get("sim_level") if airsim_telem else None,
                "local_ip": self.local_ip,
                "mavlink_port": self.mavlink_port,
                "last_heartbeat_age_s": age,
                "flight_mode": (
                    self.flight_mode
                    if connected
                    else ("AIRSIM_3D" if airsim_telem is not None else "GETRENNT")
                ),
                "armed": self.armed if connected else (airsim_telem["armed"] if airsim_telem else False),
                "battery_pct": self.battery_pct if connected else (airsim_telem.get("battery_pct", 100.0) if airsim_telem else self.battery_pct),
                "voltage_v": self.voltage_v,
                "rel_alt_m": self.rel_alt_m if connected else (airsim_telem["alt_m"] if airsim_telem else self.rel_alt_m),
                "heading_deg": self.heading_deg if connected else (airsim_telem["yaw_deg"] if airsim_telem else self.heading_deg),
                "lat": self.lat if connected else (airsim_telem.get("lat", 47.641468) if airsim_telem else self.lat),
                "lon": self.lon if connected else (airsim_telem.get("lon", -122.140165) if airsim_telem else self.lon),
                "gps_satellites": self.gps_satellites if connected else (airsim_telem.get("gps_satellites", 12) if airsim_telem else 0),
                "gps_hdop": self.gps_hdop if connected else (airsim_telem.get("gps_hdop", 1.1) if airsim_telem else 99.9),
                "gimbal_pitch_deg": self.gimbal_pitch_deg if connected else (airsim_telem["gimbal_pitch_deg"] if airsim_telem else self.gimbal_pitch_deg),
                "downward_ultrasonic_m": hw_ultra,
                "front_stereo_m": hw_front_stereo,
                "front_obstacle_sectors_m": list(self.front_obstacle_sectors_m),
                "front_dist_m": fused_front,
                "pilot_override_active": bool(
                    self.pilot_override_active and (now - self.pilot_override_ts) < 6.0
                ),
                "dji_is_braking": self.dji_is_braking,
                "rosetta_params": dict(self.rosetta_params),
                "drone_boot_offset_ms": self.drone_boot_offset_ms,
                "depth_ai_zones": (
                    self.depth_estimator.get_zones() if self.depth_estimator is not None else None
                ),
                "sim_zoom": round(self.sim_zoom, 2),
                "is_moving": self.is_moving,
                "watchdog_hover_count": self.watchdog_hover_count,
                "flight_commands_enabled": self.flight_commands_enabled,
                "safety_brakes": self.safety.brake_events_count,
                "flight_profile": self.safety.flight_profile,
                "flight_profile_info": self.safety.get_profile_info(),
                "video_enabled": self.video_enabled,
                "video_url": self.video_url,
                "video_connected": (
                    (self.last_frame_time > 0 and (now - self.last_frame_time) < 3.5)
                    or (airsim_telem is not None)
                ),
                "last_frame_age_s": round(now - self.last_frame_time, 1) if self.last_frame_time > 0 else None,
                "last_udp_age_s": round(now - self.last_udp_packet_time, 1) if self.last_udp_packet_time > 0 else None,
                "udp_video_packets": self.udp_video_packets,
                "has_video_frame": (self.latest_jpeg is not None) or (airsim_telem is not None),
                "error": self.mav_error,
            }

    def reset_sim(self) -> Dict[str, Any]:
        """Setzt NUR den AirSim-Simulator sauber auf die kollisionsfreie Startposition zurück (auf echter Mavic Pro gesperrt!)."""
        st = self.get_status()
        if not st.get("airsim_connected") or self.airsim is None:
            return {"ok": False, "error": "Sim-Reset ist nur im AirSim-Simulator verfügbar (auf echter DJI Mavic Pro gesperrt!)."}
        with self.lock:
            self.safety.home_lat = None
            self.safety.home_lon = None
        return self.airsim.reset_sim()

    def reset_video(self) -> Dict[str, Any]:
        """Setzt den FFmpeg-Video-Decoder sofort sauber neu auf (ohne den Server neu zu starten)."""
        with self.lock:
            self._video_reset_requested = True
            self.video_connected = False
            proc = self._ffmpeg_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        return {"ok": True, "message": "Video-Decoder wird neu gestartet..."}

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self.lock:
            return self.latest_jpeg

    def wait_for_next_jpeg(self, last_seq: int, timeout: float = 1.0) -> tuple[int, Optional[bytes]]:
        with self._frame_cond:
            if self.frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
        with self.lock:
            return self.frame_seq, self.latest_jpeg

    def get_latest_b64(self) -> Optional[str]:
        jpeg = self.get_latest_jpeg()
        if not jpeg:
            return None
        return base64.b64encode(jpeg).decode("ascii")
