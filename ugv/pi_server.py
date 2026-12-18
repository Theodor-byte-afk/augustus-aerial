#!/usr/bin/env python3
"""
MasterPi Server (Meilenstein 1: Hardware & Brücke)
Läuft auf dem Raspberry Pi des Hiwonder MasterPi.

Funktionen:
- MJPEG-Kamera-Stream (320x240) unter /video_feed
- HTTP-Steuerungs-API für Mecanum-Räder (/cmd/move, /cmd/stop) und Greifarm (/cmd/arm)
- Hardware-Watchdog: Stoppt die Motoren automatisch, wenn keine Steuerbefehle mehr ankommen
- Automatischer Simulations-Modus (Mock), falls kein HiwonderSDK oder keine Kamera vorhanden ist
"""

import argparse
import logging
import threading
import time
from typing import Dict, Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("pi_server")

# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
CAMERA_FPS = 20
JPEG_QUALITY = 75
WATCHDOG_TIMEOUT_SEC = 0.6  # Motoren stoppen nach 600ms ohne Befehl

# Standard-Servopositionen für den MasterPi-Greifarm (Pulsweite 500–2500)
DEFAULT_ARM_SERVOS: Dict[int, int] = {
    1: 1500,  # Greifer (1500 = neutral, ~1000 = offen, ~2000 = zu)
    3: 1500,  # Handgelenk / Pitch
    4: 1500,  # Ellbogen
    5: 1500,  # Schulter
    6: 1500,  # Basis-Rotation
}


# ---------------------------------------------------------------------------
# Hardware-Abstraktion (Hiwonder MasterPi SDK + Mock-Fallback)
# ---------------------------------------------------------------------------
class MasterPiHardware:
    """Kapselt Motoren (Mecanum) und Arm-Servos mit automatischem Mock-Fallback."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.mock_mode = False
        self.board = None
        self.chassis = None

        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0
        self.servos: Dict[int, int] = dict(DEFAULT_ARM_SERVOS)
        self.last_move_time = 0.0
        self.watchdog_triggered = False

        try:
            import HiwonderSDK.Board as Board  # type: ignore
            import HiwonderSDK.mecanum as mecanum  # type: ignore

            self.board = Board
            self.chassis = mecanum.MecanumChassis()
            logger.info("HiwonderSDK erfolgreich geladen (Echtbetrieb).")
        except ImportError:
            self.mock_mode = True
            logger.warning(
                "HiwonderSDK nicht gefunden -> Starte im Simulations-/Mock-Modus."
            )

    def move(self, vx: float, vy: float, omega: float) -> None:
        """
        Steuert das Mecanum-Fahrwerk.
        vx: Vorwärts/Rückwärts (-1.0 bis 1.0)
        vy: Seitwärts Links/Rechts (-1.0 bis 1.0)
        omega: Drehung Links/Rechts (-1.0 bis 1.0)
        """
        vx = max(-1.0, min(1.0, float(vx)))
        vy = max(-1.0, min(1.0, float(vy)))
        omega = max(-1.0, min(1.0, float(omega)))

        with self.lock:
            self.vx = vx
            self.vy = vy
            self.omega = omega
            self.last_move_time = time.monotonic()
            self.watchdog_triggered = False

            if not self.mock_mode and self.chassis is not None:
                # Hiwonder MecanumChassis erwartet Geschwindigkeit (mm/s), Richtung (Grad), Drehrate
                speed = int(min(1.0, (vx**2 + vy**2) ** 0.5) * 100)
                if speed == 0 and abs(omega) < 1e-3:
                    self.chassis.set_velocity(0, 0, 0)
                else:
                    import math

                    direction = math.degrees(math.atan2(vx, vy)) if speed > 0 else 0
                    if direction < 0:
                        direction += 360
                    angular_rate = omega * 0.5
                    self.chassis.set_velocity(speed, direction, angular_rate)
            else:
                logger.debug(
                    "[MOCK] move(vx=%.2f, vy=%.2f, omega=%.2f)", vx, vy, omega
                )

    def stop_motors(self, from_watchdog: bool = False) -> None:
        """Stoppt alle 4 Räder sofort."""
        with self.lock:
            was_moving = (
                abs(self.vx) > 1e-3 or abs(self.vy) > 1e-3 or abs(self.omega) > 1e-3
            )
            self.vx = 0.0
            self.vy = 0.0
            self.omega = 0.0
            if from_watchdog:
                self.watchdog_triggered = True

            if not self.mock_mode and self.chassis is not None:
                self.chassis.set_velocity(0, 0, 0)

            if from_watchdog and was_moving:
                logger.warning("WATCHDOG: Keine Befehle erhalten -> Motoren gestoppt!")

    def set_servo(self, servo_id: int, pulse: int, duration_ms: int = 300) -> int:
        """Bewegt einen einzelnen Arm-Servo auf eine Pulsweite (500–2500)."""
        pulse = max(500, min(2500, int(pulse)))
        duration_ms = max(50, min(3000, int(duration_ms)))

        with self.lock:
            self.servos[servo_id] = pulse
            if not self.mock_mode and self.board is not None:
                self.board.setPWMServoPulse(servo_id, pulse, duration_ms)
            else:
                logger.debug(
                    "[MOCK] set_servo(id=%d, pulse=%d, duration=%dms)",
                    servo_id,
                    pulse,
                    duration_ms,
                )
            return pulse

    def move_servo_delta(self, servo_id: int, delta: int, duration_ms: int = 150) -> int:
        """Ändert einen Servo relativ zur aktuellen Position."""
        with self.lock:
            current = self.servos.get(servo_id, 1500)
        return self.set_servo(servo_id, current + delta, duration_ms)

    def arm_home(self) -> Dict[int, int]:
        """Fährt alle Arm-Servos in die Grundstellung."""
        for sid, pulse in DEFAULT_ARM_SERVOS.items():
            self.set_servo(sid, pulse, duration_ms=500)
        return dict(self.servos)

    def get_status(self) -> dict:
        with self.lock:
            return {
                "mock_mode": self.mock_mode,
                "vx": self.vx,
                "vy": self.vy,
                "omega": self.omega,
                "servos": dict(self.servos),
                "watchdog_triggered": self.watchdog_triggered,
                "last_cmd_age_ms": (
                    int((time.monotonic() - self.last_move_time) * 1000)
                    if self.last_move_time > 0
                    else None
                ),
            }


# ---------------------------------------------------------------------------
# Kamera-Thread (320x240 MJPEG-Quelle)
# ---------------------------------------------------------------------------
class CameraStream:
    """Liest kontinuierlich Frames in 320x240 (oder erzeugt ein Testbild im Mock-Modus)."""

    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = camera_index
        self.lock = threading.Lock()
        self.latest_jpeg: Optional[bytes] = None
        self.running = False
        self.mock_camera = False
        self.fps = 0.0
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _capture_loop(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
            logger.info(
                "Kamera %d geöffnet (%dx%d @ %d FPS).",
                self.camera_index,
                FRAME_WIDTH,
                FRAME_HEIGHT,
                CAMERA_FPS,
            )
        else:
            self.mock_camera = True
            logger.warning(
                "Keine Kamera an Index %d gefunden -> Verwende Testbild-Generator.",
                self.camera_index,
            )

        frame_count = 0
        fps_timer = time.monotonic()
        interval = 1.0 / CAMERA_FPS

        try:
            while self.running:
                t0 = time.monotonic()

                if not self.mock_camera:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.05)
                        continue
                    if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
                else:
                    frame = self._generate_mock_frame(frame_count)

                ok, encoded = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
                )
                if ok:
                    with self.lock:
                        self.latest_jpeg = encoded.tobytes()

                frame_count += 1
                now = time.monotonic()
                if now - fps_timer >= 1.0:
                    self.fps = frame_count / (now - fps_timer)
                    frame_count = 0
                    fps_timer = now

                sleep_time = interval - (time.monotonic() - t0)
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            if cap.isOpened():
                cap.release()

    @staticmethod
    def _generate_mock_frame(counter: int) -> np.ndarray:
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        frame[:] = (28, 32, 40)
        # Beweglicher Indikator-Balken, damit man sieht, dass der Stream flüssig läuft
        x = int((time.monotonic() * 90) % FRAME_WIDTH)
        cv2.line(frame, (x, 0), (x, FRAME_HEIGHT), (0, 180, 255), 2)
        cv2.putText(
            frame,
            "MASTERPI MOCK CAM 320x240",
            (18, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            time.strftime("%H:%M:%S"),
            (110, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (100, 255, 140),
            1,
            cv2.LINE_AA,
        )
        return frame

    def get_jpeg(self) -> Optional[bytes]:
        with self.lock:
            return self.latest_jpeg


# ---------------------------------------------------------------------------
# Watchdog-Thread
# ---------------------------------------------------------------------------
def watchdog_loop(hw: MasterPiHardware, stop_event: threading.Event) -> None:
    logger.info("Watchdog gestartet (Timeout: %.2fs).", WATCHDOG_TIMEOUT_SEC)
    while not stop_event.is_set():
        if hw.last_move_time > 0:
            age = time.monotonic() - hw.last_move_time
            if age > WATCHDOG_TIMEOUT_SEC:
                hw.stop_motors(from_watchdog=True)
        stop_event.wait(0.1)


# ---------------------------------------------------------------------------
# Flask-App & Routen
# ---------------------------------------------------------------------------
app = Flask(__name__)
hw = MasterPiHardware()
cam = CameraStream()


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            jpeg = cam.get_jpeg()
            if jpeg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            time.sleep(1.0 / CAMERA_FPS)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/cmd/move", methods=["POST"])
def cmd_move():
    data = request.get_json(silent=True) or {}
    vx = float(data.get("vx", 0.0))
    vy = float(data.get("vy", 0.0))
    omega = float(data.get("omega", 0.0))
    hw.move(vx, vy, omega)
    return jsonify({"ok": True, "vx": vx, "vy": vy, "omega": omega})


@app.route("/cmd/stop", methods=["POST"])
def cmd_stop():
    hw.stop_motors(from_watchdog=False)
    return jsonify({"ok": True})


@app.route("/cmd/arm", methods=["POST"])
def cmd_arm():
    data = request.get_json(silent=True) or {}
    action = data.get("action")

    if action == "home":
        servos = hw.arm_home()
        return jsonify({"ok": True, "servos": servos})
    if action == "gripper_open":
        pulse = hw.set_servo(1, 1000, duration_ms=300)
        return jsonify({"ok": True, "servo_id": 1, "pulse": pulse})
    if action == "gripper_close":
        pulse = hw.set_servo(1, 2000, duration_ms=300)
        return jsonify({"ok": True, "servo_id": 1, "pulse": pulse})
    if action == "delta":
        servo_id = int(data.get("servo_id", 1))
        delta = int(data.get("delta", 0))
        pulse = hw.move_servo_delta(servo_id, delta)
        return jsonify({"ok": True, "servo_id": servo_id, "pulse": pulse})

    # Direkte Servo-Ansteuerung
    if "servo_id" in data and "pulse" in data:
        servo_id = int(data["servo_id"])
        pulse = int(data["pulse"])
        duration_ms = int(data.get("duration_ms", 300))
        new_pulse = hw.set_servo(servo_id, pulse, duration_ms)
        return jsonify({"ok": True, "servo_id": servo_id, "pulse": new_pulse})

    return jsonify({"ok": False, "error": "Ungültiger Arm-Befehl"}), 400


@app.route("/status", methods=["GET"])
def status():
    st = hw.get_status()
    st["camera_fps"] = round(cam.fps, 1)
    st["mock_camera"] = cam.mock_camera
    st["resolution"] = f"{FRAME_WIDTH}x{FRAME_HEIGHT}"
    return jsonify(st)


def main() -> None:
    parser = argparse.ArgumentParser(description="MasterPi Server (Meilenstein 1)")
    parser.add_argument("--host", default="0.0.0.0", help="Bind-Adresse (Standard: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=5000, help="Port (Standard: 5000)")
    parser.add_argument("--camera", type=int, default=0, help="Kamera-Index (Standard: 0)")
    args = parser.parse_args()

    cam.camera_index = args.camera
    cam.start()

    stop_event = threading.Event()
    wd_thread = threading.Thread(
        target=watchdog_loop, args=(hw, stop_event), daemon=True
    )
    wd_thread.start()

    try:
        logger.info("Starte pi_server auf http://%s:%d ...", args.host, args.port)
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        stop_event.set()
        hw.stop_motors()
        cam.stop()


if __name__ == "__main__":
    main()
