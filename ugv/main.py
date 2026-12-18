#!/usr/bin/env python3
"""
MasterPi PC-Client / Grundgerüst (Meilenstein 1: Hardware & Brücke)
Läuft auf dem PC.

Funktionen:
- Empfängt den 320x240 MJPEG-Stream vom pi_server.py in einen Thread-sicheren FrameBuffer
  (dieser Buffer dient in Meilenstein 2 direkt als Eingang für nomad_driver.py)
- Tastatursteuerung für Mecanum-Räder (WASD/QE/Space) und Greifarm (O/C/I/K/J/L/H)
- Live-Anzeige mit HUD-Overlay
"""

import argparse
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import requests


# ---------------------------------------------------------------------------
# Thread-sicherer Kamera-Buffer (Schnittstelle für Meilenstein 2: NoMaD)
# ---------------------------------------------------------------------------
class FrameBuffer:
    """Hält immer das aktuellste 320x240-Frame aus dem MJPEG-Stream bereit."""

    def __init__(self, stream_url: str) -> None:
        self.stream_url = stream_url
        self.lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.connected = False
        self.fps = 0.0
        self.running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.running = True
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _stream_loop(self) -> None:
        while self.running:
            try:
                with requests.get(self.stream_url, stream=True, timeout=5) as resp:
                    resp.raise_for_status()
                    self.connected = True
                    buf = b""
                    frames = 0
                    t0 = time.monotonic()

                    for chunk in resp.iter_content(chunk_size=4096):
                        if not self.running:
                            break
                        buf += chunk
                        start = buf.find(b"\xff\xd8")
                        end = buf.find(b"\xff\xd9")
                        if start != -1 and end != -1 and end > start:
                            jpg = buf[start : end + 2]
                            buf = buf[end + 2 :]
                            img = cv2.imdecode(
                                np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR
                            )
                            if img is not None:
                                with self.lock:
                                    self.latest_frame = img
                                frames += 1
                                now = time.monotonic()
                                if now - t0 >= 1.0:
                                    self.fps = frames / (now - t0)
                                    frames = 0
                                    t0 = now
            except Exception:
                self.connected = False
                self.fps = 0.0
                time.sleep(1.0)

    def get_frame(self) -> Optional[np.ndarray]:
        with self.lock:
            return None if self.latest_frame is None else self.latest_frame.copy()


# ---------------------------------------------------------------------------
# HTTP-Client für pi_server.py
# ---------------------------------------------------------------------------
class MasterPiClient:
    """Sendet Fahr- und Armbefehle an pi_server.py."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.last_action_text = "Bereit"

    def move(self, vx: float, vy: float, omega: float) -> None:
        try:
            self.session.post(
                f"{self.base_url}/cmd/move",
                json={"vx": vx, "vy": vy, "omega": omega},
                timeout=0.3,
            )
            self.last_action_text = f"Move vx={vx:+.1f} vy={vy:+.1f} w={omega:+.1f}"
        except requests.RequestException:
            self.last_action_text = "Verbindungsfehler (/cmd/move)"

    def stop(self) -> None:
        try:
            self.session.post(f"{self.base_url}/cmd/stop", timeout=0.3)
            self.last_action_text = "STOP"
        except requests.RequestException:
            self.last_action_text = "Verbindungsfehler (/cmd/stop)"

    def arm_action(self, payload: dict, label: str) -> None:
        try:
            self.session.post(f"{self.base_url}/cmd/arm", json=payload, timeout=0.4)
            self.last_action_text = f"Arm: {label}"
        except requests.RequestException:
            self.last_action_text = "Verbindungsfehler (/cmd/arm)"


# ---------------------------------------------------------------------------
# HUD & Hauptschleife
# ---------------------------------------------------------------------------
def draw_hud(
    frame: np.ndarray,
    connected: bool,
    fps: float,
    action_text: str,
) -> np.ndarray:
    # 2x Skalierung (640x480) für angenehme Darstellung am PC
    display = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_NEAREST)

    # Statusleiste oben
    cv2.rectangle(display, (0, 0), (640, 34), (20, 20, 20), -1)
    status_color = (80, 255, 120) if connected else (80, 80, 255)
    status_str = f"ONLINE | {fps:.1f} FPS" if connected else "OFFLINE (verbinde...)"
    cv2.putText(
        display, status_str, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 1, cv2.LINE_AA
    )
    cv2.putText(
        display, action_text, (230, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA
    )

    # Tastenbelegung unten
    cv2.rectangle(display, (0, 435), (640, 480), (20, 20, 20), -1)
    cv2.putText(
        display,
        "Fahren: W/A/S/D | Drehen: Q/E | Stop: SPACE | Ende: ESC",
        (10, 453),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        "Arm: O=Greifer auf | C=Greifer zu | I/K=Pitch | J/L=Basis | H=Home",
        (10, 472),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (170, 210, 255),
        1,
        cv2.LINE_AA,
    )
    return display


def handle_key(key: int, client: MasterPiClient, speed: float) -> Tuple[bool, bool]:
    """
    Verarbeitet Tastatureingaben.
    Gibt (should_quit, sent_move_cmd) zurück.
    """
    if key == 27:  # ESC
        return True, False

    ch = chr(key).lower() if 0 <= key < 256 else ""

    # Mecanum-Räder
    if ch == "w":
        client.move(speed, 0.0, 0.0)
        return False, True
    if ch == "s":
        client.move(-speed, 0.0, 0.0)
        return False, True
    if ch == "a":
        client.move(0.0, -speed, 0.0)
        return False, True
    if ch == "d":
        client.move(0.0, speed, 0.0)
        return False, True
    if ch == "q":
        client.move(0.0, 0.0, -speed)
        return False, True
    if ch == "e":
        client.move(0.0, 0.0, speed)
        return False, True
    if ch == " ":
        client.stop()
        return False, False

    # Greifarm
    if ch == "o":
        client.arm_action({"action": "gripper_open"}, "Greifer AUF")
    elif ch == "c":
        client.arm_action({"action": "gripper_close"}, "Greifer ZU")
    elif ch == "i":
        client.arm_action({"action": "delta", "servo_id": 3, "delta": 80}, "Pitch +")
    elif ch == "k":
        client.arm_action({"action": "delta", "servo_id": 3, "delta": -80}, "Pitch -")
    elif ch == "j":
        client.arm_action({"action": "delta", "servo_id": 6, "delta": 80}, "Basis Links")
    elif ch == "l":
        client.arm_action({"action": "delta", "servo_id": 6, "delta": -80}, "Basis Rechts")
    elif ch == "h":
        client.arm_action({"action": "home"}, "Home")

    return False, False


def main() -> None:
    parser = argparse.ArgumentParser(description="MasterPi PC-Client (Meilenstein 1)")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:5000",
        help="Basis-URL des pi_server (z.B. http://192.168.1.50:5000)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.6,
        help="Fahrgeschwindigkeit 0.1 bis 1.0 (Standard: 0.6)",
    )
    args = parser.parse_args()

    client = MasterPiClient(args.url)
    frame_buffer = FrameBuffer(f"{args.url.rstrip('/')}/video_feed")
    frame_buffer.start()

    window_name = "MasterPi Control - Meilenstein 1"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    placeholder = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.putText(
        placeholder,
        "Warte auf Video-Stream...",
        (40, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    try:
        while True:
            frame = frame_buffer.get_frame()
            if frame is None:
                frame = placeholder

            display = draw_hud(
                frame,
                frame_buffer.connected,
                frame_buffer.fps,
                client.last_action_text,
            )
            cv2.imshow(window_name, display)

            key = cv2.waitKey(30) & 0xFF
            if key != 255:
                should_quit, _ = handle_key(key, client, args.speed)
                if should_quit:
                    break

            # Falls das Fenster über das X geschlossen wurde
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        client.stop()
        frame_buffer.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
