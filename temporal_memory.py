#!/usr/bin/env python3
"""
Zeit- & Raumgedächtnis für den Drohnen-Harness (`temporal_memory.py`):
1. Temporal Ring-Buffer + 2×2 Contact-Sheet (Motion-Strip der letzten ~3s in <4ms)
   -> gibt DeepSeek echtes Bewegungs- & Zeitverständnis zum Preis eines einzigen Bildes!
2. Rolling 3D Scene Graph (35s Objekt-Permanenz inkl. Bewegungsrichtung, Kompass-Winkel
   & `turn_hint_deg`, auch wenn ein Ziel kurz hinter einer Hecke verschwindet).
3. Deterministischer Event-Watcher (erkennt neue Zielobjekte, Zielverlust & schnelle Hindernisse
   und weckt DeepSeek event-gesteuert statt im blinden Zeittakt).
"""

import base64
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


@dataclass
class BufferedFrame:
    ts: float
    thumb: np.ndarray  # 320x180 BGR
    alt_m: float
    hdg_deg: float
    gimbal_deg: float


@dataclass
class SceneNode:
    obj_id: int
    label: str
    first_seen: float
    last_seen: float
    seen_frames: int
    first_ox: float
    last_ox: float
    last_oy: float
    first_bh: float
    last_bh: float
    last_hdg_deg: float
    last_alt_m: float
    last_front_dist_m: Optional[float]
    world_motion_state: str = "stationary"
    announced_new: bool = False
    announced_lost: bool = False


def _shortest_angle_deg(target_hdg: float, cur_hdg: float) -> float:
    return round(((target_hdg - cur_hdg + 540.0) % 360.0) - 180.0, 1)


class TemporalMemory:
    """Thread-sicheres Live-Bewegungs-, Raum- und Event-Gedächtnis aus Layer 0.5."""

    FRAME_SAMPLE_INTERVAL_S = 0.40
    MAX_BUFFERED_FRAMES = 18  # ~7 Sekunden Verlauf
    MEMORY_TTL_S = 35.0       # Objekte bleiben 35s im Raumgedächtnis

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._frames: Deque[BufferedFrame] = deque(maxlen=self.MAX_BUFFERED_FRAMES)
        self._last_sample_ts: float = 0.0
        self._nodes: Dict[int, SceneNode] = {}
        self._cur_hdg_deg: float = 0.0
        self._cur_alt_m: float = 0.0
        self._cur_front_dist_m: Optional[float] = None

        # Konfigurierbarer Live-Event-Watcher (standardmäßig IMMER AN für dauerhaftes Live-Verständnis!)
        self.contact_sheet_enabled: bool = True
        self.watch_enabled: bool = True
        self.watch_labels: Set[str] = {"person", "car", "truck", "bicycle", "motorcycle", "dog", "bus"}
        self._last_event_emit_ts: float = 0.0
        self._event_cooldown_s: float = 4.0
        self._pending_event: Optional[Dict[str, Any]] = None
        self._prev_motion_gray: Optional[np.ndarray] = None
        self._prev_motion_hdg: float = 0.0
        self._prev_motion_alt: float = 0.0
        self._prev_motion_gimbal: float = 0.0
        self._announced_spatial: Dict[Tuple[str, int], float] = {}  # (label, heading_bucket) -> ts (gegen ID-Flackern!)
        self.last_motion_pct: float = 0.0

    def configure_watcher(self, enabled: bool, watch_labels: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            self.watch_enabled = bool(enabled)
            if watch_labels is not None and watch_labels.strip():
                parsed = {x.strip().lower() for x in watch_labels.replace(";", ",").split(",") if x.strip()}
                if parsed:
                    self.watch_labels = parsed
            return {
                "watch_enabled": self.watch_enabled,
                "watch_labels": sorted(self.watch_labels),
            }

    def update(
        self,
        raw_frame: Optional[np.ndarray],
        yolo_objects: List[Dict[str, Any]],
        telem: Dict[str, Any],
        active_track_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Wird bei jedem VisionTracker-Frame (~10-20 FPS) aufgerufen. Gibt ggf. ein neues Event zurück."""
        now = time.monotonic()
        alt_m = float(telem.get("rel_alt_m") or 0.0)
        hdg_deg = float(telem.get("heading_deg") or 0.0)
        gimbal_deg = float(telem.get("gimbal_pitch_deg") or 0.0)
        front_d = telem.get("front_dist_m")
        armed = bool(telem.get("armed"))

        triggered_event: Optional[Dict[str, Any]] = None

        with self.lock:
            self._cur_hdg_deg = hdg_deg
            self._cur_alt_m = alt_m
            self._cur_front_dist_m = front_d

            # 1) Ringpuffer für 2×2 Temporal Contact Sheet füllen (alle ~0.4s) + Pixel-Bewegung messen
            motion_pct = 0.0
            if raw_frame is not None and (now - self._last_sample_ts) >= self.FRAME_SAMPLE_INTERVAL_S:
                thumb = cv2.resize(raw_frame, (320, 180))
                gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(thumb, (160, 90)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
                if self._prev_motion_gray is not None:
                    # Nur echte Szenenbewegung melden, wenn die Drohne wirklich RUHIG schwebt!
                    hdg_delta = abs(_shortest_angle_deg(hdg_deg, self._prev_motion_hdg))
                    alt_delta = abs(alt_m - self._prev_motion_alt)
                    gimbal_delta = abs(gimbal_deg - self._prev_motion_gimbal)
                    drone_moving = bool(telem.get("is_moving") or telem.get("skill_running"))
                    if not drone_moving and hdg_delta < 2.0 and alt_delta < 0.20 and gimbal_delta < 2.0:
                        diff = cv2.absdiff(gray, self._prev_motion_gray)
                        motion_pct = round(float(np.mean(diff > 34)) * 100.0, 1)
                self._prev_motion_gray = gray
                self._prev_motion_hdg = hdg_deg
                self._prev_motion_alt = alt_m
                self._prev_motion_gimbal = gimbal_deg
                self.last_motion_pct = motion_pct

                self._frames.append(
                    BufferedFrame(
                        ts=now,
                        thumb=thumb,
                        alt_m=alt_m,
                        hdg_deg=hdg_deg,
                        gimbal_deg=gimbal_deg,
                    )
                )
                self._last_sample_ts = now

            # 2) Rolling 3D Scene Graph aktualisieren
            visible_ids: Set[int] = set()
            for obj in yolo_objects:
                if "id" not in obj:
                    continue
                oid = int(obj["id"])
                lbl = str(obj.get("label") or "?").lower()
                ox = float(obj.get("offset_x") or 0.0)
                oy = float(obj.get("offset_y") or 0.0)
                bh = float(obj.get("box_h") or 0.0)
                # Grober Blickwinkel zum Objekt relativ zur Drohnen-Nase (78.8° FOV -> ±39.4°)
                obj_world_hdg = (hdg_deg + ox * 39.4 + 360.0) % 360.0
                est_front = obj.get("d_front_m") if obj.get("d_front_m") is not None else (front_d if abs(ox) <= 0.25 else None)
                w_motion = str(obj.get("motion_state") or "stationary")
                visible_ids.add(oid)

                node = self._nodes.get(oid)
                if node is None:
                    self._nodes[oid] = SceneNode(
                        obj_id=oid,
                        label=lbl,
                        first_seen=now,
                        last_seen=now,
                        seen_frames=1,
                        first_ox=ox,
                        last_ox=ox,
                        last_oy=oy,
                        first_bh=bh,
                        last_bh=bh,
                        last_hdg_deg=obj_world_hdg,
                        last_alt_m=alt_m,
                        last_front_dist_m=est_front,
                        world_motion_state=w_motion,
                    )
                else:
                    node.last_seen = now
                    node.seen_frames += 1
                    node.last_ox = ox
                    node.last_oy = oy
                    node.last_bh = bh
                    node.last_hdg_deg = obj_world_hdg
                    node.last_alt_m = alt_m
                    node.world_motion_state = w_motion
                    if est_front is not None:
                        node.last_front_dist_m = est_front
                    node.announced_lost = False

            # Abgelaufene Knoten (> 35s) aufräumen
            expired = [oid for oid, n in self._nodes.items() if (now - n.last_seen) > self.MEMORY_TTL_S]
            for oid in expired:
                del self._nodes[oid]

            # 3) Event-Watcher prüfen (nur wenn aktiviert, kein Skill aktiv & Cooldown abgelaufen)
            skill_busy = bool(telem.get("skill_running"))
            if self.watch_enabled and not skill_busy and (now - self._last_event_emit_ts) >= self._event_cooldown_s:
                # Event A: Schnelles Hindernis im Flug
                if armed and front_d is not None and front_d < 3.2:
                    triggered_event = {
                        "event_type": "FAST_OBSTACLE",
                        "front_dist_m": front_d,
                        "summary": f"Hindernis nah voraus ({front_d:.1f} m) bei Kurs {hdg_deg:.0f}°.",
                    }
                # Event B: Neues relevantes Objekt stabil erkannt (>= 6 Frames ~0.6s, box_h >= 0.08, räumlich dedupliziert!)
                if triggered_event is None:
                    for oid in visible_ids:
                        n = self._nodes.get(oid)
                        if (
                            n is not None
                            and not n.announced_new
                            and n.seen_frames >= 6
                            and n.last_bh >= 0.08
                            and (not self.watch_labels or n.label in self.watch_labels)
                        ):
                            n.announced_new = True
                            # Räumliche Deduplizierung inkl. Nachbar-Sektoren (24°-Sektor, 90s Cooldown)
                            # -> verhindert Fußgänger-Re-Detektions-Spam am Zebrastreifen!
                            sec = int(round(n.last_hdg_deg / 24.0)) % 15
                            if any(
                                (now - self._announced_spatial.get((n.label, (sec + d) % 15), 0.0)) < 90.0
                                for d in (-1, 0, 1)
                            ):
                                continue
                            self._announced_spatial[(n.label, sec)] = now
                            triggered_event = {
                                "event_type": "NEW_OBJECT",
                                "object_id": n.obj_id,
                                "label": n.label,
                                "dist_m": round(float(n.last_front_dist_m), 2) if n.last_front_dist_m is not None else None,
                                "offset_x": round(n.last_ox, 2),
                                "box_h": round(n.last_bh, 2),
                                "world_hdg_deg": round(n.last_hdg_deg, 1),
                                "summary": (
                                    f"Neues Objekt im Live-Stream erkannt: '{n.label}' #{n.obj_id} "
                                    f"(Distanz {n.last_front_dist_m if n.last_front_dist_m is not None else '?'}m, Kurs {n.last_hdg_deg:.0f}°, box_h={n.last_bh:.2f})."
                                ),
                            }
                            break
                # Event C: Aktiv getracktes Ziel verschwunden (> 2.5s)
                if triggered_event is None and active_track_id is not None:
                    tn = self._nodes.get(active_track_id)
                    if tn is not None and not tn.announced_lost and (now - tn.last_seen) > 2.5:
                        tn.announced_lost = True
                        turn_hint = _shortest_angle_deg(tn.last_hdg_deg, hdg_deg)
                        triggered_event = {
                            "event_type": "TARGET_LOST",
                            "object_id": tn.obj_id,
                            "label": tn.label,
                            "last_hdg_deg": round(tn.last_hdg_deg, 1),
                            "turn_hint_deg": turn_hint,
                            "summary": (
                                f"Getracktes Ziel '{tn.label}' #{tn.obj_id} seit {now - tn.last_seen:.1f}s "
                                f"aus dem Bild (zuletzt bei Kurs {tn.last_hdg_deg:.0f}°, Drehhinweis {turn_hint:+.0f}°)."
                            ),
                        }

                # Event D: Deutliche ECHTE visuelle Bewegung im sauberen Rohbild (>= 14% nach Gauß-Filter)
                if triggered_event is None and motion_pct >= 14.0:
                    triggered_event = {
                        "event_type": "SCENE_MOTION",
                        "motion_pct": motion_pct,
                        "summary": f"Deutliche Bewegung im Live-Kamerabild erkannt ({motion_pct:.1f}% Bildänderung).",
                    }

                if triggered_event is not None:
                    self._last_event_emit_ts = now
                    self._pending_event = triggered_event

        return triggered_event

    def _classify_motion(self, n: SceneNode) -> str:
        # Nutzt den 3D-ENU False-Motion-Filter aus WorldModel3D (Deadband < 0.9 m/s, >2.0 m über 2.0 s)
        if n.world_motion_state == "moving":
            return "bewegt_sich"
        return "stationär"

    def get_scene_graph(self, include_vanished: bool = True, limit: int = 10) -> List[Dict[str, Any]]:
        """Liefert das kompakte Rolling-3D-Raumgedächtnis inkl. Bewegung & Kompass-Drehhinweis."""
        now = time.monotonic()
        with self.lock:
            cur_hdg = self._cur_hdg_deg
            nodes = sorted(self._nodes.values(), key=lambda x: x.last_seen, reverse=True)
            out: List[Dict[str, Any]] = []
            for n in nodes:
                age_s = round(now - n.last_seen, 1)
                visible = age_s <= 0.6
                if not visible and not include_vanished:
                    continue
                turn_hint = _shortest_angle_deg(n.last_hdg_deg, cur_hdg)
                entry: Dict[str, Any] = {
                    "id": n.obj_id,
                    "label": n.label,
                    "visible": visible,
                    "last_seen_ago_s": age_s,
                    "seen_for_s": round(max(0.1, n.last_seen - n.first_seen), 1),
                    "motion": self._classify_motion(n),
                    "world_hdg_deg": round(n.last_hdg_deg, 0),
                    "turn_hint_deg": turn_hint,
                    "box_h": round(n.last_bh, 2),
                }
                if n.last_front_dist_m is not None:
                    entry["est_dist_m"] = n.last_front_dist_m
                out.append(entry)
                if len(out) >= limit:
                    break
            return out

    def build_contact_sheet_jpeg(self, fallback_frame: Optional[np.ndarray] = None, quality: int = 75) -> Optional[bytes]:
        """
        Baut in <4 ms ein 640x360 2×2-Temporal-Contact-Sheet aus den letzten ~3 Sekunden
        (oben links T-3s -> oben rechts T-2s -> unten links T-1s -> unten rechts JETZT).
        """
        now = time.monotonic()
        with self.lock:
            frames = list(self._frames)

        if len(frames) < 2:
            if fallback_frame is None:
                return None
            h, w = fallback_frame.shape[:2]
            if w > 640:
                fallback_frame = cv2.resize(fallback_frame, (640, max(1, int(h * 640 / w))))
            ok, buf = cv2.imencode(".jpg", fallback_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            return buf.tobytes() if ok else None

        # 4 repräsentative Zeitpunkte aus dem Ringpuffer auswählen (~T-3s, T-2s, T-1s, JETZT)
        targets = [3.2, 2.0, 0.9, 0.0]
        picked: List[BufferedFrame] = []
        for dt_target in targets:
            best = min(frames, key=lambda f: abs((now - f.ts) - dt_target))
            picked.append(best)

        tiles: List[np.ndarray] = []
        for idx, bf in enumerate(picked):
            tile = bf.thumb.copy()
            age = max(0.0, now - bf.ts)
            tag = "JETZT" if idx == 3 else f"T-{age:.1f}s"
            label = f"{tag} | {bf.hdg_deg:.0f}deg | {bf.alt_m:.1f}m"
            bg = (24, 110, 48) if idx == 3 else (20, 24, 34)
            cv2.rectangle(tile, (0, 0), (215, 22), bg, -1)
            cv2.putText(
                tile,
                label,
                (6, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (240, 245, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)

        top = np.hstack([tiles[0], tiles[1]])
        bot = np.hstack([tiles[2], tiles[3]])
        grid = np.vstack([top, bot])  # 640x360!
        # Feine Trennlinien zwischen den 4 Zeit-Kacheln
        cv2.line(grid, (320, 0), (320, 360), (255, 255, 255), 1)
        cv2.line(grid, (0, 180), (640, 180), (255, 255, 255), 1)

        ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None

    def build_contact_sheet_b64(self, fallback_frame: Optional[np.ndarray] = None, quality: int = 75) -> Optional[str]:
        jpeg = self.build_contact_sheet_jpeg(fallback_frame=fallback_frame, quality=quality)
        if not jpeg:
            return None
        return base64.b64encode(jpeg).decode("ascii")
