#!/usr/bin/env python3
"""
Deterministische Python Behavior-Tree Flug-Skills (flight_skills.py).
Ersetzt fehleranfälliges 3B-LLM-Mikromanagement durch millisekundenschnelle,
kollisionsbewusste Python-Regelkreise (YOLO11n + Live-Tiefensensor front_dist_m + Layer 0).

DeepSeek (Layer 2) wählt per strukturiertem JSON nur den High-Level-Skill + Parameter;
SkillRunner führt ihn deterministisch, abbrechbar und ohne Halluzinationen aus.
"""

import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class SkillRunner:
    """Thread-sicherer, sofort abbrechbarer Ausführungs-Engine für deterministische Flug-Skills."""

    SKILL_WALL_CLOCK_LIMIT_S = 300.0  # Hartes Wall-Clock-Limit pro Live-Skill (Phase 0.1)

    def __init__(
        self,
        state: Any,
        drone: Any,
        on_skill_done: Optional[Callable[[Dict[str, Any]], None]] = None,
        gatekeeper: Any = None,
        predictor: Any = None,
        episodic_memory: Any = None,
        nbv_planner: Any = None,
    ) -> None:
        self.state = state
        self.drone = drone
        self.on_skill_done = on_skill_done
        self.gatekeeper = gatekeeper
        self.predictor = predictor
        self.episodic_memory = episodic_memory
        self.nbv_planner = nbv_planner
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._run_seq: int = 0  # S1-Fix: eindeutiger Generationszähler pro Skill-Lauf!
        self._thread: Optional[threading.Thread] = None
        self._watchdog_timer: Optional[threading.Timer] = None
        self.active_skill: Optional[str] = None
        self.active_status: str = "IDLE"

    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def stop(self, reason: str = "pilot_stop") -> None:
        with self._lock:
            ev = self._stop_ev
            wt = self._watchdog_timer
            t = self._thread
        ev.set()
        if wt is not None:
            wt.cancel()
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        with self._lock:
            # S1/AN2-Fix: nur räumen, wenn inzwischen kein neuer Lauf gestartet wurde!
            if self._stop_ev is ev:
                self.active_skill = None
                self.active_status = "IDLE"
        with self.state.lock:
            if self._stop_ev is ev:
                self.state.active_skill = None

    def start_skill(self, name: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Startet einen High-Level-Python-Skill mit eigenem Stop-Event & Generationszähler (S1-Fix)."""
        self.stop(reason="superseded")
        params = dict(params or {})
        fn = self._resolve_skill(name)
        if fn is None:
            return {"ok": False, "error": f"Unbekannter Python-Skill: {name}"}

        # Eigenes Event + eigene run_id für DIESEN Lauf -> alter Timer/Thread kann neuen Skill nie stören!
        run_ev = threading.Event()
        timed_out = [False]
        with self._lock:
            self._run_seq += 1
            run_id = self._run_seq
            self._stop_ev = run_ev
            self.active_skill = name
            self.active_status = f"RUNNING:{name}"
        with self.state.lock:
            self.state.active_skill = name

        def _on_wall_timeout() -> None:
            timed_out[0] = True
            self._log(f"[SKILL TIMEOUT] {name} überschritt {self.SKILL_WALL_CLOCK_LIMIT_S:.0f}s -> Not-Stopp & Hover!")
            run_ev.set()
            try:
                self.drone.hover(from_watchdog=False)
            except Exception:
                pass

        wt = threading.Timer(self.SKILL_WALL_CLOCK_LIMIT_S, _on_wall_timeout)
        wt.daemon = True
        with self._lock:
            self._watchdog_timer = wt
        wt.start()

        def _worker() -> None:
            t0 = time.monotonic()
            telem_start = self.drone.get_status()
            bat_start = float(telem_start.get("battery_pct") or 100.0)
            wm = getattr(self.state, "world_model", None)
            area_start = float(wm.mapped_area_m2()) if (wm is not None and hasattr(wm, "mapped_area_m2")) else 0.0
            expectation = None
            if self.predictor is not None:
                try:
                    expectation = self.predictor.expect(name, params, wm, telem_start)
                except Exception:
                    expectation = None
            result: Dict[str, Any] = {"ok": False, "skill": name, "summary": "Abgebrochen"}
            try:
                self._log(f"[SKILL START] {name}({params})")
                result = fn(params)
                result["skill"] = name
                result["elapsed_s"] = round(time.monotonic() - t0, 1)
                self._log(f"[SKILL DONE {result['elapsed_s']}s] {name} => {result.get('summary')}")
            except Exception as exc:
                result = {"ok": False, "skill": name, "summary": f"Skill-Fehler: {exc}", "elapsed_s": round(time.monotonic() - t0, 1)}
                self._log(f"[SKILL ERROR] {name}: {exc}")
            finally:
                wt.cancel()
                was_aborted = bool(run_ev.is_set() and not timed_out[0])
                if timed_out[0]:
                    result["ok"] = False
                    result["summary"] = f"Skill '{name}' nach Zeitlimit ({self.SKILL_WALL_CLOCK_LIMIT_S:.0f}s) abgebrochen -> Hover."
                result["aborted"] = was_aborted
                telem_end = self.drone.get_status()
                bat_end = float(telem_end.get("battery_pct") or bat_start)
                area_end = float(wm.mapped_area_m2()) if (wm is not None and hasattr(wm, "mapped_area_m2")) else area_start
                surprise_val, surprise_reason = 0.0, ""
                if self.predictor is not None and expectation is not None and not was_aborted:
                    try:
                        surprise_val, surprise_reason = self.predictor.surprise(expectation, result, telem_end, wm)
                        result["surprise"] = surprise_val
                        result["surprise_reason"] = surprise_reason
                    except Exception:
                        pass
                if self.episodic_memory is not None:
                    try:
                        comp = getattr(self.state, "competence", {}) or {}
                        self.episodic_memory.log_episode(
                            site_id=str(getattr(self.state, "site_id", "default")),
                            source="sim" if telem_end.get("airsim_connected") else "real",
                            skill=name,
                            params=params,
                            wind_mps=float(telem_end.get("wind_mps") or 0.0),
                            competence=float(comp.get("overall", 1.0)),
                            battery_start=bat_start,
                            ok=bool(result.get("ok")),
                            surprise=surprise_val,
                            surprise_reason=surprise_reason,
                            battery_used=round(max(0.0, bat_start - bat_end), 2),
                            duration_s=float(result.get("elapsed_s", 0.0)),
                            map_gain_m2=round(max(0.0, area_end - area_start), 1),
                            aborted=was_aborted,
                        )
                    except Exception:
                        pass
                # AN2-Fix: active_skill immer räumen, aber NUR wenn wir noch der aktuelle Lauf sind!
                is_current = False
                with self._lock:
                    if self._run_seq == run_id:
                        is_current = True
                        self.active_skill = None
                        self.active_status = "IDLE"
                if is_current:
                    if hasattr(self.state, "set_landing_target_id"):
                        self.state.set_landing_target_id(None)
                    with self.state.lock:
                        self.state.active_skill = None
                    # Bei normalem Abschluss ODER Timeout/Abbruch sauber wecken (Commander wird nie taub!)
                    if self.on_skill_done is not None and (not was_aborted or timed_out[0]):
                        try:
                            self.on_skill_done(result)
                        except Exception:
                            pass

        t = threading.Thread(target=_worker, daemon=True)
        with self._lock:
            self._thread = t
        t.start()
        return {"ok": True, "message": f"Python-Skill '{name}' gestartet ({params})."}

    def _resolve_skill(self, name: str) -> Optional[Callable[[Dict[str, Any]], Dict[str, Any]]]:
        key = str(name or "").strip().lower()
        mapping = {
            "approach_and_photo": self._skill_approach_and_photo,
            "panorama_scan": self._skill_panorama_scan,
            "search_grid": self._skill_search_grid,
            "fly_over_and_land": self._skill_fly_over_and_land,
            "land_on_target": self._skill_land_on_target,
            "patrol_corridor": self._skill_patrol_corridor,
            "explore_unknown": self._skill_explore_unknown,
        }
        if key in mapping:
            return mapping[key]
        if self.gatekeeper is not None and (self.gatekeeper.custom_dir / f"{key}.py").exists():
            return lambda p: self.gatekeeper.execute_live(key, self, p)
        return None

    # ------------------------------------------------------------------
    # Hilfsfunktionen (deterministisch, SafetyGate-geprüft)
    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        self.state.log_qwen(msg)

    def _desk_mode(self) -> bool:
        with self.state.lock:
            return bool(self.state.desk_mode)

    def _should_abort(self) -> bool:
        """True wenn Pilot Stopp gedrückt ODER DESK_MODE live eingeschaltet wurde!"""
        return bool(self._stop_ev.is_set() or self._desk_mode())

    def _sleep_interruptible(self, seconds: float) -> bool:
        """Schläft bis `seconds`; gibt False zurück falls gestoppt oder DESK_MODE live aktiviert wurde."""
        if self._desk_mode():
            return False
        if self._stop_ev.wait(timeout=max(0.05, seconds)):
            return False
        return not self._desk_mode()

    def _ensure_airborne(self, alt_m: float) -> Tuple[bool, str]:
        st = self.drone.get_status()
        desk = self._desk_mode()
        if desk:
            return False, "DESK_MODE aktiv (Flug-Skill gesperrt)"
        cur_alt = float(st.get("rel_alt_m") or 0.0)
        if not st.get("armed") or cur_alt < 0.8:
            res = self.drone.takeoff(alt_m, desk_mode=self._desk_mode())
            if not res.get("ok"):
                return False, res.get("error") or str(res)
            self._log(f"[SKILL] Takeoff auf {alt_m:.1f} m abgeschlossen.")
            return True, "OK"
        if abs(cur_alt - alt_m) > 1.2:
            res = self.drone.set_altitude(alt_m, desk_mode=self._desk_mode())
            if not res.get("ok"):
                return False, res.get("error") or str(res)
            self._log(f"[SKILL] Höhe auf {alt_m:.1f} m angepasst.")
        elif hasattr(self.drone, "airsim") and self.drone.airsim is not None and hasattr(self.drone.airsim, "sync_target_alt_to_current"):
            self.drone.airsim.sync_target_alt_to_current()
        return True, "OK"

    def _get_objects(self) -> List[Dict[str, Any]]:
        with self.state.lock:
            return list(self.state.yolo_objects)

    def _find_target(
        self, target_label: Optional[str], track_id: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        objs = self._get_objects()
        if not objs:
            return None
        # AP7: Feste Track-ID immer zuerst bevorzugen (kein Springen zwischen zwei Autos!)
        if track_id is not None:
            by_id = next((o for o in objs if int(o.get("id", -1)) == int(track_id)), None)
            if by_id is not None:
                return by_id
        if not target_label or target_label.lower() in ("any", "object", "objekt"):
            return objs[0]
        tl = target_label.lower().strip()
        synonyms = {
            "auto": {"car", "van", "truck", "bus"},
            "fahrzeug": {"car", "van", "truck", "bus", "bicycle_motorcycle"},
            "car": {"car", "van", "truck"},
            "mensch": {"person"},
            "person": {"person"},
            "haus": {"building_roof", "building_wall"},
            "hausdach": {"building_roof", "building_wall"},
            "dach": {"building_roof", "building_wall"},
            "landepad": {"landing_pad", "ar_marker"},
            "pad": {"landing_pad", "ar_marker"},
        }
        allowed = synonyms.get(tl, {tl})
        matches = [o for o in objs if str(o.get("label", "")).lower() in allowed]
        if not matches:
            return None
        matches.sort(
            key=lambda o: (
                float(o.get("d_front_m") or o.get("d_center_m") or 99.0),
                -float(o.get("box_h", 0.0)),
            )
        )
        return matches[0]

    def _take_clean_photo(self) -> Dict[str, Any]:
        with self.state.lock:
            frame = None if self.state.raw_frame is None else self.state.raw_frame.copy()
        return self.drone.take_photo(frame)

    # ------------------------------------------------------------------
    # SKILL 1: Visuelle Ziel-Annäherung & Foto (YOLO11n + Depth)
    # ------------------------------------------------------------------
    def _skill_approach_and_photo(self, params: Dict[str, Any]) -> Dict[str, Any]:
        target_label = str(params.get("target_label") or "car")
        cruise_alt = max(2.0, min(10.0, float(params.get("cruise_alt_m", 3.5))))
        target_box_h = max(0.15, min(0.65, float(params.get("target_box_h", 0.28))))
        min_front_dist = max(2.5, min(10.0, float(params.get("min_front_dist_m", 4.0))))
        max_steps = max(4, min(20, int(params.get("max_steps", 12))))

        ok, msg = self._ensure_airborne(cruise_alt)
        if not ok:
            return {"ok": False, "summary": msg}

        self.drone.set_gimbal(-12.0)
        if not self._sleep_interruptible(0.4):
            return {"ok": False, "summary": "Vom Piloten gestoppt."}

        found_any = False
        for step in range(1, max_steps + 1):
            if self._stop_ev.is_set():
                return {"ok": False, "summary": "Vom Piloten gestoppt."}

            st = self.drone.get_status()
            front_d = st.get("front_dist_m")
            tgt = self._find_target(target_label)

            if tgt is not None:
                found_any = True
                ox = float(tgt.get("offset_x", 0.0))
                oy = float(tgt.get("offset_y", 0.0))
                bh = float(tgt.get("box_h", 0.0))

                # 1) Sanft zentrieren ohne ID-Verlust
                if abs(ox) > 0.20:
                    turn_deg = max(-22.0, min(22.0, ox * 26.0))
                    self.drone.turn_by(turn_deg, desk_mode=self._desk_mode())
                    self._log(f"[SKILL {step}/{max_steps}] Zentriere {tgt['label']} #{tgt['id']} (ox={ox:+.2f} -> turn {turn_deg:+.1f}°)")
                    if not self._sleep_interruptible(0.35):
                        return {"ok": False, "summary": "Gestoppt."}
                    continue

                # 2) Ziel nah genug oder Hindernis-Abstand erreicht -> Foto!
                if bh >= target_box_h or (front_d is not None and front_d <= min_front_dist):
                    if abs(oy) > 0.25:
                        cur_p = float(st.get("gimbal_pitch_deg", -12.0))
                        new_p = max(-45.0, min(0.0, cur_p - oy * 14.0))
                        self.drone.set_gimbal(new_p)
                        self._sleep_interruptible(0.3)
                    self.drone.hover(from_watchdog=False)
                    photo = self._take_clean_photo()
                    return {
                        "ok": True,
                        "photo": photo.get("path"),
                        "summary": f"Ziel '{tgt['label']}' #{tgt['id']} sauber erreicht (box_h={bh:.2f}, front={front_d}m) & Foto gespeichert: {photo.get('path')}",
                    }

                # 3) Sicher annähern
                step_m = 0.8 if bh < 0.16 else 0.45
                res = self.drone.move_forward(step_m, desk_mode=self._desk_mode())
                self._log(f"[SKILL {step}/{max_steps}] Annäherung an {tgt['label']} #{tgt['id']} (box_h={bh:.2f}, front={front_d}m) => {res.get('message') or res.get('error')}")
            else:
                # Ziel noch nicht im Bild -> hindernisfrei suchen
                if front_d is not None and front_d < 5.0:
                    self.drone.turn_by(30.0, desk_mode=self._desk_mode())
                    self._log(f"[SKILL {step}/{max_steps}] Hindernis ({front_d}m) -> 30° rechts ausweichen")
                else:
                    res = self.drone.move_forward(0.75, desk_mode=self._desk_mode())
                    self._log(f"[SKILL {step}/{max_steps}] Suche '{target_label}' entlang Korridor (front={front_d}m) => {res.get('message') or res.get('error')}")

            if not self._sleep_interruptible(0.35):
                return {"ok": False, "summary": "Gestoppt."}

        # Am Ende trotzdem Foto machen, falls Ziel im Blick war
        self.drone.hover(from_watchdog=False)
        photo = self._take_clean_photo()
        return {
            "ok": found_any,
            "photo": photo.get("path"),
            "summary": f"Annäherung nach {max_steps} Schritten abgeschlossen (Ziel gesichtet={found_any}), Foto: {photo.get('path')}",
        }

    # ------------------------------------------------------------------
    # SKILL 2: Deterministischer 360°- / Sektor-Rundumblick
    # ------------------------------------------------------------------
    def _skill_panorama_scan(self, params: Dict[str, Any]) -> Dict[str, Any]:
        turns = max(2, min(12, int(params.get("turns", 4))))
        step_deg = max(15.0, min(45.0, float(params.get("step_deg", 30.0))))
        gimbal_pitch = max(-60.0, min(0.0, float(params.get("gimbal_pitch", -20.0))))
        cruise_alt = max(2.0, min(12.0, float(params.get("cruise_alt_m", 4.5))))

        ok, msg = self._ensure_airborne(cruise_alt)
        if not ok:
            return {"ok": False, "summary": msg}

        self.drone.set_gimbal(gimbal_pitch)
        if not self._sleep_interruptible(0.35):
            return {"ok": False, "summary": "Gestoppt."}

        seen_counts: Dict[str, int] = {}
        photos: List[str] = []

        for i in range(turns):
            if self._stop_ev.is_set():
                return {"ok": False, "summary": "Gestoppt."}
            objs = self._get_objects()
            for o in objs:
                lbl = str(o.get("label", "?"))
                seen_counts[lbl] = max(seen_counts.get(lbl, 0), sum(1 for x in objs if x.get("label") == lbl))
            if objs and len(photos) < 2:
                p = self._take_clean_photo()
                if p.get("ok") and p.get("path"):
                    photos.append(p["path"])
            self._log(f"[SKILL SCAN {i + 1}/{turns}] Erkannt: {[o['label'] for o in objs[:5]]} -> drehe +{step_deg:.0f}°")
            if i < turns - 1:
                self.drone.turn_by(step_deg, desk_mode=self._desk_mode())
                if not self._sleep_interruptible(0.45):
                    return {"ok": False, "summary": "Gestoppt."}

        self.drone.hover(from_watchdog=False)
        return {
            "ok": True,
            "objects_seen": seen_counts,
            "photos": photos,
            "summary": f"Rundumblick ({turns}×{step_deg:.0f}° auf {cruise_alt:.1f}m) fertig. Max. gleichzeitig erkannte Objekte: {seen_counts or 'keine'}, Fotos: {photos}",
        }

    # ------------------------------------------------------------------
    # SKILL 3: Mathematisches Suchraster (Mäander / Lawnmower) + deterministischer on_detect-Reflex
    # ------------------------------------------------------------------
    def _skill_search_grid(self, params: Dict[str, Any]) -> Dict[str, Any]:
        legs = max(2, min(6, int(params.get("legs", 3))))
        leg_steps = max(2, min(8, int(params.get("leg_steps", 4))))
        alt_m = max(3.0, min(12.0, float(params.get("alt_m", 6.0))))
        target_label = params.get("target_label")
        on_detect = str(params.get("on_detect") or "hover_and_ask").strip().lower()
        if on_detect not in ("hover_and_ask", "photo_and_continue", "mark_and_continue"):
            on_detect = "hover_and_ask"

        # Vorab-Energie- & Reichweiten-Check im SafetyGate (echte Meter: real 1.0x vs. Sim 4.5x!)
        step_scale = self.drone.get_step_scale() if hasattr(self.drone, "get_step_scale") else 1.0
        step_m = float(getattr(self.drone.safety, "SOFT_MAX_STEP_M", 0.8)) * step_scale
        planned_m = legs * leg_steps * step_m + max(0, legs - 1) * max(1.5, step_m)
        ok_energy, energy_msg = self.drone.safety.check_skill_energy(
            self.drone.get_status(), planned_distance_m=planned_m, return_home_m=max(15.0, planned_m * 0.35)
        )
        if not ok_energy:
            return {"ok": False, "summary": energy_msg}

        ok, msg = self._ensure_airborne(alt_m)
        if not ok:
            return {"ok": False, "summary": msg}

        self.drone.set_gimbal(-35.0)
        if not self._sleep_interruptible(0.35):
            return {"ok": False, "summary": "Gestoppt."}

        findings: List[Dict[str, Any]] = []
        photos: List[str] = []
        turn_dir = 1.0
        for leg in range(legs):
            for s in range(leg_steps):
                if self._stop_ev.is_set():
                    return {"ok": False, "summary": "Gestoppt."}
                if target_label:
                    hit = self._find_target(str(target_label))
                    if hit is not None:
                        st_hit = self.drone.get_status()
                        if on_detect == "hover_and_ask":
                            # Deterministischer <50ms Reflex: SOFORT abbremsen BEVOR DeepSeek geweckt wird!
                            self.drone.hover(from_watchdog=False)
                            p = self._take_clean_photo()
                            return {
                                "ok": True,
                                "reflex": "hover_and_ask",
                                "target_hit": hit,
                                "photo": p.get("path"),
                                "summary": (
                                    f"REFLEX hover_and_ask in Bahn {leg + 1}: '{hit['label']}' #{hit['id']} "
                                    f"erkannt -> sofort in Schwebeflug gebremst (alt={st_hit.get('rel_alt_m')}m), "
                                    f"Foto: {p.get('path')}. Warte auf nächste Anweisung!"
                                ),
                            }
                        elif on_detect == "photo_and_continue":
                            p = self._take_clean_photo()
                            if p.get("ok") and p.get("path"):
                                photos.append(p["path"])
                            findings.append({"leg": leg + 1, "hit": hit, "photo": p.get("path")})
                            self._log(f"[GRID REFLEX photo_and_continue] '{hit['label']}' #{hit['id']} fotografiert.")
                        else:
                            findings.append({"leg": leg + 1, "hit": hit, "hdg": st_hit.get("heading_deg")})
                            self._log(f"[GRID REFLEX mark_and_continue] '{hit['label']}' #{hit['id']} markiert.")

                st = self.drone.get_status()
                front_d = st.get("front_dist_m")
                if front_d is not None and front_d < 4.5:
                    self._log(f"[GRID] Hindernis bei {front_d}m in Bahn {leg + 1} -> vorzeitige Wende")
                    break
                self.drone.move_forward(0.8, desk_mode=self._desk_mode())
                self._log(f"[GRID Bahn {leg + 1}/{legs}, Schritt {s + 1}/{leg_steps}] Vorwärts (alt={alt_m}m)")
                if not self._sleep_interruptible(0.3):
                    return {"ok": False, "summary": "Gestoppt."}

            # 180°-Mäander-Wende (3×30° + 1 Schritt Versatz + 3×30°)
            if leg < legs - 1:
                for _ in range(3):
                    if self._stop_ev.is_set():
                        return {"ok": False, "summary": "Gestoppt."}
                    self.drone.turn_by(30.0 * turn_dir, desk_mode=self._desk_mode())
                self.drone.move_forward(0.6, desk_mode=self._desk_mode())
                for _ in range(3):
                    if self._stop_ev.is_set():
                        return {"ok": False, "summary": "Gestoppt."}
                    self.drone.turn_by(30.0 * turn_dir, desk_mode=self._desk_mode())
                turn_dir *= -1.0

        self.drone.hover(from_watchdog=False)
        return {
            "ok": True,
            "findings_count": len(findings),
            "photos": photos,
            "summary": f"Suchraster ({legs} Bahnen auf {alt_m:.1f}m, {energy_msg}) abgeflogen. Treffer: {len(findings)}, Fotos: {photos}",
        }

    # ------------------------------------------------------------------
    # SKILL 4: Sicher über Hausdach fliegen & mit Baro+Ultraschall-Dachprüfung aufsetzen
    # ------------------------------------------------------------------
    def _measure_surface_height_m(self) -> Tuple[float, Optional[float], Optional[float]]:
        """
        100% Sim-to-Real physikalische Dach-Erkennung:
        `surface_h = baro_alt_m - downward_ultrasonic_m`!
        WICHTIG: Der 8m-Ultraschallsensor rauscht über freier Straße bei 7.4–8.0 m!
        Deshalb gelten NUR stabile Echos <= 6.5 m als echte Oberfläche unter der Drohne.
        """
        st = self.drone.get_status()
        alt = float(st.get("rel_alt_m") or 0.0)
        ultra = st.get("downward_ultrasonic_m")
        if ultra is None:
            return alt, None, None
        u_val = float(ultra)
        if u_val < 0.25 or u_val > 6.5:
            return alt, u_val, None
        surf_h = round(max(0.0, alt - u_val), 2)
        return alt, u_val, surf_h

    def _confirm_roof_underneath(self, min_h_m: float = 2.8) -> Tuple[bool, float, Optional[float], Optional[float]]:
        """Bestätigt ein echtes Dach mit 2 aufeinanderfolgenden Ultraschall-Messungen (0.25 s Abstand)."""
        alt1, u1, h1 = self._measure_surface_height_m()
        if h1 is None or h1 < min_h_m:
            return False, alt1, u1, h1
        if not self._sleep_interruptible(0.25):
            return False, alt1, u1, None
        alt2, u2, h2 = self._measure_surface_height_m()
        if h2 is None or h2 < min_h_m:
            return False, alt2, u2, h2
        return True, alt2, u2, round((h1 + h2) * 0.5, 2)

    def _turn_exact(self, delta_deg: float) -> bool:
        """Dreht sanft und exakt um `delta_deg` (im Simulator in einer flüssigen Drehung, auf Hardware in <=30°-Schritten)."""
        rem = ((float(delta_deg) + 180.0) % 360.0) - 180.0
        if abs(rem) < 2.0:
            return not self._stop_ev.is_set()
        st = self.drone.get_status()
        if st.get("airsim_connected") and not (hasattr(self.drone, "_mav_live") and self.drone._mav_live()):
            self.drone.turn_by(rem, desk_mode=self._desk_mode())
            return not self._stop_ev.is_set()
        while abs(rem) > 2.0:
            if self._stop_ev.is_set():
                return False
            step = max(-30.0, min(30.0, rem))
            self.drone.turn_by(step, desk_mode=self._desk_mode())
            rem -= step
        return not self._stop_ev.is_set()

    def _scan_for_roof_candidates(self) -> List[Dict[str, Any]]:
        """
        Butterweicher, kontinuierlicher 360°-Rundumblick (eine flüssige Drehung bei 24°/s & Gimbal -25°).
        Kein ruckartiges Stop-and-Go und kein Zurückschwenken!
        """
        self.drone.set_gimbal(-25.0)
        if not self._sleep_interruptible(0.35):
            return []

        raw_cands: List[Dict[str, Any]] = []
        st0 = self.drone.get_status()
        is_sim = bool(st0.get("airsim_connected") or st0.get("flight_mode") == "AIRSIM_3D")

        def _sample_current_view(hdg: float) -> None:
            with self.state.lock:
                dets = list(getattr(self.state, "yolo_objects", []) or [])
            for d in dets:
                lbl = str(d.get("label") or "").lower()
                if lbl not in ("building_wall", "building_roof"):
                    continue
                w_m = float(d.get("width_m") or 0.0)
                h_m = float(d.get("height_m") or 0.0)
                if lbl == "building_wall" and (w_m < 4.0 or h_m < 2.8):
                    continue
                off_y = float(d.get("offset_y") if d.get("offset_y") is not None else 0.0)
                if off_y < -0.25:
                    continue
                dist_m = float(d.get("d_front_m") or d.get("d_center_m") or 22.0)
                if not (6.0 <= dist_m <= 38.0):
                    continue
                off_x = float(d.get("offset_x") if d.get("offset_x") is not None else 0.0)
                box_h = float(d.get("box_h") or 0.25)
                occl_pen = 18.0 if d.get("occluded_by") else 0.0
                # Zu riesige verschmolzene Panorama-Blobs (>26m breit) zeigen oft auf die Straßenlücke zwischen zwei Häusern!
                blob_pen = 30.0 if w_m > 26.0 else 0.0
                world_hdg = (hdg + off_x * 38.0) % 360.0
                est_dist = max(12.0, min(34.0, dist_m + 5.0))
                wm_ref = getattr(self.state, "world_model", None)
                d_enu = tuple(wm_ref.drone_enu[:2]) if wm_ref is not None else (0.0, 0.0)
                rad_h = math.radians(world_hdg)
                tgt_e = round(d_enu[0] + math.sin(rad_h) * est_dist, 2)
                tgt_n = round(d_enu[1] + math.cos(rad_h) * est_dist, 2)
                road_frac = (
                    wm_ref.road_overlap_ratio(d_enu[0], d_enu[1], tgt_e, tgt_n)
                    if (wm_ref is not None and hasattr(wm_ref, "road_overlap_ratio"))
                    else 0.0
                )
                # Straßenkorridor-Strafe: SegFormer erkennt asphaltierte Straße -> nicht entlang der Straße fliegen!
                road_pen = road_frac * 65.0
                # Kompakte, nahe, unverdeckte Einzelhäuser abseits der Straße klar bevorzugen!
                score = (
                    (40.0 - dist_m) * 1.4
                    + min(22.0, w_m) * 1.6
                    + (off_y + 0.3) * 28.0
                    + min(0.6, box_h) * 35.0
                    + (25.0 if lbl == "building_roof" else 0.0)
                    - occl_pen
                    - blob_pen
                    - road_pen
                )
                raw_cands.append({
                    "id": d.get("id"),
                    "label": lbl,
                    "score": round(score, 1),
                    "world_hdg": round(world_hdg, 1),
                    "dist_m": round(est_dist, 1),
                    "target_enu": (tgt_e, tgt_n),
                    "road_frac": road_frac,
                    "size_m": [round(w_m, 1), round(h_m, 1)],
                    "offset_y": round(off_y, 2),
                })

        if is_sim:
            self._log("[SKILL OVER-LAND] Starte flüssigen 360°-Rundumblick (24°/s, Gimbal -25°)...")
            scan_state = {
                "last_hdg": float(st0.get("heading_deg") or 0.0),
                "swept_deg": 0.0,
                "last_sample_t": 0.0,
                "next_log_deg": 90.0,
            }
            _sample_current_view(scan_state["last_hdg"])

            def _scan_cb(live_st: Dict[str, Any]) -> bool:
                if self._stop_ev.is_set():
                    return True
                hdg = float(live_st.get("heading_deg") or scan_state["last_hdg"])
                delta = ((hdg - scan_state["last_hdg"] + 180.0) % 360.0) - 180.0
                if abs(delta) < 45.0:
                    scan_state["swept_deg"] += abs(delta)
                scan_state["last_hdg"] = hdg
                now_t = time.monotonic()
                if (now_t - scan_state["last_sample_t"]) >= 0.28:
                    scan_state["last_sample_t"] = now_t
                    _sample_current_view(hdg)
                if scan_state["swept_deg"] >= scan_state["next_log_deg"]:
                    self._log(
                        f"[SKILL OVER-LAND] 360°-Rundumblick ({int(min(360, scan_state['swept_deg']))}°/360°, Kurs {hdg:.0f}°, {len(raw_cands)} Sichtungen)"
                    )
                    scan_state["next_log_deg"] += 90.0
                return scan_state["swept_deg"] >= 352.0

            self.drone.move_velocity(
                yaw_rate_dps=24.0, duration_s=19.0, desk_mode=self._desk_mode(), stop_cb=_scan_cb
            )
            if self._stop_ev.is_set():
                return []
        else:
            for i in range(6):
                if self._stop_ev.is_set():
                    return []
                hdg = float(self.drone.get_status().get("heading_deg") or 0.0)
                self._log(f"[SKILL OVER-LAND] Rundumblick {i + 1}/6 (Kurs {hdg:.0f}°, Gimbal -25°)")
                if not self._sleep_interruptible(0.75):
                    return []
                _sample_current_view(hdg)
                if i < 5 and not self._turn_exact(60.0):
                    return []

        # Nach Score sortieren & erst nach Abschluss des 360°-Schwenks mit fertiger SegFormer-Straßenkarte neu bewerten!
        wm_fin = getattr(self.state, "world_model", None)
        if wm_fin is not None and hasattr(wm_fin, "road_overlap_ratio"):
            d_now = tuple(wm_fin.drone_enu[:2])
            for c in raw_cands:
                te, tn = c["target_enu"]
                rf = wm_fin.road_overlap_ratio(d_now[0], d_now[1], te, tn)
                old_rf = float(c.get("road_frac") or 0.0)
                c["score"] = round(c["score"] - (rf - old_rf) * 65.0, 1)
                c["road_frac"] = rf
        raw_cands.sort(key=lambda c: -c["score"])
        chosen: List[Dict[str, Any]] = []
        for c in raw_cands:
            if all(abs(((c["world_hdg"] - p["world_hdg"] + 180.0) % 360.0) - 180.0) >= 45.0 for p in chosen):
                chosen.append(c)
            if len(chosen) >= 3:
                break

        if chosen:
            top = chosen[0]
            self._log(
                f"[SKILL OVER-LAND] 360°-Rundumblick abgeschlossen ({len(chosen)} Haus-Richtungen) -> "
                f"Ziel #1: {top['label']} Kurs {top['world_hdg']:.0f}°, ~{top['dist_m']:.0f}m, Größe {top['size_m']}"
            )
        return chosen

    def _skill_fly_over_and_land(self, params: Dict[str, Any]) -> Dict[str, Any]:
        req_alt = float(params.get("over_alt_m", 11.0))
        explicit_turn = abs(float(params.get("turn_deg", 0.0))) >= 1.0
        explicit_fwd = float(params.get("forward_m", 0.0)) >= 2.0
        turn_deg = max(-180.0, min(180.0, float(params.get("turn_deg", 0.0))))
        forward_m = max(0.0, min(45.0, float(params.get("forward_m", 0.0))))
        do_land = bool(params.get("land", True))

        st0 = self.drone.get_status()
        is_sim = bool(st0.get("airsim_connected") or st0.get("flight_mode") == "AIRSIM_3D")
        sim_lvl = str(st0.get("sim_level") or "").lower()
        is_city = "city" in sim_lvl

        # In AirSimNH auf 10.5 m fliegen: sicher über jedem Hausdach (4.5-7.5 m) UND der 8m-Ultraschall
        # erkennt das Dach SOFORT beim Überfliegen live im Flug! In CityEnviron (Hochhäuser) -> 28 m!
        if do_land and is_sim:
            cruise_alt = max(28.0, min(52.0, req_alt)) if is_city else 10.5
        else:
            cruise_alt = max(6.0, min(52.0 if is_sim else 6.0, req_alt))

        ok, msg = self._ensure_airborne(cruise_alt)
        if not ok:
            return {"ok": False, "summary": msg}

        wm = getattr(self.state, "world_model", None)
        step_scale = self.drone.get_step_scale() if hasattr(self.drone, "get_step_scale") else 1.0
        max_cmd_step = float(getattr(self.drone.safety, "SOFT_MAX_STEP_M", 2.0))
        cruise_v = float(getattr(self.drone.safety, "SOFT_MAX_SPEED_MPS", 2.0))

        # 1) Echter 360°-Rundumblick in der Region (Gimbal -25°), falls kein explizites Ziel vorgegeben!
        candidates: List[Dict[str, Any]] = []
        if do_land and not (explicit_turn and explicit_fwd):
            candidates = self._scan_for_roof_candidates()
            if self._stop_ev.is_set():
                return {"ok": False, "summary": "Gestoppt."}
            if not candidates and wm is not None:
                wm_rt = wm.get_best_roof_target()
                if wm_rt is not None:
                    cur_hdg = float(self.drone.get_status().get("heading_deg") or 0.0)
                    candidates.append({
                        "id": wm_rt.get("id"),
                        "label": wm_rt.get("label", "building_wall"),
                        "world_hdg": (cur_hdg + float(wm_rt.get("roof_turn_deg") or 0.0)) % 360.0,
                        "dist_m": max(12.0, min(34.0, float(wm_rt.get("roof_dist_m") or 20.0))),
                    })
            if not candidates:
                self.drone.set_gimbal(-25.0)
                self.drone.hover(from_watchdog=False)
                return {
                    "ok": False,
                    "summary": "Nach 360°-Rundumblick kein geeignetes Hausdach im Sichtfeld erkannt. Drohne schwebt sicher.",
                }
        else:
            cur_hdg = float(self.drone.get_status().get("heading_deg") or 0.0)
            candidates = [{
                "id": None,
                "label": "manual_target",
                "world_hdg": (cur_hdg + turn_deg) % 360.0,
                "dist_m": max(10.0, forward_m if forward_m >= 1.0 else 18.0),
            }]

        def _try_center_and_land(alt_n: float, ultra_n: Optional[float], surf_n: float, flown_so_far: float) -> Optional[Dict[str, Any]]:
            self.drone.set_gimbal(-80.0)
            self._log(
                f"[SKILL OVER-LAND] DACH UNTER DROHNE BESTÄTIGT! (Baro {alt_n:.1f}m - Ultra {ultra_n:.1f}m = Dachhöhe {surf_n:.1f}m) -> zentriere +1.6m..."
            )
            self.drone.move_forward(min(max_cmd_step, 1.6), desk_mode=self._desk_mode())
            if not self._sleep_interruptible(0.35):
                return {"ok": False, "summary": "Gestoppt."}
            ok2, _, u2, h2 = self._confirm_roof_underneath(min_h_m=2.6)
            if not ok2:
                self._log("[SKILL OVER-LAND] Dachkante erreicht -> 1.5 m zurück auf Dach!")
                self.drone.move_backward(min(max_cmd_step, 1.5), desk_mode=self._desk_mode())
                if not self._sleep_interruptible(0.35):
                    return {"ok": False, "summary": "Gestoppt."}
                ok3, _, u3, h3 = self._confirm_roof_underneath(min_h_m=2.6)
                if not ok3:
                    return None
                u2, h2 = u3, h3
            self._log(f"[SKILL OVER-LAND] Dachmitte bestätigt (Dachhöhe {h2:.1f}m, Ultra {u2:.1f}m) -> setze sanft auf!")
            res = self.drone.land(desk_mode=self._desk_mode())
            if not isinstance(res, dict) or not res.get("ok") or res.get("simulated"):
                self.drone.set_gimbal(-25.0)
                return {
                    "ok": False,
                    "summary": f"Landung NICHT abgeschlossen (Fehler/Verbindungsverlust): {res.get('error') or res.get('message')}",
                }
            st_end = self.drone.get_status()
            end_alt = float(st_end.get("rel_alt_m") or 0.0)
            if st_end.get("armed") and end_alt > 16.0:
                return {
                    "ok": False,
                    "end_alt_m": round(end_alt, 2),
                    "summary": f"Landung unvollständig – Drohne befindet sich noch auf {end_alt:.1f} m Höhe (armed=True)!",
                }
            if end_alt < 2.5:
                return {
                    "ok": False,
                    "end_alt_m": round(end_alt, 2),
                    "summary": f"Achtung: Drohne hat auf Bodenniveau ({end_alt:.1f} m) statt auf einem Hausdach aufgesetzt!",
                }
            return {
                "ok": True,
                "end_alt_m": round(end_alt, 2),
                "summary": f"Echte Dachlandung erfolgreich abgeschlossen (Endhöhe {end_alt:.1f} m auf Hausdach, Anflug {flown_so_far:.1f} m): {res.get('message')}",
            }

        total_flown_m = 0.0
        best_surf_h = 0.0

        # 2) Gezielter Anflug auf bis zu 2 Haus-Kandidaten mit LIVE-Ultraschall-Dachfang während des Flugs!
        for c_idx, cand in enumerate(candidates[:2]):
            if self._stop_ev.is_set():
                return {"ok": False, "summary": "Gestoppt."}

            # Exakten Kurs & Distanz aus aktueller 3D-Position zum gespeicherten Haus-Zielpunkt berechnen!
            tgt_enu = cand.get("target_enu")
            if wm is not None and isinstance(tgt_enu, (list, tuple)) and len(tgt_enu) >= 2:
                cur_e, cur_n = wm.drone_enu[0], wm.drone_enu[1]
                de_t, dn_t = float(tgt_enu[0]) - cur_e, float(tgt_enu[1]) - cur_n
                target_hdg = (math.degrees(math.atan2(de_t, dn_t)) + 360.0) % 360.0
                est_to_tgt = math.hypot(de_t, dn_t)
            else:
                target_hdg = float(cand["world_hdg"])
                est_to_tgt = float(cand["dist_m"])
            max_leg_m = max(24.0, min(42.0, est_to_tgt + 10.0))
            self.drone.set_gimbal(-32.0)
            cur_hdg = float(self.drone.get_status().get("heading_deg") or 0.0)
            delta_hdg = ((target_hdg - cur_hdg + 180.0) % 360.0) - 180.0
            self._log(
                f"[SKILL OVER-LAND] Haus-Anflug {c_idx + 1}/{min(2, len(candidates))}: "
                f"drehe um {delta_hdg:+.0f}° auf Kurs {target_hdg:.0f}° (Ziel ~{est_to_tgt:.0f}m, Gimbal -32°)"
            )
            if abs(delta_hdg) >= 5.0 and not self._turn_exact(delta_hdg):
                return {"ok": False, "summary": "Gestoppt."}

            start_enu = tuple(wm.drone_enu[:2]) if wm is not None else (0.0, 0.0)
            leg_flown_m = 0.0

            if is_sim:
                # EIN flüssiger, unterbrechungsfreier Gleitflug bei sanften 1.65 m/s (KEIN 2-Sekunden-Stop-and-Go!)
                # 20-Hz-Callback überwacht live Ultraschall-Dachfang + Strecke + Fortschrittslog!
                glide_v = min(1.65, cruise_v)
                glide_dur = min(21.0, max_leg_m / max(0.8, glide_v) + 4.5)
                glide_state = {
                    "roof_hits": 0,
                    "roof_detected_t": 0.0,
                    "roof_captured": False,
                    "best_h": 0.0,
                    "last_log_t": 0.0,
                }

                def _glide_cb(live_st: Dict[str, Any]) -> bool:
                    nonlocal leg_flown_m, best_surf_h
                    if self._stop_ev.is_set():
                        return True
                    if wm is not None:
                        cur_enu = wm.drone_enu[:2]
                        leg_flown_m = math.hypot(cur_enu[0] - start_enu[0], cur_enu[1] - start_enu[1])
                    alt_l = float(live_st.get("rel_alt_m") or 0.0)
                    u_l = live_st.get("downward_ultrasonic_m")
                    if do_land and not is_city and u_l is not None and 0.25 <= float(u_l) <= 6.5:
                        sh = alt_l - float(u_l)
                        if sh >= 2.8:
                            glide_state["roof_hits"] += 1
                            glide_state["best_h"] = max(glide_state["best_h"], sh)
                            best_surf_h = max(best_surf_h, sh)
                            if glide_state["roof_hits"] >= 4 and glide_state["roof_detected_t"] == 0.0:
                                glide_state["roof_detected_t"] = time.monotonic()
                                self._log(
                                    f"[SKILL OVER-LAND] Hausdach erfasst (Dachhöhe {sh:.1f}m, Ultra {float(u_l):.1f}m) -> gleite weich in Dachmitte..."
                                )
                        else:
                            if glide_state["roof_detected_t"] == 0.0:
                                glide_state["roof_hits"] = 0
                    elif glide_state["roof_detected_t"] == 0.0:
                        glide_state["roof_hits"] = 0

                    # Nach Dacherkennung noch 0.85 s weich in die Dachmitte weiter gleiten (~1.4 m), dann sanft stoppen!
                    if glide_state["roof_detected_t"] > 0.0 and (time.monotonic() - glide_state["roof_detected_t"]) >= 0.85:
                        glide_state["roof_captured"] = True
                        return True

                    now_t = time.monotonic()
                    if (now_t - glide_state["last_log_t"]) >= 2.5:
                        glide_state["last_log_t"] = now_t
                        u_txt = f"{float(u_l):.1f}m" if u_l is not None else ">8m"
                        self._log(
                            f"[SKILL OVER-LAND] Gleitflug Haus {c_idx + 1} (Alt {alt_l:.1f}m, Ultra {u_txt}): {leg_flown_m:.1f}/{max_leg_m:.0f}m"
                        )
                    return leg_flown_m >= max_leg_m

                def _visual_home_yaw(_live_st: Dict[str, Any]) -> float:
                    """Sanftes visuelles Nachführen (max ±12°/s) direkt auf das nächste echte Haus im unteren Bildbereich."""
                    if glide_state["roof_detected_t"] > 0.0:
                        return 0.0  # Über dem Dach exakt geradeaus halten!
                    with self.state.lock:
                        dets_l = list(getattr(self.state, "yolo_objects", []) or [])
                    best_ox = None
                    best_sc = -1e9
                    for dl in dets_l:
                        lb = str(dl.get("label") or "").lower()
                        if lb not in ("building_wall", "building_roof"):
                            continue
                        wm_l = float(dl.get("width_m") or 0.0)
                        hm_l = float(dl.get("height_m") or 0.0)
                        if lb == "building_wall" and (wm_l < 4.5 or wm_l > 26.0 or hm_l < 2.8):
                            continue
                        oy = float(dl.get("offset_y") if dl.get("offset_y") is not None else -0.5)
                        if oy < -0.10:
                            continue
                        df = float(dl.get("d_front_m") or dl.get("d_center_m") or 25.0)
                        if not (4.0 <= df <= 28.0):
                            continue
                        ox = float(dl.get("offset_x") if dl.get("offset_x") is not None else 0.0)
                        sc = (30.0 - df) + oy * 20.0 - abs(ox) * 10.0
                        if sc > best_sc:
                            best_sc = sc
                            best_ox = ox
                    if best_ox is not None and abs(best_ox) >= 0.14:
                        return max(-12.0, min(12.0, best_ox * 16.0))
                    return 0.0

                mv_res = self.drone.move_velocity(
                    forward_mps=glide_v,
                    duration_s=glide_dur,
                    desk_mode=self._desk_mode(),
                    stop_cb=_glide_cb,
                    yaw_cb=_visual_home_yaw if (do_land and not is_city) else None,
                )
                if isinstance(mv_res, dict) and not mv_res.get("ok") and not glide_state["roof_captured"]:
                    self._log(f"[SKILL OVER-LAND] Gleitflug gestoppt ({mv_res.get('error')}).")

                if do_land and not is_city:
                    ok_r, alt_now, ultra_now, surf_h = self._confirm_roof_underneath(min_h_m=2.6)
                    if surf_h is not None:
                        best_surf_h = max(best_surf_h, surf_h)
                    if ok_r and surf_h is not None:
                        self.drone.set_gimbal(-80.0)
                        self._log(
                            f"[SKILL OVER-LAND] Ruhig über Dachmitte (Dachhöhe {surf_h:.1f}m, Ultra {ultra_now:.1f}m) -> setze sanft auf!"
                        )
                        res = self.drone.land(desk_mode=self._desk_mode())
                        if not isinstance(res, dict) or not res.get("ok") or res.get("simulated"):
                            self.drone.set_gimbal(-25.0)
                            return {
                                "ok": False,
                                "summary": f"Landung NICHT abgeschlossen (Fehler/Verbindungsverlust): {res.get('error') or res.get('message')}",
                            }
                        st_end = self.drone.get_status()
                        end_alt = float(st_end.get("rel_alt_m") or 0.0)
                        if end_alt < 2.5:
                            return {
                                "ok": False,
                                "end_alt_m": round(end_alt, 2),
                                "summary": f"Achtung: Drohne hat auf Bodenniveau ({end_alt:.1f} m) statt auf einem Hausdach aufgesetzt!",
                            }
                        return {
                            "ok": True,
                            "end_alt_m": round(end_alt, 2),
                            "summary": f"Saubere Dachlandung erfolgreich abgeschlossen (Endhöhe {end_alt:.1f} m auf Hausdach, Anflug {total_flown_m + leg_flown_m:.1f} m): {res.get('message')}",
                        }
                    elif glide_state["roof_captured"]:
                        # Falls im Auslauf minimal über Dachkante gerutscht -> 1.5 m sanft zurück & prüfen
                        self._log("[SKILL OVER-LAND] Minimal über Dachkante -> 1.5 m sanft zurück...")
                        self.drone.move_backward(min(max_cmd_step, 1.5), desk_mode=self._desk_mode())
                        if self._sleep_interruptible(0.3):
                            ok_b, alt_b, ultra_b, surf_b = self._confirm_roof_underneath(min_h_m=2.6)
                            if ok_b and surf_b is not None:
                                landed = _try_center_and_land(alt_b, ultra_b, surf_b, total_flown_m + leg_flown_m)
                                if landed is not None:
                                    return landed
            else:
                stalled_steps = 0
                for burst_i in range(14):
                    if self._stop_ev.is_set():
                        return {"ok": False, "summary": "Gestoppt."}
                    if do_land and not is_city:
                        ok_r, alt_now, ultra_now, surf_h = self._confirm_roof_underneath(min_h_m=2.8)
                        if surf_h is not None:
                            best_surf_h = max(best_surf_h, surf_h)
                        if ok_r and surf_h is not None:
                            landed = _try_center_and_land(alt_now, ultra_now, surf_h, total_flown_m + leg_flown_m)
                            if landed is not None:
                                return landed
                            self.drone.set_gimbal(-32.0)
                    if leg_flown_m >= max_leg_m:
                        break
                    prev_leg = leg_flown_m
                    mv_res = self.drone.move_forward(min(max_cmd_step, 2.0), desk_mode=self._desk_mode())
                    if isinstance(mv_res, dict) and not mv_res.get("ok"):
                        break
                    if wm is not None:
                        cur_enu = wm.drone_enu[:2]
                        leg_flown_m = math.hypot(cur_enu[0] - start_enu[0], cur_enu[1] - start_enu[1])
                    else:
                        leg_flown_m += 2.0
                    if (leg_flown_m - prev_leg) < 0.25:
                        stalled_steps += 1
                        if stalled_steps >= 3:
                            break
                    else:
                        stalled_steps = 0

            total_flown_m += leg_flown_m
            if not do_land:
                self.drone.hover(from_watchdog=False)
                return {"ok": True, "summary": f"Überflug auf {cruise_alt:.1f}m ({total_flown_m:.1f}m) abgeschlossen – Hover aktiv."}

            # CityEnviron: nach Anflug auf 14m sinken und prüfen
            if is_city:
                self.drone.set_altitude(14.0, desk_mode=self._desk_mode())
                if not self._sleep_interruptible(0.45):
                    return {"ok": False, "summary": "Gestoppt."}
                ok_r, alt_now, ultra_now, surf_h = self._confirm_roof_underneath(min_h_m=2.8)
                if ok_r and surf_h is not None:
                    landed = _try_center_and_land(alt_now, ultra_now, surf_h, total_flown_m)
                    if landed is not None:
                        return landed

            # Kurzer Quer-Gleitflug (+4m rechts / -8m links) mit LIVE-Ultraschall-Dachfang während der Bewegung!
            if is_sim and not self._stop_ev.is_set():
                for side_name, right_v, dur_s in (("rechts +4.0m", 1.5, 3.0), ("links -8.0m", -1.5, 5.2)):
                    self._log(f"[SKILL OVER-LAND] Quer-Prüfung {side_name} nach Dachkante...")
                    lat_hits = {"n": 0, "t": 0.0}

                    def _lat_cb(lst: Dict[str, Any]) -> bool:
                        if self._stop_ev.is_set():
                            return True
                        al = float(lst.get("rel_alt_m") or 0.0)
                        ul = lst.get("downward_ultrasonic_m")
                        if ul is not None and 0.25 <= float(ul) <= 6.5 and (al - float(ul)) >= 2.8:
                            lat_hits["n"] += 1
                            if lat_hits["n"] >= 3 and lat_hits["t"] == 0.0:
                                lat_hits["t"] = time.monotonic()
                        elif lat_hits["t"] == 0.0:
                            lat_hits["n"] = 0
                        return lat_hits["t"] > 0.0 and (time.monotonic() - lat_hits["t"]) >= 0.65

                    self.drone.move_velocity(
                        right_mps=right_v, duration_s=dur_s, desk_mode=self._desk_mode(), stop_cb=_lat_cb
                    )
                    if not self._sleep_interruptible(0.25):
                        return {"ok": False, "summary": "Gestoppt."}
                    ok_r, alt_now, ultra_now, surf_h = self._confirm_roof_underneath(min_h_m=2.6)
                    if surf_h is not None:
                        best_surf_h = max(best_surf_h, surf_h)
                    if ok_r and surf_h is not None:
                        self.drone.set_gimbal(-80.0)
                        self._log(
                            f"[SKILL OVER-LAND] Dach im Quer-Check bestätigt (Dachhöhe {surf_h:.1f}m, Ultra {ultra_now:.1f}m) -> setze sanft auf!"
                        )
                        res = self.drone.land(desk_mode=self._desk_mode())
                        if isinstance(res, dict) and res.get("ok") and not res.get("simulated"):
                            st_end = self.drone.get_status()
                            end_alt = float(st_end.get("rel_alt_m") or 0.0)
                            if end_alt >= 2.5:
                                return {
                                    "ok": True,
                                    "end_alt_m": round(end_alt, 2),
                                    "summary": f"Saubere Dachlandung erfolgreich abgeschlossen (Endhöhe {end_alt:.1f} m auf Hausdach, Anflug {total_flown_m:.1f} m): {res.get('message')}",
                                }

            self._log(f"[SKILL OVER-LAND] Haus-Richtung {c_idx + 1} ohne Dachkontakt -> schaue mit Gimbal -25° weiter...")
            self.drone.set_gimbal(-25.0)

        self.drone.set_gimbal(-25.0)
        self.drone.hover(from_watchdog=False)
        return {
            "ok": False,
            "summary": (
                f"Dachlandung abgebrochen: Kein erhöhtes Hausdach unter der Drohne bestätigt "
                f"(max. gemessene Oberflächenhöhe {best_surf_h:.1f} m < 2.8 m). Drohne schwebt mit Horizontblick (-25°)!"
            ),
        }

    # ------------------------------------------------------------------
    # SKILL 4b (AP4): Präzisionslandung auf beliebigem Ziel (Auto, Landepad, Dach)
    #                 per geschlossenem 20-Hz Nadir-Visual-Servoing (-90° Gimbal + vel_cb)
    # ------------------------------------------------------------------
    def _skill_land_on_target(self, params: Dict[str, Any]) -> Dict[str, Any]:
        req_track_id = params.get("track_id")
        if req_track_id is not None and int(req_track_id) <= 0:
            req_track_id = None
        else:
            req_track_id = int(req_track_id) if req_track_id is not None else None
        target_label = str(params.get("target_label") or "car").strip().lower()
        req_approach_alt = float(params.get("approach_alt_m") or 0.0)

        wm = getattr(self.state, "world_model", None)
        st0 = self.drone.get_status()
        is_sim = bool(st0.get("airsim_connected") or st0.get("flight_mode") == "AIRSIM_3D")

        # Optik-Konstanten (16:9 Mavic Pro Kamera, HFOV = 78.8°)
        hfov_deg = 78.8
        tan_h = math.tan(math.radians(hfov_deg / 2.0))
        tan_v = tan_h * (9.0 / 16.0)

        def _label_set(lbl_str: str) -> set:
            syn = {
                "auto": {"car", "van", "truck", "bus"},
                "fahrzeug": {"car", "van", "truck", "bus"},
                "car": {"car", "van", "truck"},
                "haus": {"building_roof", "building_wall"},
                "hausdach": {"building_roof", "building_wall"},
                "dach": {"building_roof", "building_wall"},
                "landepad": {"landing_pad", "ar_marker"},
                "pad": {"landing_pad", "ar_marker"},
            }
            return syn.get(lbl_str.lower().strip(), {lbl_str.lower().strip()})

        allowed_labels = _label_set(target_label)

        def _person_near_enu(enu_pt: Tuple[float, float], min_clear_m: float = 5.0) -> Optional[float]:
            for o in self._get_objects():
                if str(o.get("label") or "").lower() == "person" and o.get("enu_m"):
                    d = math.hypot(float(o["enu_m"][0]) - enu_pt[0], float(o["enu_m"][1]) - enu_pt[1])
                    if d < min_clear_m:
                        return round(d, 2)
            if wm is not None:
                try:
                    with wm.lock:
                        now_m = time.monotonic()
                        for lm in wm._landmarks.values():
                            if lm.get("label") == "person" and (now_m - float(lm.get("last_seen_mono", 0.0))) <= 12.0:
                                d = math.hypot(float(lm["enu_m"][0]) - enu_pt[0], float(lm["enu_m"][1]) - enu_pt[1])
                                if d < min_clear_m:
                                    return round(d, 2)
                except Exception:
                    pass
            return None

        def _resolve_initial_target() -> Optional[Dict[str, Any]]:
            # 1) Live-Sichtung (bevorzugt feste track_id)
            live = self._find_target(target_label, track_id=req_track_id)
            if live is not None:
                if req_track_id is None or int(live.get("id", -1)) == req_track_id:
                    return live
            # 2) WorldModel3D-Landmark (per track_id oder nächstes frisches Objekt der Klasse)
            if wm is not None:
                if req_track_id is not None and hasattr(wm, "get_landmark_by_id"):
                    lm = wm.get_landmark_by_id(req_track_id)
                    if lm is not None:
                        return lm
                now_m = time.monotonic()
                cands = []
                with wm.lock:
                    for lm in wm._landmarks.values():
                        if str(lm.get("label", "")).lower() in allowed_labels and not lm.get("unconfirmed"):
                            ego = wm._compute_landmark_ego_locked(lm, now_m)
                            if ego.get("age_s", 999.0) <= 45.0 and ego.get("dist_m", 999.0) <= 45.0:
                                ego["height_m"] = float(lm.get("height_m") or 0.0)
                                cands.append(ego)
                if cands:
                    cands.sort(key=lambda c: float(c.get("dist_m", 999.0)))
                    return cands[0]
            return None

        # Falls am Boden -> erst auf 8.5 m Übersichtshöhe abheben; wenn bereits höher in der Luft -> Höhe halten!
        cur_alt0 = float(self.drone.get_status().get("rel_alt_m") or 0.0)
        init_air_alt = max(8.5, req_approach_alt) if req_approach_alt > 0 else max(8.5, min(22.0, cur_alt0))
        ok_air, air_msg = self._ensure_airborne(init_air_alt)
        if not ok_air:
            return {"ok": False, "summary": air_msg}

        # Zuerst mit aktuellem Gimbal prüfen (nicht wegschauen, falls Ziel bereits im Bild!)
        tgt = _resolve_initial_target()
        if tgt is None:
            self.drone.set_gimbal(-30.0)
            if not self._sleep_interruptible(0.45):
                return {"ok": False, "summary": "Gestoppt."}
            tgt = _resolve_initial_target()
        # Falls Ziel noch nicht im Sichtfeld: kurzer flüssiger 360°-Suchschwenk bei -30° Gimbal!
        if tgt is None and is_sim:
            self._log(f"[LAND_ON_TARGET] Ziel '{target_label}' noch nicht im Bild -> 360°-Suche...")
            found_box: Dict[str, Any] = {"tgt": None}

            def _find_cb(_lst: Dict[str, Any]) -> bool:
                if self._stop_ev.is_set():
                    return True
                t_cand = _resolve_initial_target()
                if t_cand is not None:
                    found_box["tgt"] = t_cand
                    return True
                return False

            self.drone.move_velocity(yaw_rate_dps=24.0, duration_s=16.5, desk_mode=self._desk_mode(), stop_cb=_find_cb)
            tgt = found_box["tgt"] or _resolve_initial_target()

        if tgt is None:
            self.drone.hover(from_watchdog=False)
            return {
                "ok": False,
                "summary": f"Präzisionslandung abgebrochen: Ziel '{target_label}' (ID {req_track_id}) nicht gefunden. Drohne schwebt sicher.",
            }

        # 1) Ziel fixieren + Sicherheitsprüfungen (moving / Person < 5m)
        fixed_id = int(tgt["id"])
        tgt_label_actual = str(tgt.get("label") or target_label).lower()
        allowed_labels.add(tgt_label_actual)

        if str(tgt.get("motion_state") or "").lower() == "moving" or float(tgt.get("speed_ms") or 0.0) >= 0.9:
            self.drone.hover(from_watchdog=False)
            return {
                "ok": False,
                "target_id": fixed_id,
                "summary": f"Präzisionslandung abgebrochen: Ziel #{fixed_id} ({tgt_label_actual}) bewegt sich ({tgt.get('speed_ms')} m/s)!",
            }

        tgt_enu_raw = tgt.get("enu_m") or [0.0, 0.0, 0.0]
        last_tgt_enu: Tuple[float, float] = (float(tgt_enu_raw[0]), float(tgt_enu_raw[1]))
        p_near = _person_near_enu(last_tgt_enu, min_clear_m=5.0)
        if p_near is not None:
            self.drone.hover(from_watchdog=False)
            return {
                "ok": False,
                "target_id": fixed_id,
                "summary": f"Präzisionslandung abgebrochen: Person nur {p_near:.1f} m (< 5,0 m) vom Landeziel #{fixed_id} entfernt!",
            }

        # Erwartete Oberkante des Ziels (Auto ~1.6-1.8m, Dach ~6-9m, Pad ~0.1m)
        raw_h = float(tgt.get("height_m") or 0.0)
        default_top = 1.65 if tgt_label_actual in ("car", "van", "truck") else (6.5 if "building" in tgt_label_actual else 0.2)
        expected_top_m = round(max(0.15, min(14.0, float(tgt_enu_raw[2]) + (raw_h if 0.3 <= raw_h <= 12.0 else default_top))), 2)
        if tgt_label_actual in ("car", "van", "truck"):
            expected_top_m = max(1.2, min(2.8, expected_top_m))

        cur_alt_start = float(self.drone.get_status().get("rel_alt_m") or 0.0)
        cur_gim_start = float(self.drone.get_status().get("gimbal_pitch_deg") or 0.0)
        # Wenn das Ziel bereits im Nadir-Blick sichtbar ist, aktuelle Flughöhe als Start-Lock-Höhe behalten (nicht blind tiefer gehen!)
        already_nadir_start = (
            cur_gim_start <= -75.0
            and tgt.get("offset_x") is not None
            and abs(float(tgt.get("offset_x", 1.0))) <= 0.85
            and abs(float(tgt.get("offset_y", 1.0))) <= 0.85
        )
        approach_alt = (
            max(6.0, min(24.0, req_approach_alt))
            if req_approach_alt > 0.5
            else max(8.5, min(22.0, round(max(expected_top_m + 6.5, cur_alt_start if already_nadir_start else 0.0), 1)))
        )

        # AP3: Landeziel-ID am Seitenradar ausnehmen (alle anderen Hindernisse bremsen weiter!)
        if hasattr(self.state, "set_landing_target_id"):
            self.state.set_landing_target_id(fixed_id)

        try:
            self._log(
                f"[LAND_ON_TARGET] Ziel #{fixed_id} ({tgt_label_actual}) fixiert bei ENU {last_tgt_enu}, "
                f"erw. Oberkante {expected_top_m:.1f}m -> Anflughöhe {approach_alt:.1f}m"
            )
            ok_alt, alt_msg = self._ensure_airborne(approach_alt)
            if not ok_alt:
                return {"ok": False, "target_id": fixed_id, "summary": alt_msg}

            # 2) Visuell geführter Anflug zur 3D-Position des Ziels mit schrittweisem Gimbal-Nachführen (-35° -> -65° -> -90°)
            #    Damit die Drohne auch bei monokularer Tiefen-Ungenauigkeit exakt über das Auto gleitet!
            def _fly_to_enu(dest_e: float, dest_n: float, target_gimbal: float = -90.0) -> bool:
                if wm is None:
                    return True
                cur_e, cur_n = wm.drone_enu[0], wm.drone_enu[1]
                de, dn = dest_e - cur_e, dest_n - cur_n
                dist_h = math.hypot(de, dn)
                cur_alt_a = float(self.drone.get_status().get("rel_alt_m") or approach_alt)
                if dist_h <= 2.2:
                    self.drone.set_gimbal(target_gimbal)
                    return True
                des_hdg = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
                cur_hdg = float(self.drone.get_status().get("heading_deg") or 0.0)
                delta = ((des_hdg - cur_hdg + 180.0) % 360.0) - 180.0
                if abs(delta) >= 6.0 and not self._turn_exact(delta):
                    return False

                glide_v = min(1.5, float(getattr(self.drone.safety, "SOFT_MAX_SPEED_MPS", 2.0)))
                # Geometrisch korrekter Start-Gimbalwinkel direkt auf das Ziel (verhindert Vorbeischauen!)
                h_rel_a = max(1.5, cur_alt_a - expected_top_m)
                init_gim = max(-90.0, min(-30.0, -math.degrees(math.atan2(h_rel_a, max(0.5, dist_h)))))
                self.drone.set_gimbal(init_gim)
                app_state = {"cur_gim": init_gim, "last_gim_t": time.monotonic(), "over_ticks": 0}

                def _app_vel_cb(live_st: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
                    nonlocal last_tgt_enu
                    if self._stop_ev.is_set():
                        return None
                    live_t = self._find_target(tgt_label_actual, track_id=fixed_id)
                    if live_t is None:
                        # Fallback auf gleiche Klasse NUR innerhalb 3.5 m der bekannten Zielposition (kein Sprung auf anderes Auto!)
                        cand_t = self._find_target(tgt_label_actual)
                        if cand_t is not None and cand_t.get("enu_m"):
                            c_enu = cand_t["enu_m"]
                            if math.hypot(float(c_enu[0]) - last_tgt_enu[0], float(c_enu[1]) - last_tgt_enu[1]) <= 3.5:
                                live_t = cand_t
                    ce, cn = wm.drone_enu[0], wm.drone_enu[1]
                    if live_t is not None:
                        if live_t.get("enu_m"):
                            last_tgt_enu = (float(live_t["enu_m"][0]), float(live_t["enu_m"][1]))
                        ox_a = float(live_t.get("offset_x") or 0.0)
                        oy_a = float(live_t.get("offset_y") or 0.0)
                        now_t = time.monotonic()
                        # Wenn Ziel nach unten im Bild wandert -> Gimbal schrittweise bis -90° nachziehen!
                        if oy_a > 0.25 and app_state["cur_gim"] > -88.0 and (now_t - app_state["last_gim_t"]) > 0.35:
                            next_g = max(-90.0, app_state["cur_gim"] - 18.0)
                            app_state["cur_gim"] = next_g
                            app_state["last_gim_t"] = now_t
                            try:
                                self.drone.set_gimbal(next_g, smooth=False)
                            except TypeError:
                                self.drone.set_gimbal(next_g)
                        # Bei Gimbal <= -75° und Ziel im Nadir-Bild sichtbar -> sofort an 20-Hz Nadir-Servo übergeben!
                        if app_state["cur_gim"] <= -75.0 and abs(oy_a) < 0.65 and abs(ox_a) < 0.65:
                            app_state["over_ticks"] += 1
                            if app_state["over_ticks"] >= 2:
                                return None
                        # Sanftes visuelles Nachführen (Vorwärts + seitliche Zentrierung + Gier-Korrektur)
                        if app_state["cur_gim"] <= -65.0:
                            fwd_v = max(-0.45, min(0.85, -oy_a * 1.15 + (0.20 if app_state["cur_gim"] > -85.0 else 0.0)))
                            lat_v = max(-0.45, min(0.45, ox_a * 0.90))
                            return (fwd_v, lat_v, 0.0, 0.0)
                        yaw_corr = max(-14.0, min(14.0, ox_a * 22.0))
                        fwd_v = glide_v if oy_a < 0.15 else max(0.35, glide_v * 0.55)
                        return (fwd_v, 0.0, 0.0, yaw_corr)

                    de_r = last_tgt_enu[0] - ce
                    dn_r = last_tgt_enu[1] - cn
                    rem = math.hypot(de_r, dn_r)
                    if rem <= 1.2:
                        return None
                    # Exakte Body-Frame-Zerlegung Richtung last_tgt_enu (kein blindes Überschießen!)
                    hdg_r = math.radians(float(live_st.get("heading_deg") or 0.0))
                    b_fwd = de_r * math.sin(hdg_r) + dn_r * math.cos(hdg_r)
                    b_right = de_r * math.cos(hdg_r) - dn_r * math.sin(hdg_r)
                    spd = min(glide_v, max(0.40, rem * 0.45))
                    return (spd * (b_fwd / rem), spd * (b_right / rem), 0.0, 0.0)

                dur_est = min(24.0, max(8.0, dist_h / max(0.6, glide_v) + 6.0))
                self.drone.move_velocity(
                    forward_mps=0.0, duration_s=dur_est, desk_mode=self._desk_mode(), vel_cb=_app_vel_cb
                )
                self.drone.set_gimbal(target_gimbal)
                return not self._stop_ev.is_set()

            # 2) Falls Ziel bereits im Nadir-Blick (Gimbal <= -75°) sauber im Sichtfeld liegt -> direkt ins 20-Hz Visual Servoing!
            cur_gim_now = float(self.drone.get_status().get("gimbal_pitch_deg") or 0.0)
            live_already_nadir = (
                cur_gim_now <= -75.0
                and tgt.get("offset_x") is not None
                and abs(float(tgt.get("offset_x", 1.0))) <= 0.85
                and abs(float(tgt.get("offset_y", 1.0))) <= 0.85
            )
            if not live_already_nadir:
                if not _fly_to_enu(last_tgt_enu[0], last_tgt_enu[1], target_gimbal=-90.0):
                    return {"ok": False, "target_id": fixed_id, "summary": "Gestoppt."}
                if not self._sleep_interruptible(0.45):
                    return {"ok": False, "target_id": fixed_id, "summary": "Gestoppt."}

            # Hilfsfunktion: Ziel im Nadir-Bild per fester ID (oder bei Nadir-Re-ID direkt unter Drohne) finden
            def _find_nadir_target() -> Optional[Dict[str, Any]]:
                nonlocal fixed_id, last_tgt_enu
                objs = self._get_objects()
                by_id = next((o for o in objs if int(o.get("id", -1)) == fixed_id), None)
                if by_id is not None:
                    if by_id.get("enu_m"):
                        last_tgt_enu = (float(by_id["enu_m"][0]), float(by_id["enu_m"][1]))
                    return by_id
                # Falls das Modell im -90°-Nadir-Blick eine neue ID im Sichtfeld vergeben hat -> sauber übernehmen
                same = [
                    o for o in objs
                    if str(o.get("label", "")).lower() in allowed_labels
                    and math.hypot(float(o.get("offset_x", 1.0)), float(o.get("offset_y", 1.0))) <= 1.15
                ]
                if same:
                    same.sort(key=lambda o: math.hypot(float(o.get("offset_x", 1.0)), float(o.get("offset_y", 1.0))))
                    cand = same[0]
                    new_id = int(cand["id"])
                    if new_id != fixed_id:
                        fixed_id = new_id
                        if hasattr(self.state, "set_landing_target_id"):
                            self.state.set_landing_target_id(fixed_id)
                    if cand.get("enu_m"):
                        last_tgt_enu = (float(cand["enu_m"][0]), float(cand["enu_m"][1]))
                    return cand
                return None

            # 3) Erfassen im -90°-Nadir-Blick: Ziel muss in 3 aufeinanderfolgenden Frames erkannt sein!
            self.drone.set_gimbal(-90.0)
            acquired_frames = 0
            last_seq = -1
            last_acq_obj: Optional[Dict[str, Any]] = None
            t_acq_end = time.monotonic() + 6.0
            while time.monotonic() < t_acq_end and not self._stop_ev.is_set():
                with self.state.lock:
                    seq = int(getattr(self.state, "raw_frame_seq", 0))
                if seq != last_seq:
                    last_seq = seq
                    cand_acq = _find_nadir_target()
                    if cand_acq is not None:
                        acquired_frames += 1
                        last_acq_obj = cand_acq
                        if acquired_frames >= 3:
                            break
                    else:
                        acquired_frames = 0
                time.sleep(0.06)

            if acquired_frames < 3:
                self.drone.hover(from_watchdog=False)
                return {
                    "ok": False,
                    "target_id": fixed_id,
                    "summary": (
                        f"Präzisionslandung abgebrochen: Ziel #{fixed_id} ({tgt_label_actual}) im -90°-Nadir-Blick "
                        "nicht stabil in 3 aufeinanderfolgenden Frames erfasst. Drohne schwebt sicher."
                    ),
                }

            self._log(f"[LAND_ON_TARGET] Ziel #{fixed_id} im -90°-Nadir-Blick erfasst -> starte 20-Hz Visual Servoing!")

            # Skalen-adaptiver Nadir-Template-Tracker (100% Live-RGB-Kamera, Sim-to-Real-identisch):
            # Überbrückt den Nahbereich (< 12 m), wenn das Autodach/Hausdach groß im Bild liegt und YOLO aussetzt.
            tpl_state: Dict[str, Any] = {
                "patch": None,
                "h_ref": 0.0,
                "cx": 0.5,
                "cy": 0.5,
                "last_refresh": 0.0,
            }

            def _get_small_rgb() -> Optional[Any]:
                try:
                    import cv2
                    with self.state.lock:
                        rf = self.state.raw_frame
                        if rf is None:
                            return None
                        frame_copy = rf.copy()
                    return cv2.resize(frame_copy, (320, 180), interpolation=cv2.INTER_AREA)
                except Exception:
                    return None

            def _refresh_template(ox_v: float, oy_v: float, h_now: float, box_h_v: float = 0.18) -> None:
                small = _get_small_rgb()
                if small is None:
                    return
                H, W = small.shape[:2]
                cx_n = max(0.08, min(0.92, 0.5 + 0.5 * ox_v))
                cy_n = max(0.08, min(0.92, 0.5 + 0.5 * oy_v))
                side = int(max(24, min(72, max(0.14, min(0.45, box_h_v)) * H * 0.85)))
                half = side // 2
                cx_p = int(round(cx_n * W))
                cy_p = int(round(cy_n * H))
                x1, x2 = max(0, cx_p - half), min(W, cx_p + half)
                y1, y2 = max(0, cy_p - half), min(H, cy_p + half)
                if (x2 - x1) >= 18 and (y2 - y1) >= 18:
                    tpl_state["patch"] = small[y1:y2, x1:x2].copy()
                    tpl_state["h_ref"] = max(1.0, float(h_now))
                    tpl_state["cx"] = cx_n
                    tpl_state["cy"] = cy_n
                    tpl_state["last_refresh"] = time.monotonic()

            def _track_template_nadir(h_now: float) -> Optional[Tuple[float, float, float]]:
                patch = tpl_state["patch"]
                if patch is None:
                    return None
                small = _get_small_rgb()
                if small is None:
                    return None
                try:
                    import cv2
                    H, W = small.shape[:2]
                    scale = max(0.75, min(1.45, tpl_state["h_ref"] / max(1.2, float(h_now))))
                    tw = max(16, min(W - 12, int(round(patch.shape[1] * scale))))
                    th = max(16, min(H - 12, int(round(patch.shape[0] * scale))))
                    tpl_s = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_LINEAR)
                    # Lokales Suchfenster um letzte bekannte Position (verhindert Sprünge auf Hintergrund!)
                    cx_prev = int(round(tpl_state["cx"] * W))
                    cy_prev = int(round(tpl_state["cy"] * H))
                    pad_x = max(48, tw)
                    pad_y = max(36, th)
                    sx1 = max(0, cx_prev - pad_x)
                    sy1 = max(0, cy_prev - pad_y)
                    sx2 = min(W, cx_prev + pad_x)
                    sy2 = min(H, cy_prev + pad_y)
                    roi = small[sy1:sy2, sx1:sx2]
                    if roi.shape[0] <= th + 2 or roi.shape[1] <= tw + 2:
                        return None
                    res = cv2.matchTemplate(roi, tpl_s, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if float(max_val) < 0.52:
                        return None
                    new_cx = (sx1 + max_loc[0] + tw * 0.5) / float(W)
                    new_cy = (sy1 + max_loc[1] + th * 0.5) / float(H)
                    ox_n = max(-1.0, min(1.0, (new_cx - 0.5) * 2.0))
                    oy_n = max(-1.0, min(1.0, (new_cy - 0.5) * 2.0))
                    tpl_state["cx"] = new_cx
                    tpl_state["cy"] = new_cy
                    # Template sanft bei gutem Match + Höhenänderung nachführen (skalen-adaptiv bis 1.6 m!)
                    now_t = time.monotonic()
                    if float(max_val) >= 0.65 and (
                        (now_t - tpl_state["last_refresh"]) >= 0.45
                        or abs(scale - 1.0) >= 0.14
                    ):
                        _refresh_template(ox_n, oy_n, h_now, box_h_v=min(0.42, (th / float(H)) / 0.85))
                    return (ox_n, oy_n, float(max_val))
                except Exception:
                    return None

            if last_acq_obj is not None:
                st_init = self.drone.get_status()
                h_init = max(1.5, float(st_init.get("rel_alt_m") or approach_alt) - expected_top_m)
                _refresh_template(
                    float(last_acq_obj.get("offset_x") or 0.0),
                    float(last_acq_obj.get("offset_y") or 0.0),
                    h_init,
                    box_h_v=float(last_acq_obj.get("box_h") or 0.18),
                )

            # 4) Geschlossener 20-Hz Zentrier- & Sinkflug über vel_cb (bis zu 3 Verlust-Wiederholungen)
            losses = 0
            last_offset_m = 99.0
            ready_to_land = False
            abort_reason: Optional[str] = None

            while losses < 3 and not ready_to_land and not self._stop_ev.is_set():
                vs_state = {
                    "lost_since": 0.0,
                    "lost_triggered": False,
                    "ready_ticks": 0,
                    "last_log_t": 0.0,
                }

                def _servo_cb(live_st: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
                    nonlocal last_offset_m, ready_to_land, abort_reason
                    if self._stop_ev.is_set():
                        abort_reason = "Gestoppt."
                        return None

                    # Laufende Sicherheitsprüfung: keine Person < 5 m!
                    p_chk = _person_near_enu(last_tgt_enu, min_clear_m=5.0)
                    if p_chk is not None:
                        abort_reason = f"Sicherheitsabbruch: Person in {p_chk:.1f} m Nähe zum Landeziel!"
                        return None

                    alt_now = float(live_st.get("rel_alt_m") or 0.0)
                    u_now = live_st.get("downward_ultrasonic_m")
                    u_valid = (u_now is not None and 0.2 <= float(u_now) <= 7.5)
                    h_above = float(u_now) if u_valid else max(1.2, alt_now - expected_top_m)

                    t_obj = _find_nadir_target()
                    now_t = time.monotonic()
                    track_src = "YOLO"
                    if t_obj is not None:
                        if str(t_obj.get("motion_state") or "").lower() == "moving" or float(t_obj.get("speed_ms") or 0.0) >= 0.9:
                            abort_reason = f"Sicherheitsabbruch: Ziel #{fixed_id} bewegt sich!"
                            return None
                        ox = float(t_obj.get("offset_x") or 0.0)
                        oy = float(t_obj.get("offset_y") or 0.0)
                        if (now_t - tpl_state["last_refresh"]) >= 0.4:
                            _refresh_template(ox, oy, h_above, box_h_v=float(t_obj.get("box_h") or 0.18))
                    else:
                        tpl_hit = _track_template_nadir(h_above)
                        if tpl_hit is not None:
                            ox, oy, _tscore = tpl_hit
                            track_src = f"TPL({_tscore:.2f})"
                        else:
                            if u_valid and float(u_now) < 1.85 and last_offset_m < 0.20:
                                ready_to_land = True
                                return None
                            if vs_state["lost_since"] == 0.0:
                                vs_state["lost_since"] = now_t
                            # Ziel kurz verloren: 1.5 s Position halten!
                            if (now_t - vs_state["lost_since"]) < 1.5:
                                return (0.0, 0.0, 0.0, 0.0)
                            vs_state["lost_triggered"] = True
                            return None

                    vs_state["lost_since"] = 0.0

                    # AP4 exakte Nadir-Fehlerformel in Metern:
                    e_right = ox * h_above * tan_h
                    e_fwd = -oy * h_above * tan_v
                    e_total = math.hypot(e_fwd, e_right)
                    last_offset_m = round(e_total, 3)

                    # Aufsetzbedingung: Ultraschall < 1.65 m UND Fehler < 0.18 m!
                    if u_valid and float(u_now) < 1.65 and e_total < 0.18:
                        vs_state["ready_ticks"] += 1
                        if vs_state["ready_ticks"] >= 3 or e_total < 0.15:
                            ready_to_land = True
                            return None
                    else:
                        vs_state["ready_ticks"] = 0

                    # P-Regler: vx, vy = 0.6 * Fehler, begrenzt auf ±0.5 m/s
                    vx = max(-0.5, min(0.5, 0.6 * e_fwd))
                    vy = max(-0.5, min(0.5, 0.6 * e_right))
                    # Sinken mit 0.4 m/s (oder 0.65 m/s aus großer Höhe > 7 m) NUR wenn Gesamtfehler < 0.3 m + 0.05 * h und Ultraschall >= 1.6 m!
                    tol_m = 0.3 + 0.05 * h_above
                    can_descend = (e_total < tol_m) and ((not u_valid) or float(u_now) >= 1.6)
                    vz_ned = (0.65 if h_above > 7.5 else 0.4) if can_descend else 0.0

                    if (now_t - vs_state["last_log_t"]) >= 1.8:
                        vs_state["last_log_t"] = now_t
                        self._log(
                            f"[LAND_ON_TARGET] Servo #{fixed_id} [{track_src}]: h={h_above:.1f}m, "
                            f"e=({e_fwd:+.2f}m, {e_right:+.2f}m | {e_total:.2f}m), "
                            f"v=({vx:+.2f}, {vy:+.2f}, vz={vz_ned:+.2f})"
                        )
                    return (vx, vy, vz_ned, 0.0)

                mv_res = self.drone.move_velocity(
                    forward_mps=0.0,
                    duration_s=45.0,
                    desk_mode=self._desk_mode(),
                    vel_cb=_servo_cb,
                )

                if abort_reason:
                    self.drone.hover(from_watchdog=False)
                    return {
                        "ok": False,
                        "target_id": fixed_id,
                        "final_offset_m": last_offset_m,
                        "losses": losses,
                        "summary": abort_reason,
                    }
                if ready_to_land:
                    break
                if vs_state["lost_triggered"]:
                    losses += 1
                    self._log(f"[LAND_ON_TARGET] Ziel #{fixed_id} verloren ({losses}/3) -> steige +1.0 m & zurück zur 3D-Position...")
                    if losses >= 3:
                        break
                    cur_alt_l = float(self.drone.get_status().get("rel_alt_m") or approach_alt)
                    self.drone.set_altitude(min(22.0, cur_alt_l + 1.0), desk_mode=self._desk_mode())
                    _fly_to_enu(last_tgt_enu[0], last_tgt_enu[1], target_gimbal=-90.0)
                    continue
                # Falls move_velocity wegen SafetyGate (z.B. Ultraschall < 1.5m!) sauber abbrach -> Landebereitschaft prüfen!
                st_after = self.drone.get_status()
                u_after = st_after.get("downward_ultrasonic_m")
                if u_after is not None and float(u_after) <= 1.65 and last_offset_m < 0.25:
                    ready_to_land = True
                    break
                if isinstance(mv_res, dict) and not mv_res.get("ok"):
                    self.drone.hover(from_watchdog=False)
                    return {
                        "ok": False,
                        "target_id": fixed_id,
                        "final_offset_m": last_offset_m,
                        "losses": losses,
                        "summary": f"Präzisionslandung durch SafetyGate gestoppt: {mv_res.get('error')}",
                    }
                losses += 1

            if not ready_to_land:
                self.drone.hover(from_watchdog=False)
                return {
                    "ok": False,
                    "target_id": fixed_id,
                    "final_offset_m": last_offset_m,
                    "losses": losses,
                    "summary": (
                        f"Präzisionslandung abgebrochen: Ziel #{fixed_id} nach {losses} Verlusten nicht sicher zentriert "
                        f"(letzter Versatz {last_offset_m:.2f} m). Drohne schwebt sicher."
                    ),
                }

            # 5) Finale sanfte Landung auf dem zentrierten Ziel!
            self._log(
                f"[LAND_ON_TARGET] Ziel #{fixed_id} zentriert (Versatz {last_offset_m:.2f} m) -> setze sanft auf!"
            )
            land_res = self.drone.land(desk_mode=self._desk_mode())
            if not isinstance(land_res, dict) or not land_res.get("ok") or land_res.get("simulated"):
                self.drone.hover(from_watchdog=False)
                return {
                    "ok": False,
                    "target_id": fixed_id,
                    "final_offset_m": last_offset_m,
                    "losses": losses,
                    "summary": f"Aufsetzen nicht bestätigt (Hover aktiv): {land_res.get('error') or land_res.get('message')}",
                }

            st_end = self.drone.get_status()
            end_alt = round(float(st_end.get("rel_alt_m") or 0.0), 2)
            alt_diff = round(end_alt - expected_top_m, 2)
            return {
                "ok": True,
                "target_id": fixed_id,
                "target_label": tgt_label_actual,
                "end_alt_m": end_alt,
                "expected_top_m": expected_top_m,
                "alt_diff_m": alt_diff,
                "final_offset_m": last_offset_m,
                "losses": losses,
                "summary": (
                    f"Präzisionslandung auf #{fixed_id} ({tgt_label_actual}) abgeschlossen: "
                    f"Aufsetzhöhe {end_alt:.2f} m (erw. Oberkante {expected_top_m:.2f} m, Δ={alt_diff:+.2f} m), "
                    f"letzter Versatz {last_offset_m:.2f} m, Verluste {losses}."
                ),
            }
        finally:
            if hasattr(self.state, "set_landing_target_id"):
                self.state.set_landing_target_id(None)

    # ------------------------------------------------------------------
    # SKILL 5: Hindernisfreie Korridor-Patrouille mit Foto-Stops & on_detect-Reflex
    # ------------------------------------------------------------------
    def _skill_patrol_corridor(self, params: Dict[str, Any]) -> Dict[str, Any]:
        steps = max(3, min(16, int(params.get("steps", 6))))
        st0 = self.drone.get_status()
        max_alt = 45.0 if st0.get("airsim_connected") else float(getattr(self.drone.safety, "MAX_ALTITUDE_M", 6.0))
        alt_m = max(2.5, min(max_alt, float(params.get("alt_m", 4.0))))
        gimbal_pitch = max(-45.0, min(0.0, float(params.get("gimbal_pitch", -15.0))))
        target_label = params.get("target_label")
        on_detect = str(params.get("on_detect") or "photo_and_continue").strip().lower()

        step_scale = self.drone.get_step_scale() if hasattr(self.drone, "get_step_scale") else 1.0
        planned_m = steps * float(getattr(self.drone.safety, "SOFT_MAX_STEP_M", 0.8)) * step_scale
        ok_energy, energy_msg = self.drone.safety.check_skill_energy(
            self.drone.get_status(), planned_distance_m=planned_m, return_home_m=planned_m
        )
        if not ok_energy:
            return {"ok": False, "summary": energy_msg}

        ok, msg = self._ensure_airborne(alt_m)
        if not ok:
            return {"ok": False, "summary": msg}

        self.drone.set_gimbal(gimbal_pitch)
        photos: List[str] = []
        seen: Dict[str, int] = {}

        for i in range(steps):
            if self._stop_ev.is_set():
                return {"ok": False, "summary": "Gestoppt."}
            st = self.drone.get_status()
            front_d = st.get("front_dist_m")
            objs = self._get_objects()
            for o in objs:
                seen[o["label"]] = seen.get(o["label"], 0) + 1

            if target_label:
                hit = self._find_target(str(target_label))
                if hit is not None and on_detect == "hover_and_ask":
                    self.drone.hover(from_watchdog=False)
                    p = self._take_clean_photo()
                    return {
                        "ok": True,
                        "reflex": "hover_and_ask",
                        "photo": p.get("path"),
                        "summary": f"REFLEX hover_and_ask auf Patrouille: '{hit['label']}' #{hit['id']} erkannt -> Hover! Foto: {p.get('path')}",
                    }

            if front_d is not None and front_d < 5.0:
                self.drone.turn_by(30.0, desk_mode=self._desk_mode())
                self._log(f"[PATROL {i + 1}/{steps}] Hindernis ({front_d}m) -> 30° rechts ausweichen")
            else:
                self.drone.move_forward(0.8, desk_mode=self._desk_mode())
                self._log(f"[PATROL {i + 1}/{steps}] Korridor frei ({front_d}m) -> vorwärts")

            if (i == steps // 2 or i == steps - 1):
                p = self._take_clean_photo()
                if p.get("ok") and p.get("path"):
                    photos.append(p["path"])

            if not self._sleep_interruptible(0.3):
                return {"ok": False, "summary": "Gestoppt."}

        self.drone.hover(from_watchdog=False)
        return {
            "ok": True,
            "photos": photos,
            "summary": f"Patrouille ({steps} Schritte auf {alt_m:.1f}m) beendet. Sichtungen: {seen or 'keine'}, Fotos: {photos}",
        }

    # ------------------------------------------------------------------
    # SKILL 6: Aktive Frontier-Exploration (Overwatch-Kartierung für UGV & Sub-Drohnen!)
    # ------------------------------------------------------------------
    def _skill_explore_unknown(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fliegt autonom die größten unkartierten Grenzbereiche (`Frontiers`) aus `WorldModel3D` an,
        plant sichere 2.5D-A*-Korridore, schwenkt an jedem blinden Fleck zur Schließung der 2.5D-Karte
        und meldet am Ende kartierte Fläche (m²), sichere Landeplätze (LZ) & Engstellen für UGV/Sub-Drohnen.
        """
        st0 = self.drone.get_status()
        is_sim = bool(st0.get("airsim_connected") or st0.get("flight_mode") == "AIRSIM_3D")
        max_alt = 45.0 if is_sim else float(getattr(self.drone.safety, "MAX_ALTITUDE_M", 6.0))
        alt_m = max(6.0 if is_sim else 2.5, min(max_alt, float(params.get("alt_m", 20.0 if is_sim else 5.0))))
        target_area_m2 = max(150.0, min(3000.0, float(params.get("target_area_m2", 750.0))))
        max_waypoints = max(2, min(6, int(params.get("max_waypoints", 4))))
        gimbal_pitch = max(-65.0, min(-15.0, float(params.get("gimbal_pitch", -35.0))))

        wm = getattr(self.state, "world_model", None)
        if wm is None:
            return {"ok": False, "summary": "WorldModel3D nicht initialisiert."}

        step_scale = self.drone.get_step_scale() if hasattr(self.drone, "get_step_scale") else (4.5 if is_sim else 1.0)
        est_dist = max_waypoints * 18.0
        ok_energy, energy_msg = self.drone.safety.check_skill_energy(
            st0, planned_distance_m=est_dist, return_home_m=25.0
        )
        if not ok_energy:
            return {"ok": False, "summary": energy_msg}

        ok, msg = self._ensure_airborne(alt_m)
        if not ok:
            return {"ok": False, "summary": msg}

        self.drone.set_gimbal(gimbal_pitch)
        if not self._sleep_interruptible(0.5):
            return {"ok": False, "summary": "Gestoppt."}

        start_area = wm.mapped_area_m2()
        visited_sectors = set()
        frontiers_visited: List[str] = []
        photos: List[str] = []

        # Kurzer Initial-Schwenk wenn Karte noch sehr klein ist (< 120 m²)
        if start_area < 120.0:
            for _ in range(3):
                if self._stop_ev.is_set():
                    return {"ok": False, "summary": "Gestoppt."}
                self.drone.turn_by(45.0, desk_mode=self._desk_mode())
                if not self._sleep_interruptible(0.45):
                    return {"ok": False, "summary": "Gestoppt."}

        for wp_idx in range(max_waypoints):
            if self._stop_ev.is_set():
                return {"ok": False, "summary": "Gestoppt."}

            # MN3-Fix: O(1) mapped_area_m2() (< 0,01 ms) statt 30 ms get_world_intelligence() in jedem Schritt!
            cur_area = wm.mapped_area_m2()
            # FIX-8: Ziel ist NEU kartierte Fläche. Vorher wurde die Gesamtfläche verglichen -> Skill endete
            # sofort ohne Flug, sobald die Karte schon größer als das Ziel war (870 >= 750 nach 2.2 s).
            gained = cur_area - start_area
            if gained >= target_area_m2:
                self._log(f"[EXPLORE] Ziel-Zuwachs erreicht (+{gained:.0f} m² >= {target_area_m2:.0f} m², gesamt {cur_area:.0f} m²)!")
                break

            # Phase 2.2: Bevorzuge Next-Best-View Planner (`nbv.best()`), Frontier-Liste als Fallback!
            chosen = None
            if self.nbv_planner is not None:
                try:
                    nbv_p = self.nbv_planner.best(n=36, is_sim=is_sim, max_radius_m=28.0)
                    if nbv_p is not None and nbv_p.score > 0.05:
                        chosen = {
                            "sector": f"NBV({int(nbv_p.yaw_deg)}°)",
                            "enu_m": [nbv_p.east_m, nbv_p.north_m, nbv_p.alt_m],
                            "dist_m": round(nbv_p.dist_m, 1),
                            "turn_deg": round(nbv_p.turn_deg, 1),
                            "expected_gain": round(nbv_p.expected_gain, 1),
                        }
                except Exception:
                    chosen = None
            if chosen is None:
                frontiers = wm.get_exploration_frontiers(limit=5)
                chosen = next((f for f in frontiers if f["sector"] not in visited_sectors), frontiers[0] if frontiers else None)
            if chosen is None:
                # Wenn kein Frontier im Nahfeld -> 90° drehen und neu scannen
                self._log("[EXPLORE] Kein direkter Frontier -> 90°-Suchschwenk")
                self.drone.turn_by(45.0, desk_mode=self._desk_mode())
                self.drone.turn_by(45.0, desk_mode=self._desk_mode())
                if not self._sleep_interruptible(0.6):
                    return {"ok": False, "summary": "Gestoppt."}
                continue

            visited_sectors.add(chosen["sector"])
            frontiers_visited.append(f"{chosen['sector']}({chosen['dist_m']}m)")

            # Lokalen 2.5D-A*-Korridor berechnen (visualisiert direkt auf der Cockpit-Minimap!)
            route = wm.plan_route(
                agent_type="uav_overwatch",
                target_enu=(chosen["enu_m"][0], chosen["enu_m"][1]),
                cruise_alt_m=alt_m,
            )
            self._log(
                f"[EXPLORE {wp_idx + 1}/{max_waypoints}] Frontier {chosen['sector']} ({chosen['dist_m']}m, "
                f"turn {chosen['turn_deg']:+.0f}°, A* {route.get('distance_m', '?')}m, Karte={cur_area:.0f}m²)"
            )

            # Ausrichten Richtung Frontier
            rem_turn = float(chosen.get("turn_deg", 0.0))
            while abs(rem_turn) >= 8.0 and not self._stop_ev.is_set():
                t_step = max(-35.0, min(35.0, rem_turn))
                self.drone.turn_by(t_step, desk_mode=self._desk_mode())
                rem_turn -= t_step

            # Sicher annähern (bis 60 % der Distanz oder max 3 Schritte -> genug um den blinden Fleck aufzudecken!)
            max_cmd_step = float(getattr(self.drone.safety, "SOFT_MAX_STEP_M", 0.8))
            leg_target_m = min(14.0 if is_sim else 4.0, float(chosen.get("dist_m", 12.0)) * 0.6)
            flown = 0.0
            while flown < leg_target_m and not self._stop_ev.is_set():
                st = self.drone.get_status()
                front_d = st.get("front_dist_m")
                if front_d is not None and front_d < 4.5:
                    self._log(f"[EXPLORE] Hindernis bei {front_d:.1f}m -> stoppe Vorflug & scanne lokal")
                    break
                cmd_m = min(max_cmd_step, max(0.3, (leg_target_m - flown) / step_scale))
                mv = self.drone.move_forward(cmd_m, desk_mode=self._desk_mode())
                if isinstance(mv, dict) and mv.get("collided"):
                    self._log(f"[EXPLORE] Kollision ({mv.get('collision_object')}) -> stoppe Leg")
                    break
                flown += cmd_m * step_scale
                if not self._sleep_interruptible(0.35):
                    return {"ok": False, "summary": "Gestoppt."}

            # Lokaler 2-Blick-Schwenk am Frontier -> Multi-View-Raycasting löscht Geisterzellen & schließt Karte!
            for d_yaw in (-30.0, 60.0, -30.0):
                if self._stop_ev.is_set():
                    return {"ok": False, "summary": "Gestoppt."}
                self.drone.turn_by(d_yaw, desk_mode=self._desk_mode())
                if not self._sleep_interruptible(0.4):
                    return {"ok": False, "summary": "Gestoppt."}

            p = self._take_clean_photo()
            if p.get("ok") and p.get("path"):
                photos.append(p["path"])

        self.drone.hover(from_watchdog=False)
        end_intel = wm.get_world_intelligence()
        end_area = float(end_intel.get("mapped_area_m2", 0.0))
        pg = end_intel.get("place_graph") or {}
        lzs = end_intel.get("landing_zones") or []
        cps = pg.get("chokepoints") or []
        return {
            "ok": True,
            "start_area_m2": start_area,
            "end_area_m2": end_area,
            "delta_area_m2": round(end_area - start_area, 1),
            "frontiers_visited": frontiers_visited,
            "landing_zones_count": len(lzs),
            "chokepoints_count": len(cps),
            "raycast_ghosts_cleared": end_intel.get("raycast_ghosts_cleared", 0),
            "place_graph_summary": pg.get("summary", ""),
            "photos": photos,
            "summary": (
                f"Aktive Frontier-Kartierung beendet ({energy_msg}): Fläche {start_area:.0f} -> {end_area:.0f} m² "
                f"(+{end_area - start_area:.0f} m²), {len(frontiers_visited)} Frontiers, {len(lzs)} sichere LZs, "
                f"{len(cps)} Engstellen, {end_intel.get('raycast_ghosts_cleared', 0)} Geisterzellen bereinigt. "
                f"{pg.get('summary', '')}"
            ),
        }
