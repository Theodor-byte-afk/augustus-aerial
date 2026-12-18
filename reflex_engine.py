#!/usr/bin/env python3
"""
Phase 3.3 – Deterministische 10-Hz-Reflex- & Kompetenz-Engine (`reflex_engine.py`):
Fixes WN1, WN2, AN3, AN4, AN5:
- Strikte Trennung in Ereignis-Regeln (`"event" in when`) und Zustands-Regeln (`"event" not in when`):
  Zustandsregeln laufen NUR im 10-Hz-Takt und schlucken niemals Szene-Ereignisse weg!
- Szenen-Ereignisse landen asynchron in einer Queue -> der Vision-Thread wird NIE blockiert!
- `hover` stoppt vorab immer einen laufenden Skill (`skill_runner.stop()`).
- `vo_lost` steigt höchstens 1× pro Flug und nur unter 12 m Höhe.
- `low_conf_inspect` läuft nur in der Luft (nicht im Desk-Modus), merkt sich bereits geprüfte IDs.
- `_last_fired` Default `None` unter Lock (funktioniert sofort ab Start!).
- Integriert optional `CompetenceMonitor.evaluate_once()` bei 2 Hz im selben Thread (-1 Thread!).
"""

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

try:
    import yaml
except Exception:
    yaml = None  # type: ignore

logger = logging.getLogger(__name__)

ALLOWED_ACTIONS = {
    "hover",
    "gimbal_to",
    "track",
    "climb_m",
    "set_profile",  # NUR zu strengerem Profil ('garden_safe')!
    "stop_skill",
    "sahi_check",
}

DEFAULT_REFLEXES: List[Dict[str, Any]] = [
    {
        "name": "person_in_zone",
        "status": "active",
        "when": {"event": "NEW_OBJECT", "label": "person", "dist_m_lt": 15},
        "do": ["hover", {"track": "target"}],
        "cooldown_s": 30,
    },
    {
        "name": "vo_lost",
        "status": "active",
        "when": {"competence_vo_lt": 0.30, "armed": True},
        "do": ["hover", {"climb_m": 2.0}],
        "cooldown_s": 45,
    },
    {
        "name": "wind_high",
        "status": "active",
        "when": {"competence_wind_gt": 0.70},
        "do": [{"set_profile": "garden_safe"}],
        "cooldown_s": 45,
    },
    {
        "name": "low_conf_inspect",
        "status": "active",
        "when": {"event": "LOW_CONF_DETECTION", "armed": True},
        "do": ["sahi_check"],
        "cooldown_s": 25,
    },
]


class ReflexEngine:
    """10-Hz-Regel- & Monitor-Engine ohne LLM-Kosten mit harter Aktions-Whitelist."""

    def __init__(
        self,
        state: Any,
        drone: Any,
        skill_runner: Any = None,
        vision_tracker: Any = None,
        competence_monitor: Any = None,
        map_store: Any = None,
        on_unhandled_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        rules_path: str = "reflexes.yaml",
    ) -> None:
        self.state = state
        self.drone = drone
        self.skill_runner = skill_runner
        self.vision_tracker = vision_tracker
        self.competence_monitor = competence_monitor
        self.map_store = map_store
        self.on_unhandled_event = on_unhandled_event
        self.rules_path = Path(rules_path)
        self._lock = threading.Lock()
        self._rules: List[Dict[str, Any]] = []
        self._last_fired: Dict[str, Optional[float]] = {}
        self._event_q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=32)
        self._checked_low_conf_ids: Set[int] = set()
        self._vo_climbed_this_flight: bool = False
        self._sahi_busy: bool = False  # FIX-R: SAHI läuft im Hintergrund-Thread, nie im 10-Hz-Reflex-Loop
        self._map_loaded_site: Optional[str] = None
        self._prev_armed: bool = False
        self._thread: Optional[threading.Thread] = None
        self.fired_count: int = 0
        self.reload_rules()

    def reload_rules(self) -> List[Dict[str, Any]]:
        loaded: List[Dict[str, Any]] = []
        if self.rules_path.exists() and yaml is not None:
            try:
                raw = yaml.safe_load(self.rules_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    loaded = [r for r in raw if isinstance(r, dict)]
            except Exception as exc:
                logger.warning("Reflex-YAML Ladefehler: %s", exc)
        if not loaded:
            loaded = [dict(r) for r in DEFAULT_REFLEXES]
        with self._lock:
            self._rules = loaded
        return loaded

    def enqueue_event(self, event: Dict[str, Any]) -> None:
        """WN1-Fix: Nicht-blockierend aus dem Vision-Thread einreihen -> Vision blockiert nie!"""
        try:
            self._event_q.put_nowait(dict(event))
        except queue.Full:
            try:
                self._event_q.get_nowait()
                self._event_q.put_nowait(dict(event))
            except Exception:
                pass

    def propose_reflex(self, name: str, when: Dict[str, Any], do: List[Any], cooldown_s: float = 30.0) -> Dict[str, Any]:
        """Speichert einen vom LLM vorgeschlagenen Reflex als `pending`."""
        for act in do:
            ak = act if isinstance(act, str) else next(iter(act.keys()), "")
            if ak not in ALLOWED_ACTIONS:
                return {"ok": False, "error": f"Reflex-Aktion '{ak}' nicht in Whitelist {sorted(ALLOWED_ACTIONS)}."}
            if isinstance(act, dict) and ak == "set_profile" and str(act[ak]) != "garden_safe":
                return {"ok": False, "error": "Reflex darf Profil ausschließlich zu strengerem 'garden_safe' wechseln!"}
        rule = {
            "name": str(name).strip().lower()[:32],
            "status": "pending",
            "when": dict(when),
            "do": list(do),
            "cooldown_s": max(5.0, float(cooldown_s)),
        }
        with self._lock:
            self._rules.append(rule)
            snapshot = list(self._rules)
        if yaml is not None:
            try:
                self.rules_path.write_text(yaml.safe_dump(snapshot, sort_keys=False, allow_unicode=True), encoding="utf-8")
            except Exception as exc:
                logger.warning("Reflex-YAML Schreibfehler: %s", exc)
        return {"ok": True, "status": "pending", "rule": rule, "message": f"Reflex '{rule['name']}' als 'pending' vorgemerkt."}

    def evaluate_event(self, event: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Strikte Trennung (WN1):
        - `event is not None` -> prüft NUR Ereignis-Regeln (`"event" in when`).
        - `event is None`     -> prüft NUR Zustands-Regeln (`"event" not in when`).
        """
        now = time.monotonic()
        telem = self.drone.get_status()
        if not telem.get("armed"):
            self._vo_climbed_this_flight = False
        with self.state.lock:
            comp = dict(getattr(self.state, "competence", {}) or {})
            desk = bool(self.state.desk_mode)
        with self._lock:
            rules = list(self._rules)

        is_event_pass = event is not None
        for r in rules:
            if r.get("status", "active") != "active":
                continue
            when = r.get("when") or {}
            has_ev_cond = "event" in when
            if is_event_pass != has_ev_cond:
                continue  # WN1: Zustandsregeln schlucken NIEMALS Ereignisse!

            rname = str(r.get("name", "unnamed"))
            cd = float(r.get("cooldown_s", 20.0))
            with self._lock:
                last_t = self._last_fired.get(rname)
                if last_t is not None and (now - last_t) < cd:
                    continue
                if not self._matches(when, event, telem, comp):
                    continue
                self._last_fired[rname] = now
                self.fired_count += 1

            self._execute_actions(rname, r.get("do") or [], event, telem, desk)
            self.state.log_qwen(f"[REFLEX {rname}] deterministisch ausgelöst (0 € LLM)")
            return rname
        return None

    def _matches(
        self, when: Dict[str, Any], event: Optional[Dict[str, Any]], telem: Dict[str, Any], comp: Dict[str, Any]
    ) -> bool:
        if not when:
            return False
        if "event" in when:
            if not event or str(event.get("event_type")) != str(when["event"]):
                return False
        if "label" in when:
            if not event or str(event.get("label", "")).lower() != str(when["label"]).lower():
                return False
        if "dist_m_lt" in when:
            d = event.get("dist_m") if event else telem.get("front_dist_m")
            if d is None or float(d) >= float(when["dist_m_lt"]):
                return False
        if "armed" in when and bool(telem.get("armed")) != bool(when["armed"]):
            return False
        if "competence_vo_lt" in when and float(comp.get("vo", 1.0)) >= float(when["competence_vo_lt"]):
            return False
        if "competence_wind_gt" in when and float(comp.get("wind", 0.0)) <= float(when["competence_wind_gt"]):
            return False
        if "competence_overall_lt" in when and float(comp.get("overall", 1.0)) >= float(when["competence_overall_lt"]):
            return False
        return True

    def _execute_actions(
        self, rname: str, actions: List[Any], event: Optional[Dict[str, Any]], telem: Dict[str, Any], desk_mode: bool
    ) -> None:
        for act in actions:
            if isinstance(act, str):
                name, val = act, None
            elif isinstance(act, dict) and act:
                name, val = next(iter(act.items()))
            else:
                continue
            if name not in ALLOWED_ACTIONS:
                continue
            try:
                if name == "hover":
                    # AN3-Fix: Vor jedem Reflex-Hover immer laufenden Skill stoppen!
                    if self.skill_runner is not None:
                        self.skill_runner.stop(reason=f"reflex:{rname}")
                    self.drone.hover(from_watchdog=False)
                elif name == "stop_skill" and self.skill_runner is not None:
                    self.skill_runner.stop(reason=f"reflex:{rname}")
                elif name == "set_profile" and str(val) == "garden_safe":
                    self.drone.set_flight_profile("garden_safe")
                elif name == "track" and event and event.get("object_id") is not None:
                    self.drone.track_target(self.state, int(event["object_id"]))
                elif name == "gimbal_to" and isinstance(val, (int, float)):
                    self.drone.set_gimbal(float(val))
                elif name == "climb_m" and not desk_mode and telem.get("armed"):
                    # AN3-Fix: vo_lost steigt max. 1× pro Flug und nur unter 12 m!
                    cur_alt = float(telem.get("rel_alt_m") or 0.0)
                    if rname == "vo_lost" and (self._vo_climbed_this_flight or cur_alt >= 12.0):
                        continue
                    self._vo_climbed_this_flight = True
                    self.drone.set_altitude(cur_alt + max(0.5, min(3.0, float(val or 2.0))), desk_mode=desk_mode)
                elif name == "sahi_check" and self.vision_tracker is not None and not desk_mode and telem.get("armed"):
                    # WN2-Fix: Nur in der Luft & geprüfte Landmark-ID merken!
                    lid = event.get("id") if event else None
                    if lid is not None:
                        if int(lid) in self._checked_low_conf_ids:
                            continue
                        self._checked_low_conf_ids.add(int(lid))
                        if len(self._checked_low_conf_ids) > 2000:
                            self._checked_low_conf_ids = set(list(self._checked_low_conf_ids)[-1000:])
                    if self._sahi_busy:
                        continue
                    self._sahi_busy = True

                    def _bg_sahi() -> None:
                        try:
                            self.vision_tracker.sahi_inspect_frame(tile_size=640, overlap=0.2)
                        except Exception as exc_s:
                            logger.warning("SAHI-Hintergrundprüfung fehlgeschlagen: %s", exc_s)
                        finally:
                            self._sahi_busy = False

                    threading.Thread(target=_bg_sahi, daemon=True).start()
            except Exception as exc:
                logger.warning("Reflex '%s' Aktion '%s' Fehler: %s", rname, name, exc)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        """Einziger 10-Hz-Monitor-Thread (Reflex-Queue + Zustandsregeln + 2-Hz Kompetenz-Monitor, AN5!)."""
        tick = 0
        while self.state.running:
            try:
                # 1) 2-Hz Kompetenz-Monitor direkt hier statt eigenem Thread (-1 Thread!)
                if self.competence_monitor is not None and (tick % 5) == 0:
                    self.competence_monitor.evaluate_once()
                # 2) Eingehende Szenen-Ereignisse aus Queue abarbeiten (Vision blockiert nie!)
                while True:
                    try:
                        ev = self._event_q.get_nowait()
                    except queue.Empty:
                        break
                    fired = self.evaluate_event(ev)
                    if fired is None and self.on_unhandled_event is not None:
                        self.on_unhandled_event(ev)
                # 3) 10-Hz Zustandsregeln (vo_lost, wind_high)
                self.evaluate_event(None)
                # 4) Gezieltes Nachsehen nur im Flug (1 Hz) + MN1 Hintergrund-Persistenz (alle 30s & bei Landung!)
                if (tick % 10) == 0:
                    wm = getattr(self.state, "world_model", None)
                    t_cur = self.drone.get_status()
                    armed_now = bool(t_cur.get("armed"))
                    # FIX-R: Nachsehen nur im ruhigen Schwebeflug – nicht während Skills, Bewegung oder Drehung
                    # (verwackelte Bilder, GPU-Konkurrenz mit dem Flug-Loop).
                    with self.state.lock:
                        skill_busy = self.state.active_skill is not None
                    vo_rot = bool((self.state.vo.get_status() if getattr(self.state, "vo", None) is not None else {}).get("vo_rotating"))
                    calm = (not skill_busy) and (not t_cur.get("is_moving")) and (not vo_rot)
                    if wm is not None and armed_now and calm and not self._sahi_busy:
                        lows = wm.get_low_conf_landmarks(limit=1)
                        if lows and int(lows[0].get("id", -1)) not in self._checked_low_conf_ids:
                            self.evaluate_event({"event_type": "LOW_CONF_DETECTION", **lows[0]})
                    if self.map_store is not None and wm is not None:
                        lat_c, lon_c = t_cur.get("lat"), t_cur.get("lon")
                        ns = str(t_cur.get("sim_level") or "") if t_cur.get("airsim_connected") else "real"
                        if lat_c is not None and lon_c is not None and abs(float(lat_c)) > 1e-6:
                            sid = self.map_store.site_id_for(lat_c, lon_c, namespace=ns)
                            if self._map_loaded_site != sid:
                                self._map_loaded_site = sid
                                with self.state.lock:
                                    self.state.site_id = sid
                                loaded = self.map_store.load_site(wm, lat_c, lon_c, namespace=ns)
                                if loaded.get("loaded"):
                                    self.state.log_qwen(
                                        f"[MAP_STORE] Ortskarte '{sid}' geladen ({loaded.get('cells', 0)} Zellen, {loaded.get('landmarks', 0)} LM)."
                                    )
                            just_landed = self._prev_armed and not armed_now
                            if (just_landed or (tick > 0 and (tick % 300) == 0)) and wm.mapped_area_m2() > 0.0:
                                self.map_store.save_site(wm, lat_c, lon_c, namespace=ns)
                    self._prev_armed = armed_now
            except Exception as exc:
                logger.warning("ReflexEngine Loop-Fehler: %s", exc)
            tick += 1
            time.sleep(0.1)
