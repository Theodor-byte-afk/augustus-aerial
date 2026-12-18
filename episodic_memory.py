#!/usr/bin/env python3
"""
Phase 4.1 – Strukturiertes Episodisches Gedächtnis (`episodic_memory.py`):
SQLite-Datenbank `memory/episodes.db` für alle ausgeführten Flug-Skills (Erfolg, Überraschung,
Akkuverbrauch, Wind, Kompetenz, Kartengewinn). Liefert kompakte Erfahrungs-Statistiken für
DeepSeek und kalibriert `SkillPredictor` laufend aus echten Flugdaten!
"""

import contextlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class EpisodicMemory:
    """Thread-sichere SQLite-Episoden-Datenbank (`memory/episodes.db`)."""

    def __init__(self, db_path: str = "memory/episodes.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cached_summary: str = ""
        self._init_db()
        self._refresh_summary_cache()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episode (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    site_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    skill TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    wind_mps REAL NOT NULL,
                    competence REAL NOT NULL,
                    battery_start REAL NOT NULL,
                    ok INTEGER NOT NULL,
                    surprise REAL NOT NULL,
                    surprise_reason TEXT NOT NULL,
                    battery_used REAL NOT NULL,
                    duration_s REAL NOT NULL,
                    map_gain_m2 REAL NOT NULL,
                    aborted INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            # Migration bestehender DBs ohne Spalte `aborted`
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(episode)").fetchall()}
            if "aborted" not in cols:
                conn.execute("ALTER TABLE episode ADD COLUMN aborted INTEGER NOT NULL DEFAULT 0")

    def log_episode(
        self,
        site_id: str,
        source: str,
        skill: str,
        params: Dict[str, Any],
        wind_mps: float,
        competence: float,
        battery_start: float,
        ok: bool,
        surprise: float,
        surprise_reason: str,
        battery_used: float,
        duration_s: float,
        map_gain_m2: float,
        aborted: bool = False,
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO episode (
                    ts, site_id, source, skill, params_json, wind_mps, competence,
                    battery_start, ok, surprise, surprise_reason, battery_used, duration_s, map_gain_m2, aborted
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    str(site_id or "default"),
                    str(source or "sim"),
                    str(skill),
                    json.dumps(params or {}, ensure_ascii=False),
                    round(float(wind_mps), 2),
                    round(float(competence), 2),
                    round(float(battery_start), 1),
                    1 if ok else 0,
                    round(float(surprise), 3),
                    str(surprise_reason or "")[:200],
                    round(float(battery_used), 2),
                    round(float(duration_s), 1),
                    round(float(map_gain_m2), 1),
                    1 if aborted else 0,
                ),
            )
            row_id = int(cur.lastrowid or 0)
        self._refresh_summary_cache()
        return row_id

    def skill_stats(
        self,
        skill: str,
        site_id: Optional[str] = None,
        wind_min_mps: Optional[float] = None,
        last_n: int = 20,
    ) -> Dict[str, Any]:
        # AN6-Fix: Abgebrochene Läufe (`aborted=1`) verfälschen Erfolgsquote & Kalibrierung nicht!
        clauses = ["skill = ?", "aborted = 0"]
        vals: List[Any] = [str(skill)]
        if site_id:
            clauses.append("site_id = ?")
            vals.append(str(site_id))
        if wind_min_mps is not None:
            clauses.append("wind_mps >= ?")
            vals.append(float(wind_min_mps))
        q = (
            f"SELECT ok, surprise, battery_used, duration_s, map_gain_m2 "
            f"FROM episode WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?"
        )
        vals.append(int(last_n))
        with self._lock, self._connect() as conn:
            rows = conn.execute(q, vals).fetchall()
        if not rows:
            return {"skill": skill, "runs": 0, "ok_count": 0, "success_rate": 0.0, "avg_surprise": 0.0, "avg_battery_used": 0.0, "avg_duration_s": 0.0}
        n = len(rows)
        ok_n = sum(int(r["ok"]) for r in rows)
        return {
            "skill": skill,
            "runs": n,
            "ok_count": ok_n,
            "success_rate": round(ok_n / n, 2),
            "avg_surprise": round(sum(float(r["surprise"]) for r in rows) / n, 3),
            "avg_battery_used": round(sum(float(r["battery_used"]) for r in rows) / n, 2),
            "avg_duration_s": round(sum(float(r["duration_s"]) for r in rows) / n, 1),
            "avg_map_gain_m2": round(sum(float(r["map_gain_m2"]) for r in rows) / n, 1),
        }

    def recent_failures_streak(self, skill: str, high_surprise_thresh: float = 0.6) -> int:
        """Zählt aufeinanderfolgende fehlgeschlagene/überraschende Episoden am Ende (für Phase 5 Auto-Herabstufung!)."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT ok, surprise FROM episode WHERE skill = ? ORDER BY id DESC LIMIT 6",
                (str(skill),),
            ).fetchall()
        streak = 0
        for r in rows:
            if int(r["ok"]) == 0 or float(r["surprise"]) >= high_surprise_thresh:
                streak += 1
            else:
                break
        return streak

    def _refresh_summary_cache(self, max_skills: int = 6) -> str:
        """Berechnet Erfahrungs-Zeile einmal nach neuer Episode -> 0 SQLite-Opens pro LLM-Runde (A12/AN6)!"""
        with self._lock, self._connect() as conn:
            skills = [
                str(r["skill"])
                for r in conn.execute(
                    "SELECT skill, COUNT(*) as c FROM episode WHERE aborted = 0 GROUP BY skill ORDER BY c DESC LIMIT ?",
                    (max_skills,),
                ).fetchall()
            ]
        parts: List[str] = []
        for sk in skills:
            st = self.skill_stats(sk)
            if st["runs"] == 0:
                continue
            st_w = self.skill_stats(sk, wind_min_mps=5.0)
            line = f"{sk}: {st['ok_count']}/{st['runs']} ok, ~{st['avg_battery_used']:.1f}%/Lauf"
            if st_w["runs"] >= 2:
                line += f" (Wind>5m/s: {st_w['ok_count']}/{st_w['runs']})"
            parts.append(line)
        self._cached_summary = " | ".join(parts)
        return self._cached_summary

    def prompt_summary(self, max_skills: int = 6) -> str:
        return self._cached_summary

    def recent_episodes(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM episode ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]
