#!/usr/bin/env python3
"""
Phase 1.4 – Kennzahlen-Sammler (`metrics.py`) für reproduzierbare Szenario-Benchmarks.
Liest Simulator-Ground-Truth ausschließlich hier zur RMS-Fehlerauswertung (niemals zurück in den Flug-Stack!).
"""

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class RunMetrics:
    scenario: str
    tag: str
    level: str
    seed: int
    started_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    mission_success: bool = False
    duration_s: float = 0.0
    mapped_area_m2: float = 0.0
    battery_start_pct: float = 100.0
    battery_end_pct: float = 100.0
    battery_used_pct: float = 0.0
    area_per_battery_pct: float = 0.0
    collisions: int = 0
    safety_brakes: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    api_cost_cents: float = 0.0
    pose_rms_error_m: float = 0.0
    mean_surprise: float = 0.0
    notes: str = ""


class MetricsCollector:
    """Sammelt Lauf-Kennzahlen, berechnet Pose-RMS gegen Ground-Truth und schreibt JSON + summary.csv."""

    # Konservative Tokenpreise (DeepSeek Flash in Cent pro 1M Tokens)
    PRICE_PROMPT_CENTS_PER_M = 14.0
    PRICE_COMPLETION_CENTS_PER_M = 28.0

    def __init__(self, runs_dir: str = "runs") -> None:
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._pose_sq_errors: List[float] = []
        self._surprises: List[float] = []
        self._t0: float = time.monotonic()

    def reset(self) -> None:
        self._pose_sq_errors.clear()
        self._surprises.clear()
        self._t0 = time.monotonic()

    def sample_pose_error(self, est_enu: Tuple[float, float, float], gt_enu: Tuple[float, float, float]) -> float:
        err2 = (est_enu[0] - gt_enu[0]) ** 2 + (est_enu[1] - gt_enu[1]) ** 2 + (est_enu[2] - gt_enu[2]) ** 2
        self._pose_sq_errors.append(err2)
        return math.sqrt(err2)

    def record_surprise(self, surprise: float) -> None:
        self._surprises.append(float(surprise))

    def finalize(
        self,
        scenario: str,
        tag: str,
        level: str,
        seed: int,
        mission_success: bool,
        mapped_area_m2: float,
        battery_start_pct: float,
        battery_end_pct: float,
        collisions: int,
        safety_brakes: int,
        llm_calls: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        notes: str = "",
    ) -> RunMetrics:
        dur = round(max(0.1, time.monotonic() - self._t0), 1)
        bat_used = round(max(0.0, float(battery_start_pct) - float(battery_end_pct)), 2)
        area_per_pct = round(float(mapped_area_m2) / max(0.5, bat_used), 2)
        rms = round(math.sqrt(sum(self._pose_sq_errors) / len(self._pose_sq_errors)), 2) if self._pose_sq_errors else 0.0
        mean_surp = round(sum(self._surprises) / len(self._surprises), 3) if self._surprises else 0.0
        cost_cents = round(
            (prompt_tokens / 1e6) * self.PRICE_PROMPT_CENTS_PER_M
            + (completion_tokens / 1e6) * self.PRICE_COMPLETION_CENTS_PER_M,
            4,
        )
        m = RunMetrics(
            scenario=scenario,
            tag=tag,
            level=level,
            seed=seed,
            mission_success=bool(mission_success),
            duration_s=dur,
            mapped_area_m2=round(float(mapped_area_m2), 1),
            battery_start_pct=round(float(battery_start_pct), 1),
            battery_end_pct=round(float(battery_end_pct), 1),
            battery_used_pct=bat_used,
            area_per_battery_pct=area_per_pct,
            collisions=int(collisions),
            safety_brakes=int(safety_brakes),
            llm_calls=int(llm_calls),
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            api_cost_cents=cost_cents,
            pose_rms_error_m=rms,
            mean_surprise=mean_surp,
            notes=notes,
        )
        self.save(m)
        return m

    def save(self, m: RunMetrics) -> Path:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        json_path = self.runs_dir / f"{stamp}_{m.scenario}.json"
        json_path.write_text(json.dumps(asdict(m), ensure_ascii=False, indent=2), encoding="utf-8")

        csv_path = self.runs_dir / "summary.csv"
        row = asdict(m)
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        return json_path
