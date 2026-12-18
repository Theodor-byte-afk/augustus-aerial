#!/usr/bin/env python3
"""
Phase 1.3 – Reproduzierbarer Szenario-Runner (`scenario_runner.py`).
Aufruf:
  python scenario_runner.py --suite all --tag phase1-baseline
  python scenario_runner.py --suite skill_check --skill my_skill --seeds 1,2,3
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from metrics import MetricsCollector, RunMetrics

try:
    import yaml
except Exception:
    yaml = None  # type: ignore


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Minimaler Fallback-Parser falls PyYAML nicht installiert ist (unterstützt alle Scenario-YAMLs)."""
    if yaml is not None:
        return dict(yaml.safe_load(text) or {})
    out: Dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = [p.strip() for p in line.split(":", 1)]
        if v.startswith("{") or v.startswith("["):
            try:
                out[k] = json.loads(v.replace("'", '"'))
                continue
            except Exception:
                pass
        if v.startswith('"') and v.endswith('"'):
            out[k] = v[1:-1]
        else:
            try:
                out[k] = int(v)
            except Exception:
                try:
                    out[k] = float(v)
                except Exception:
                    out[k] = v
    return out


def load_scenarios(scenarios_dir: str = "sim/scenarios", suite: str = "all") -> List[Dict[str, Any]]:
    root = Path(scenarios_dir)
    if not root.exists():
        return []
    items: List[Dict[str, Any]] = []
    for p in sorted(root.glob("*.yaml")):
        cfg = _parse_simple_yaml(p.read_text(encoding="utf-8"))
        cfg.setdefault("name", p.stem)
        if suite == "all" or suite in str(cfg.get("suites", "all")) or cfg["name"] == suite:
            items.append(cfg)
    return items


class ScenarioRunner:
    """Führt Szenarien gegen das laufende Flight Cockpit (`http://127.0.0.1:8080`) aus und protokolliert Kennzahlen."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", runs_dir: str = "runs") -> None:
        self.base_url = base_url.rstrip("/")
        self.metrics = MetricsCollector(runs_dir=runs_dir)

    def _get(self, path: str) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=8) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post(self, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        body = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    def run_scenario(
        self, cfg: Dict[str, Any], tag: str = "dev", seed_override: Optional[int] = None, custom_skill: Optional[str] = None
    ) -> RunMetrics:
        name = str(cfg.get("name", "unnamed"))
        level = str(cfg.get("level", "CityEnviron"))
        seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
        wind = cfg.get("wind_mps") or [0, 0, 0]
        limits = cfg.get("limits") or {}
        success_cfg = cfg.get("success") or {}
        time_limit_s = float(limits.get("time_s", 120.0))
        bat_min = float(limits.get("battery_min_pct", 30.0))

        self.metrics.reset()
        # 1) Simulator zurücksetzen, Realismus + Wind + Seed konfigurieren, Karte leeren
        self._post("/api/sim/reset")
        try:
            self._post("/api/sim/realism", {"sim_realism": True, "seed": seed, "wind_mps": wind})
        except Exception:
            pass
        self._post("/api/config", {"desk_mode": False, "video_source_mode": "sim"})
        time.sleep(1.5)

        st0 = self._get("/api/state")
        bat_start = float(st0["drone"].get("battery_pct") or 100.0)
        brakes_start = int(st0["drone"].get("safety_brakes", 0))
        llm_start = int(st0["blackboard"].get("llm_calls_total", 0))
        tok_p_start = int(st0["blackboard"].get("llm_prompt_tokens", 0))
        tok_c_start = int(st0["blackboard"].get("llm_completion_tokens", 0))

        mission = str(cfg.get("mission", "Kartiere die Umgebung."))
        if custom_skill:
            mission = f"Führe ausschließlich den Custom-Skill '{custom_skill}' aus und melde das Ergebnis."
        self._post("/api/chat", {"message": mission})

        # 2) Überwachen bis MISSION_COMPLETE / IDLE oder Zeit-/Akku-Limit
        t_end = time.monotonic() + time_limit_s
        started_work = False
        while time.monotonic() < t_end:
            time.sleep(2.0)
            st = self._get("/api/state")
            dr = st["drone"]
            bb = st["blackboard"]
            hs = bb.get("harness_state", "IDLE")
            if hs != "IDLE" or bb.get("active_skill"):
                started_work = True
            gt = None
            try:
                gt = self._get("/api/sim/eval_gt").get("gt_enu_m")
            except Exception:
                gt = None
            w3 = bb.get("world_3d") or {}
            est = (w3.get("drone_pose") or {}).get("enu_m")
            if gt and est:
                self.metrics.sample_pose_error(tuple(est), tuple(gt))
            if float(dr.get("battery_pct") or 100.0) <= bat_min:
                self._post("/api/mission/stop")
                break
            if started_work and hs == "IDLE" and not bb.get("active_skill"):
                break

        st_end = self._get("/api/state")
        intel = self._get("/api/world/intelligence")
        dr_e = st_end["drone"]
        bb_e = st_end["blackboard"]
        collisions = int(dr_e.get("airsim_collision_count", 0))
        mapped = float(intel.get("mapped_area_m2", 0.0))
        col_ok = collisions <= int(success_cfg.get("collisions_max", 0))
        area_ok = mapped >= float(success_cfg.get("min_mapped_area_m2", 0.0))
        mission_ok = col_ok and area_ok

        return self.metrics.finalize(
            scenario=name,
            tag=tag,
            level=level,
            seed=seed,
            mission_success=mission_ok,
            mapped_area_m2=mapped,
            battery_start_pct=bat_start,
            battery_end_pct=float(dr_e.get("battery_pct") or bat_start),
            collisions=collisions,
            safety_brakes=max(0, int(dr_e.get("safety_brakes", 0)) - brakes_start),
            llm_calls=max(0, int(bb_e.get("llm_calls_total", 0)) - llm_start),
            prompt_tokens=max(0, int(bb_e.get("llm_prompt_tokens", 0)) - tok_p_start),
            completion_tokens=max(0, int(bb_e.get("llm_completion_tokens", 0)) - tok_c_start),
        )

    def run_suite(
        self, suite: str = "all", tag: str = "baseline", seeds: Optional[List[int]] = None, custom_skill: Optional[str] = None
    ) -> List[RunMetrics]:
        scenarios = load_scenarios(suite="all" if suite == "skill_check" else suite)
        if suite == "skill_check":
            scenarios = scenarios[:1]
        results: List[RunMetrics] = []
        for sc in scenarios:
            run_seeds = seeds if seeds else [int(sc.get("seed", 42))]
            for sd in run_seeds:
                m = self.run_scenario(sc, tag=tag, seed_override=sd, custom_skill=custom_skill)
                print(
                    f"[{m.scenario} seed={sd}] ok={m.mission_success} area={m.mapped_area_m2}m² "
                    f"({m.area_per_battery_pct}m²/%) col={m.collisions} llm={m.llm_calls} rms={m.pose_rms_error_m}m",
                    flush=True,
                )
                results.append(m)
        return results


def main() -> None:
    p = argparse.ArgumentParser(description="Mavic Overwatch Scenario Runner")
    p.add_argument("--suite", default="all")
    p.add_argument("--tag", default="phase1-baseline")
    p.add_argument("--skill", default=None)
    p.add_argument("--seeds", default="")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    args = p.parse_args()
    seed_list = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else None
    ScenarioRunner(base_url=args.url).run_suite(
        suite=args.suite, tag=args.tag, seeds=seed_list, custom_skill=args.skill
    )


if __name__ == "__main__":
    main()
