#!/usr/bin/env python3
"""
Vollständiges Live-Protokoll- & Test-Harness für autonome DeepSeek + Qwen 3D-Flugläufe.
Zeichnet ALLE Events (DeepSeek-Chat, Entscheidungen, immediate_actions, Qwen-Gedanken,
Tool-Calls, Latenzen, YOLO-Objekte, 3D-Position, Tiefe & Kollisionen) live als
lesbares Markdown-Log (`logs/run_<ts>.md`) und maschinenlesbares JSONL (`logs/run_<ts>.jsonl`) auf.
"""

import argparse
import json
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import airsim
import numpy as np
import requests


BASE_URL = "http://127.0.0.1:8080"
VEHICLE_NAME = "MavicSim"


def _get_airsim_ground_truth() -> Dict[str, Any]:
    try:
        c = airsim.MultirotorClient()
        c.confirmConnection()
        st = c.getMultirotorState(vehicle_name=VEHICLE_NAME)
        pos = st.kinematics_estimated.position
        col = c.simGetCollisionInfo(vehicle_name=VEHICLE_NAME)
        return {
            "x": round(pos.x_val, 2),
            "y": round(pos.y_val, 2),
            "alt_m": round(-pos.z_val, 2),
            "collided": bool(col.has_collided),
            "col_obj": str(col.object_name or ""),
        }
    except Exception as exc:
        return {"error": str(exc)}


def _reset_drone_clean() -> None:
    """Setzt die 3D-Drohne sauber auf den freien Straßen-Startpunkt zurück."""
    try:
        requests.post(f"{BASE_URL}/api/mission/stop", timeout=5)
        c = airsim.MultirotorClient()
        c.confirmConnection()
        c.reset()
        time.sleep(0.3)
        c.enableApiControl(True, vehicle_name=VEHICLE_NAME)
        c.armDisarm(True, vehicle_name=VEHICLE_NAME)
        pose = airsim.Pose(airsim.Vector3r(0.55, 0.0, 0.15), airsim.to_quaternion(-0.17, 0.0, 0.0))
        c.simSetCameraPose("front_center", pose, vehicle_name=VEHICLE_NAME)
    except Exception:
        pass


def run_autonomous_eval(tag: str = "run1", task_duration_s: int = 24) -> Path:
    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d_%H-%M-%S")
    md_path = logs_dir / f"{ts}_{tag}.md"
    jsonl_path = logs_dir / f"{ts}_{tag}.jsonl"

    tasks = [
        (
            "Mission 1: Straßen-Patrouille & Auto-Foto",
            "Starte auf 4 Meter Höhe, fliege ruhig die Straße entlang, finde ein Auto, richte die Kamera sauber darauf aus und mache genau EIN scharfes Foto. Melde dich wenn das Foto im Kasten ist.",
            task_duration_s,
        ),
        (
            "Mission 2: 360°-Luftaufklärung",
            "Bleib auf ca. 4-5 Meter Höhe, mach einen kurzen Rundumblick (dreh dich 2-3 mal um 30° mit Gimbal -20°), erkenne Fahrzeuge oder Gebäude und gib einen kurzen Funk-Lagebericht.",
            task_duration_s,
        ),
        (
            "Mission 3: Sicher Landen",
            "Beende die Erkundung und lande die Drohne jetzt sicher auf der Straße.",
            16,
        ),
    ]

    md_lines: List[str] = [
        f"# Autonomer Fluglauf – `{tag}` ({time.strftime('%Y-%m-%d %H:%M:%S')})",
        "",
        "Protokolliert live: **DeepSeek (Layer 2)**, **Qwen2.5-VL-3B (Layer 1)**, **YOLO11n (Layer 0.5)** & **AirSimNH 3D-Physik (Layer 0)**.",
        "",
    ]

    def write_md(line: str) -> None:
        md_lines.append(line)
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    def write_jsonl(record: Dict[str, Any]) -> None:
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    stats: Dict[str, Any] = {
        "l2_calls": 0,
        "l2_latencies": [],
        "l1_calls": 0,
        "l1_latencies": [],
        "l1_tools": Counter(),
        "l2_fast_actions": Counter(),
        "blocked_or_errors": 0,
        "loop_breakers": 0,
        "redundant_waits": 0,
        "collisions_seen": 0,
        "tasks_completed": 0,
    }

    stop_event = threading.Event()
    task_done_event = threading.Event()
    t_run_start = time.monotonic()

    def sse_listener() -> None:
        while not stop_event.is_set():
            try:
                with requests.get(f"{BASE_URL}/api/events", stream=True, timeout=15) as r:
                    for raw in r.iter_lines(decode_unicode=True):
                        if stop_event.is_set():
                            break
                        if not raw or not raw.startswith("data: "):
                            continue
                        ev = json.loads(raw[6:])
                        tp = ev.get("type")
                        dt = round(time.monotonic() - t_run_start, 1)
                        rec = {"dt_s": dt, "ts": time.strftime("%H:%M:%S"), "event": ev}
                        write_jsonl(rec)

                        if tp == "supervisor_result":
                            stats["l2_calls"] += 1
                            ms = int(ev.get("latency_ms") or 0)
                            stats["l2_latencies"].append(ms)
                            dec = ev.get("decision", "?")
                            chat = ev.get("chat_to_user")
                            acts = ev.get("immediate_actions") or []
                            for a in acts:
                                stats["l2_fast_actions"][str(a).split(":")[0]] += 1
                            c = ev.get("mission_contract") or {}
                            write_md(f"- **[+{dt:5.1f}s] 🧠 DeepSeek ({dec}, {ms} ms)**")
                            if chat:
                                write_md(f"  - 💬 Funk: *„{chat}“*")
                            if acts:
                                write_md(f"  - ⚡ Sofort-Aktionen: `{'; '.join(acts)}`")
                            write_md(
                                f"  - 📋 Plan v{c.get('plan_version', 0)} `[{c.get('status')}]`: {c.get('current_step') or '–'}"
                            )
                            if dec == "COMPLETE" or c.get("status") == "IDLE":
                                task_done_event.set()

                        elif tp == "qwen_log":
                            line = str(ev.get("line") or "")
                            write_md(f"- **[+{dt:5.1f}s] 🤖 L1/Action:** `{line}`")
                            if "SAFETY_GATE BLOCKIERT" in line or "Fehler" in line or "Ghost-ID" in line:
                                stats["blocked_or_errors"] += 1
                            if "Loop-Breaker" in line:
                                stats["loop_breakers"] += 1
                            if "[FAST" not in line and "Loop-Breaker" not in line:
                                stats["l1_calls"] += 1
                                import re
                                m_ms = re.search(r"\[(\d+)ms\]\s+([a-z_]+)\(", line)
                                if m_ms:
                                    stats["l1_latencies"].append(int(m_ms.group(1)))
                                    tool_n = m_ms.group(2)
                                    stats["l1_tools"][tool_n] += 1
                                    if tool_n == "wait":
                                        stats["redundant_waits"] += 1

                        elif tp == "supervisor_error":
                            stats["blocked_or_errors"] += 1
                            write_md(f"- **[+{dt:5.1f}s] ❌ DeepSeek-Fehler:** `{ev.get('error')}`")
            except Exception:
                if not stop_event.is_set():
                    time.sleep(0.5)

    _reset_drone_clean()
    time.sleep(0.8)

    listener_t = threading.Thread(target=sse_listener, daemon=True)
    listener_t.start()
    time.sleep(0.5)

    for title, prompt, max_dur in tasks:
        task_done_event.clear()
        dt = round(time.monotonic() - t_run_start, 1)
        gt0 = _get_airsim_ground_truth()
        write_md(f"\n## {title} (Start +{dt:.1f}s | Pose: {gt0})")
        write_md(f"> **Pilot-Auftrag:** {prompt}\n")
        write_jsonl({"dt_s": dt, "ts": time.strftime("%H:%M:%S"), "pilot_prompt": prompt, "gt": gt0})

        requests.post(f"{BASE_URL}/api/chat", json={"message": prompt}, timeout=5)

        t_end = time.monotonic() + max_dur
        while time.monotonic() < t_end:
            if task_done_event.wait(timeout=2.0):
                # Kurz warten, ob noch Nachlauf-Events kommen
                time.sleep(1.0)
                stats["tasks_completed"] += 1
                break
            gt = _get_airsim_ground_truth()
            if gt.get("collided"):
                stats["collisions_seen"] += 1
                write_md(f"- **[+{round(time.monotonic() - t_run_start, 1):5.1f}s] 💥 AirSim Kollision:** `{gt}`")

        st = requests.get(f"{BASE_URL}/api/state", timeout=5).json()
        gt_end = _get_airsim_ground_truth()
        write_md(
            f"\n**Status nach {title}:** `alt={st['drone']['rel_alt_m']}m`, `hdg={st['drone']['heading_deg']}°`, "
            f"`gimbal={st['drone']['gimbal_pitch_deg']}°`, `armed={st['drone']['armed']}`, `GT={gt_end}`\n"
        )

    requests.post(f"{BASE_URL}/api/mission/stop", timeout=5)
    time.sleep(0.5)
    stop_event.set()
    listener_t.join(timeout=2.0)

    avg_l2 = round(sum(stats["l2_latencies"]) / max(1, len(stats["l2_latencies"])))
    avg_l1 = round(sum(stats["l1_latencies"]) / max(1, len(stats["l1_latencies"])))

    summary = [
        "\n---",
        "## 📊 Lauf-Auswertung",
        f"- **Abgeschlossene Missionen (COMPLETE):** {stats['tasks_completed']} / {len(tasks)}",
        f"- **DeepSeek (L2):** {stats['l2_calls']} Aufrufe · Ø **{avg_l2} ms** · Sofort-Aktionen: `{dict(stats['l2_fast_actions'])}`",
        f"- **Qwen (L1 lokal):** {stats['l1_calls']} Aufrufe · Ø **{avg_l1} ms** · Tools: `{dict(stats['l1_tools'])}`",
        f"- **Redundante `wait`-Schritte:** {stats['redundant_waits']}",
        f"- **Blockierte/Fehlerhafte Befehle:** {stats['blocked_or_errors']} (Loop-Breaker: {stats['loop_breakers']})",
        f"- **Kollisions-Checks ausgelöst:** {stats['collisions_seen']}",
    ]
    for s in summary:
        write_md(s)

    print("\n".join(summary), flush=True)
    print(f"LOG_MD={md_path.resolve()}", flush=True)
    print(f"LOG_JSONL={jsonl_path.resolve()}", flush=True)
    return md_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="run1")
    p.add_argument("--dur", type=int, default=24)
    args = p.parse_args()
    run_autonomous_eval(tag=args.tag, task_duration_s=args.dur)
