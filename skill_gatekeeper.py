#!/usr/bin/env python3
"""
Sandboxed Skill-Gatekeeper (`skill_gatekeeper.py`) für selbstgeschriebene KI-Flug-Skills.

Jeder von DeepSeek generierte Python-Skill durchläuft 4 harte Sicherheitsstufen vor der Freischaltung:
1. Namens- & Größenprüfung (`^[a-z][a-z0-9_]{2,31}$`, max 8000 Zeichen)
2. Strenge AST-Prüfung (`ast.parse`): nur Whitelist-Imports (`math`, `time`, `typing`),
   keine Datei-/Netzwerk-/Shell-Calls (`open`, `os`, `subprocess`, `eval`, `exec`, `__dunder__`),
   zwingend `def run(ctx, params):`
3. Deterministischer Trockenlauf (`MockDroneContext`) mit eingeschränkten Builtins & Schrittlimit (<=30)
4. Versioniertes Backup (`skills/backups/`) + Hot-Reload & Rollback (`rollback_skill`)
"""

import ast
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ALLOWED_IMPORTS = {"math", "time", "typing"}
FORBIDDEN_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "input",
    "breakpoint",
    "memoryview",
    "type",
    "object",
    "super",
    "classmethod",
    "staticmethod",
    "property",
}
FORBIDDEN_ATTRS = {
    "gi_frame",
    "gi_code",
    "cr_frame",
    "ag_frame",
    "f_globals",
    "f_locals",
    "f_builtins",
    "f_back",
    "func_globals",
    "func_closure",
    "tb_frame",
    "tb_next",
}

SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"Import '{name}' durch SkillGatekeeper verboten! Erlaubt: {sorted(ALLOWED_IMPORTS)}")
    return __import__(name, globals_, locals_, fromlist, level)


SAFE_BUILTINS["__import__"] = _safe_import


class MockSkillContext:
    """Deterministische Mock-Drohne für sicheren Dry-Run neuer KI-Skills (0 Hardware-Risiko)."""

    MAX_ACTIONS = 30

    def __init__(self) -> None:
        self.alt_m: float = 0.0
        self.hdg_deg: float = 0.0
        self.gimbal_deg: float = -10.0
        self.armed: bool = False
        self.actions: List[str] = []
        self.logs: List[str] = []

    def _record(self, action: str) -> None:
        if len(self.actions) >= self.MAX_ACTIONS:
            raise RuntimeError(f"Dry-Run Schrittlimit überschritten (>{self.MAX_ACTIONS} Aktionen).")
        self.actions.append(action)

    def ensure_airborne(self, alt_m: float = 3.5) -> Tuple[bool, str]:
        self.alt_m = max(1.5, min(12.0, float(alt_m)))
        self.armed = True
        self._record(f"ensure_airborne({self.alt_m})")
        return True, "OK"

    def takeoff(self, alt_m: float = 3.5) -> Dict[str, Any]:
        self.alt_m = max(1.5, min(12.0, float(alt_m)))
        self.armed = True
        self._record(f"takeoff({self.alt_m})")
        return {"ok": True, "altitude_m": self.alt_m}

    def set_altitude(self, alt_m: float) -> Dict[str, Any]:
        self.alt_m = max(1.5, min(12.0, float(alt_m)))
        self._record(f"set_altitude({self.alt_m})")
        return {"ok": True, "altitude_m": self.alt_m}

    def move_forward(self, meters: float = 0.6) -> Dict[str, Any]:
        m = max(0.2, min(0.8, abs(float(meters))))
        self._record(f"move_forward({m})")
        return {"ok": True, "meters": m}

    def move_backward(self, meters: float = 0.6) -> Dict[str, Any]:
        m = max(0.2, min(0.8, abs(float(meters))))
        self._record(f"move_backward({m})")
        return {"ok": True, "meters": m}

    def turn(self, degrees: float) -> Dict[str, Any]:
        d = max(-45.0, min(45.0, float(degrees)))
        self.hdg_deg = round((self.hdg_deg + d) % 360.0, 1)
        self._record(f"turn({d:+.1f})")
        return {"ok": True, "hdg_deg": self.hdg_deg}

    def set_gimbal(self, pitch_deg: float) -> Dict[str, Any]:
        self.gimbal_deg = max(-90.0, min(15.0, float(pitch_deg)))
        self._record(f"set_gimbal({self.gimbal_deg})")
        return {"ok": True, "pitch_deg": self.gimbal_deg}

    def take_photo(self) -> Dict[str, Any]:
        self._record("take_photo()")
        return {"ok": True, "path": "photos/mock_dryrun.jpg"}

    def hover(self) -> Dict[str, Any]:
        self._record("hover()")
        return {"ok": True}

    def land(self) -> Dict[str, Any]:
        self.alt_m = 0.0
        self.armed = False
        self._record("land()")
        return {"ok": True}

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "armed": self.armed,
            "rel_alt_m": self.alt_m,
            "heading_deg": self.hdg_deg,
            "gimbal_pitch_deg": self.gimbal_deg,
            "front_dist_m": 12.0,
            "battery_pct": 85,
        }

    def get_objects(self) -> List[Dict[str, Any]]:
        return [{"id": 1, "label": "car", "offset_x": 0.08, "offset_y": 0.0, "box_h": 0.24}]

    def is_stopped(self) -> bool:
        return False

    def sleep(self, seconds: float) -> bool:
        return True

    def log(self, msg: str) -> None:
        self.logs.append(str(msg)[:120])


def LiveSkillContext(runner: Any) -> Any:
    """
    Harter SafetyGate-Proxy ohne interne Referenz-Attribute (`__slots__ = ()`):
    `runner`, `drone`, `safety` und `mav` liegen ausschließlich in unzugänglichen Closure-Zellen.
    Kein `ctx._runner` oder Attribut-Bypass möglich!
    """
    max_actions = 40
    counter = [0]

    def _step_guard() -> None:
        if runner._stop_ev.is_set():
            raise InterruptedError("Skill vom Piloten gestoppt.")
        if runner._desk_mode():
            raise PermissionError("DESK_MODE aktiv: Custom-Skill sofort gestoppt.")
        counter[0] += 1
        if counter[0] > max_actions:
            raise RuntimeError(f"Sicherheits-Schrittlimit erreicht ({max_actions}).")

    def _checked_motion(res: Any) -> Dict[str, Any]:
        """FIX-5: Kollision/Sperre beendet den Custom-Skill hart – auch wenn der KI-Code den Rückgabewert ignoriert."""
        out = dict(res) if isinstance(res, dict) else {"ok": False, "error": str(res)}
        if out.get("collided"):
            runner.drone.hover(from_watchdog=False)
            raise RuntimeError(f"Kollision ({out.get('collision_object', '?')}) – Skill abgebrochen: {out.get('error', '')}")
        if not out.get("ok") and not out.get("simulated"):
            err = str(out.get("error") or "")
            if any(k in err for k in ("SAFETY_GATE", "BLOCKIERT", "HINDERNIS", "PILOT_OVERRIDE", "AUTONOMIE", "Kollision")):
                runner.drone.hover(from_watchdog=False)
                raise RuntimeError(f"Bewegung gesperrt – Skill abgebrochen: {err}")
        return out

    class _SafeLiveProxy:
        __slots__ = ()

        def ensure_airborne(self, alt_m: float = 3.5) -> Tuple[bool, str]:
            _step_guard()
            return runner._ensure_airborne(float(alt_m))

        def takeoff(self, alt_m: float = 3.5) -> Dict[str, Any]:
            _step_guard()
            return dict(runner.drone.takeoff(float(alt_m), desk_mode=runner._desk_mode()))

        def set_altitude(self, alt_m: float) -> Dict[str, Any]:
            _step_guard()
            return _checked_motion(runner.drone.set_altitude(float(alt_m), desk_mode=runner._desk_mode()))

        def move_forward(self, meters: float = 0.6) -> Dict[str, Any]:
            _step_guard()
            return _checked_motion(runner.drone.move_forward(abs(float(meters)), desk_mode=runner._desk_mode()))

        def move_backward(self, meters: float = 0.6) -> Dict[str, Any]:
            _step_guard()
            return _checked_motion(runner.drone.move_backward(abs(float(meters)), desk_mode=runner._desk_mode()))

        def turn(self, degrees: float) -> Dict[str, Any]:
            _step_guard()
            return _checked_motion(runner.drone.turn_by(float(degrees), desk_mode=runner._desk_mode()))

        def set_gimbal(self, pitch_deg: float) -> Dict[str, Any]:
            _step_guard()
            return dict(runner.drone.set_gimbal(float(pitch_deg)))

        def take_photo(self) -> Dict[str, Any]:
            _step_guard()
            return dict(runner._take_clean_photo())

        def hover(self) -> Dict[str, Any]:
            _step_guard()
            return dict(runner.drone.hover(from_watchdog=False))

        def land(self) -> Dict[str, Any]:
            _step_guard()
            return dict(runner.drone.land(desk_mode=runner._desk_mode()))

        def get_telemetry(self) -> Dict[str, Any]:
            return dict(runner.drone.get_status())

        def get_objects(self) -> List[Dict[str, Any]]:
            return [dict(o) for o in runner._get_objects()]

        def is_stopped(self) -> bool:
            return bool(runner._stop_ev.is_set() or runner._desk_mode())

        def sleep(self, seconds: float) -> bool:
            _step_guard()
            return bool(runner._sleep_interruptible(min(3.0, max(0.05, float(seconds)))))

        def log(self, msg: str) -> None:
            _step_guard()
            runner._log(f"[CUSTOM-SKILL] {str(msg)[:120]}")

    return _SafeLiveProxy()


class SkillGatekeeper:
    """Prüft, testet, speichert, lädt und rollt selbstgeschriebene KI-Flug-Skills sicher zurück (2 Stufen: draft=Sim, live=Echtflug)."""

    NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,31}$")

    def __init__(self, root_dir: str = "skills") -> None:
        self.root = Path(root_dir)
        self.custom_dir = self.root / "custom"
        self.backup_dir = self.root / "backups"
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

    def validate_ast(self, code: str) -> Tuple[bool, str]:
        if len(code) > 8000:
            return False, "Skill-Code zu lang (> 8000 Zeichen)."
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"Python-Syntaxfehler in Zeile {exc.lineno}: {exc.msg}"

        has_run_fn = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "run":
                if len(node.args.args) >= 2:
                    has_run_fn = True
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in ALLOWED_IMPORTS:
                        return False, f"Verbotener Import '{alias.name}' (erlaubt: {sorted(ALLOWED_IMPORTS)})."
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return False, f"Verbotener Import 'from {node.module}' (erlaubt: {sorted(ALLOWED_IMPORTS)})."
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                    return False, f"Verbotener Funktionsaufruf '{node.func.id}()'."
            elif isinstance(node, ast.Attribute):
                # Strikt ALLE privaten/internen Attribute (`_...` und `__...`) sowie Frame-Introspektion sperren!
                if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS:
                    return False, f"Verbotener privater/interner Attribut-Zugriff '.{node.attr}'."
            elif isinstance(node, ast.Name):
                # Nur einzelner Platzhalter '_' in Store-Kontext (z.B. `for _ in range(3):`) erlaubt!
                if node.id.startswith("_"):
                    if not (node.id == "_" and isinstance(node.ctx, ast.Store)):
                        return False, f"Verbotener interner Bezeichner '{node.id}'."
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                return False, "Verbotene global/nonlocal-Anweisung im Skill."
            elif isinstance(node, ast.Try):
                # SN2-Fix: Kein try/except im Custom-Skill -> Stopp-Exception kann nicht verschluckt werden!
                return False, "Verbotenes try/except im Custom-Skill (Stopp-Signal muss immer durchgreifen!)."
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                # SN4/Memory-Bomb-Schutz: Sequenz-Multiplikation (`[0] * 10**9`, `'a' * 10**8`) statisch sperren!
                if isinstance(node.left, (ast.List, ast.Tuple, ast.Constant)) and isinstance(
                    getattr(node.left, "value", []), (list, tuple, str, bytes)
                ):
                    if not isinstance(node.left, ast.Constant) or isinstance(node.left.value, (str, bytes)):
                        return False, "Verbotene Sequenz-Multiplikation im Custom-Skill (Speicherbomben-Schutz)."
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and abs(node.right.value) > 6:
                    return False, "Verbotene große Potenz (> 6) im Custom-Skill."

        if not has_run_fn:
            return False, "Skill muss zwingend `def run(ctx, params):` definieren."
        return True, "AST OK"

    def _compile_run_fn(self, code: str) -> Any:
        ns: Dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS), "math": math}
        exec(compile(code, "<custom_skill>", "exec"), ns, ns)  # noqa: S102 (AST-geprüft & Sandbox-Builtins!)
        return ns["run"]

    def _dry_run_in_subprocess(
        self, code: str, test_params: Dict[str, Any], timeout_s: float = 3.0
    ) -> Tuple[bool, Optional[Dict[str, Any]], List[str], str]:
        """
        Führt den MockDrone-Dry-Run in einem isolierten Subprozess mit hartem Timeout aus,
        sodass Endlosschleifen (`while True: pass`) den Harness-Thread niemals blockieren können!
        """
        payload = json.dumps({"code": code, "params": test_params}, ensure_ascii=False)
        helper = (
            "import json, sys; "
            "from skill_gatekeeper import SkillGatekeeper, MockSkillContext; "
            "data = json.loads(sys.stdin.read()); "
            "gk = SkillGatekeeper(); "
            "ctx = MockSkillContext(); "
            "fn = gk._compile_run_fn(data['code']); "
            "res = fn(ctx, dict(data.get('params') or {})); "
            "print(json.dumps({'ok': True, 'res': res, 'actions': ctx.actions}, ensure_ascii=False))"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", helper],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=str(Path(__file__).resolve().parent),
            )
        except subprocess.TimeoutExpired:
            return False, None, [], f"Dry-Run Zeitlimit überschritten (>{timeout_s:.1f}s – mögliche Endlosschleife!)."
        except Exception as exc:
            return False, None, [], f"Dry-Run Subprozess-Fehler: {exc}"

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            msg = err[-1] if err else f"Exit-Code {proc.returncode}"
            return False, None, [], f"Dry-Run fehlgeschlagen: {msg}"
        try:
            out = json.loads(proc.stdout.strip().splitlines()[-1])
            return True, out.get("res"), list(out.get("actions") or []), "OK"
        except Exception as exc:
            return False, None, [], f"Dry-Run Ausgabe ungültig: {exc}"

    def register_skill(
        self,
        name: str,
        description: str,
        code: str,
        test_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        name = str(name or "").strip().lower()
        if not self.NAME_RE.match(name):
            return {"ok": False, "error": f"Ungültiger Skill-Name '{name}' (erlaubt: snake_case a-z0-9_, 3-32 Zeichen)."}

        # 1) AST-Sicherheitsprüfung
        ok_ast, ast_msg = self.validate_ast(code)
        if not ok_ast:
            return {"ok": False, "stage": "ast", "error": ast_msg}

        # 2) MockDrone Dry-Run in isoliertem Subprozess mit hartem 3.0s Timeout!
        ok_dr, res, actions, dr_msg = self._dry_run_in_subprocess(code, dict(test_params or {}), timeout_s=3.0)
        if not ok_dr:
            return {"ok": False, "stage": "dry_run", "error": dr_msg}

        if not isinstance(res, dict) or "summary" not in res:
            return {"ok": False, "stage": "dry_run", "error": "Dry-Run muss ein dict mit Key 'summary' zurückgeben."}
        if len(actions) == 0:
            return {"ok": False, "stage": "dry_run", "error": "Dry-Run hat keine einzige Drohnen-Aktion ausgeführt."}

        # 3) Backup anlegen falls Skill schon existiert (Rollback-Garantie!)
        code_path = self.custom_dir / f"{name}.py"
        meta_path = self.custom_dir / f"{name}.json"
        if code_path.exists():
            ts = time.strftime("%Y%m%d_%H%M%S")
            shutil.copy2(code_path, self.backup_dir / f"{name}_{ts}.py")

        # 4) Speichern & freischalten
        code_path.write_text(code, encoding="utf-8")
        meta = {
            "name": name,
            "description": description.strip(),
            "stage": "draft",  # SN1: 2 klare Stufen — 'draft' (nur Simulator) -> 'live' (Cockpit-Freigabe)
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dry_run_actions": actions,
            "dry_run_result": res,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "name": name,
            "stage": "draft",
            "path": str(code_path),
            "dry_run_actions_count": len(actions),
            "message": f"Skill '{name}' hat AST + Subprozess-Dry-Run ({len(actions)} Schritte) bestanden (Stufe 'draft': im Simulator nutzbar; für Echtflug Cockpit-Freigabe erforderlich).",
        }

    def get_stage(self, name: str) -> str:
        meta_path = self.custom_dir / f"{str(name or '').strip().lower()}.json"
        if not meta_path.exists():
            return "draft"
        try:
            st = str(json.loads(meta_path.read_text(encoding="utf-8")).get("stage") or "draft")
            return "live" if st == "live" else "draft"
        except Exception:
            return "draft"

    def promote_to_live(self, name: str, human_approved: bool = False) -> Dict[str, Any]:
        """SN1: Schaltet einen geprüften Custom-Skill nach expliziter Cockpit-Bestätigung für Echtflug frei."""
        name = str(name or "").strip().lower()
        meta_path = self.custom_dir / f"{name}.json"
        if not meta_path.exists():
            return {"ok": False, "error": f"Custom-Skill '{name}' nicht gefunden."}
        if not human_approved:
            return {"ok": False, "error": "Echtflug-Freigabe erfordert explizite Cockpit-Bestätigung (human_approved=true)."}
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {"name": name}
        meta["stage"] = "live"
        meta["approved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "name": name, "stage": "live"}

    def list_skills(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for mp in sorted(self.custom_dir.glob("*.json")):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                out.append(
                    {
                        "name": m.get("name", mp.stem),
                        "description": m.get("description", ""),
                        "stage": "live" if m.get("stage") == "live" else "draft",
                        "created_at": m.get("created_at", ""),
                    }
                )
            except Exception:
                pass
        return out

    def execute_live(self, name: str, runner: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        name = str(name or "").strip().lower()
        code_path = self.custom_dir / f"{name}.py"
        if not code_path.exists():
            return {"ok": False, "summary": f"Custom-Skill '{name}' nicht gefunden."}
        # SN1: Zentrale Stufenprüfung direkt im Gatekeeper (draft = nur Simulator, live = überall)!
        stage = self.get_stage(name)
        is_sim = bool(runner.drone.get_status().get("airsim_connected")) if hasattr(runner, "drone") else False
        if stage != "live" and not is_sim:
            return {
                "ok": False,
                "summary": f"Custom-Skill '{name}' ist noch in Stufe 'draft' (nur Simulator). Für Echtflug erst im Cockpit freigeben!",
            }
        code = code_path.read_text(encoding="utf-8")
        ok_ast, ast_msg = self.validate_ast(code)
        if not ok_ast:
            return {"ok": False, "summary": f"Skill-Integritätsfehler: {ast_msg}"}
        run_fn = self._compile_run_fn(code)
        live_ctx = LiveSkillContext(runner)
        try:
            res = run_fn(live_ctx, dict(params or {}))
            if not isinstance(res, dict):
                return {"ok": True, "summary": str(res)}
            res.setdefault("ok", True)
            res.setdefault("summary", f"Custom-Skill '{name}' abgeschlossen.")
            return res
        except InterruptedError:
            return {"ok": False, "summary": f"Custom-Skill '{name}' vom Piloten gestoppt."}
        except Exception as exc:
            return {"ok": False, "summary": f"Custom-Skill '{name}' Laufzeitfehler: {exc}"}

    def rollback_skill(self, name: str) -> Dict[str, Any]:
        name = str(name or "").strip().lower()
        code_path = self.custom_dir / f"{name}.py"
        meta_path = self.custom_dir / f"{name}.json"
        backups = sorted(self.backup_dir.glob(f"{name}_*.py"), reverse=True)
        if backups:
            latest = backups[0]
            shutil.copy2(latest, code_path)
            latest.unlink(missing_ok=True)
            return {"ok": True, "message": f"Skill '{name}' auf vorheriges Backup ({latest.name}) zurückgerollt."}
        if code_path.exists():
            code_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return {"ok": True, "message": f"Skill '{name}' entfernt (kein älteres Backup vorhanden)."}
        return {"ok": False, "error": f"Skill '{name}' existiert nicht."}
