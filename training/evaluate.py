#!/usr/bin/env python3
"""
Phase 4.3 – Holdout-Modell-Evaluator & Model-Registry (`training/evaluate.py`):
Prüft neue YOLO-Modelle gegen ein festes Holdout-Testset (`dataset/holdout/`) und übernimmt
sie nur in `models/registry.json`, wenn mAP nicht sinkt und der Recall für sicherheitskritische
Klassen (`person`, `power_pole`, `pylon`) steigt oder mindestens gleich bleibt!
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

CRITICAL_CLASSES = ("person", "power_pole", "pylon")


class ModelRegistry:
    """Versionierte Modell-Registry (`models/registry.json`) mit 1-Befehl-Rollback."""

    def __init__(self, path: str = "models/registry.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text(json.dumps({"active": None, "versions": []}, indent=2), encoding="utf-8")

    def load(self) -> Dict[str, Any]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, data: Dict[str, Any]) -> None:
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def gate_and_register(
        self, version: str, model_path: str, metrics: Dict[str, Any]
    ) -> Tuple[bool, str]:
        reg = self.load()
        cur_name = reg.get("active")
        cur_entry = next((v for v in reg.get("versions", []) if v["version"] == cur_name), None)

        new_map = float(metrics.get("map50", 0.0))
        new_rec = metrics.get("recall_per_class") or {}

        if cur_entry is not None:
            old_m = cur_entry.get("metrics") or {}
            old_map = float(old_m.get("map50", 0.0))
            old_rec = old_m.get("recall_per_class") or {}
            if new_map + 1e-4 < old_map:
                return False, f"Abgelehnt: mAP50 gesunken ({new_map:.3f} < {old_map:.3f})."
            for cls_name in CRITICAL_CLASSES:
                if cls_name in old_rec and float(new_rec.get(cls_name, 0.0)) + 1e-4 < float(old_rec[cls_name]):
                    return (
                        False,
                        f"Abgelehnt: Recall für '{cls_name}' gesunken ({new_rec.get(cls_name, 0.0):.3f} < {old_rec[cls_name]:.3f}).",
                    )

        entry = {
            "version": version,
            "model_path": str(model_path),
            "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metrics": metrics,
        }
        reg.setdefault("versions", []).append(entry)
        reg["active"] = version
        self.save(reg)
        return True, f"Modell '{version}' hat Holdout-Gate bestanden (mAP50={new_map:.3f}) und ist jetzt aktiv."

    def rollback(self) -> Tuple[bool, str]:
        reg = self.load()
        vers = reg.get("versions") or []
        if len(vers) < 2:
            return False, "Kein Vorgängermodell in models/registry.json vorhanden."
        cur = reg.get("active")
        prev = next((v for v in reversed(vers[:-1]) if v["version"] != cur), vers[-2])
        reg["active"] = prev["version"]
        self.save(reg)
        return True, f"Zurückgerollt auf Modell '{prev['version']}' ({prev['model_path']})."


def main() -> None:
    p = argparse.ArgumentParser(description="Holdout Model Gate & Registry")
    p.add_argument("--version", default="v1")
    p.add_argument("--model", default="local_llm/models/yolo_seg/yolo11s-p2-seg.onnx")
    p.add_argument("--metrics-json", required=False, help="Pfad zu echter Holdout-Auswertungs-JSON (map50, recall_per_class)")
    p.add_argument("--rollback", action="store_true")
    args = p.parse_args()
    reg = ModelRegistry()
    if args.rollback:
        ok, msg = reg.rollback()
    else:
        if not args.metrics_json:
            raise SystemExit("[BLOCKED] --metrics-json erforderlich (keine erfundenen Standard-Recall-Werte!).")
        mp = Path(args.metrics_json)
        if not mp.exists():
            raise SystemExit(f"[BLOCKED] Metrics-Datei nicht gefunden: {mp}")
        metrics = json.loads(mp.read_text(encoding="utf-8"))
        ok, msg = reg.gate_and_register(args.version, args.model, metrics)
    print(f"[{'OK' if ok else 'BLOCKED'}] {msg}")


if __name__ == "__main__":
    main()
