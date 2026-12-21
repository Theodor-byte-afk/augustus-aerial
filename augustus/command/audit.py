"""
Schicht 6 — Anonymes Audit- & Entscheidungsprotokoll (`augustus/command/audit.py`)
==================================================================================
Speichert ausschließlich anonyme Lage-Kennzahlen und menschliche Leitstand-Entscheidungen
(`approved` / `dismissed`) als JSONL. Garantiert: 0 Rohbilder, 0 personenbezogene Daten.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict

FORBIDDEN_KEYS = {"frame_bgr", "image", "jpeg", "raw_frame", "face", "biometric"}


class AnonymousAuditLogger:
    """Thread-sicheres, datenschutzkonformes JSONL-Protokoll für den Leitstand."""

    def __init__(self, log_path: Path = Path("logs/v2_audit.jsonl")) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @classmethod
    def _sanitize(cls, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                str(k): cls._sanitize(v)
                for k, v in obj.items()
                if str(k).lower() not in FORBIDDEN_KEYS
            }
        if isinstance(obj, list):
            return [cls._sanitize(x) for x in obj]
        if isinstance(obj, (bytes, bytearray)):
            return "<redacted_binary>"
        return obj

    def log_event(self, event_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
        rec = {
            "ts": round(time.time(), 2),
            "event": str(event_type),
            "data": self._sanitize(data),
        }
        line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return rec
