#!/usr/bin/env python3
"""
Obsidian Vault Manager für das DeepSeek-Gehirn.
Alle Dateioperationen sind strikt auf das konfigurierte Vault-Verzeichnis begrenzt.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import List


class ObsidianVault:
    def __init__(self, vault_path: str = "obsidian_brain") -> None:
        self.root = Path(vault_path).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in ("Orte", "Orte/Bilder", "Wissen", "skills"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def _safe_path(self, rel_path: str) -> Path:
        clean = rel_path.strip().lstrip("/\\")
        target = (self.root / clean).resolve()
        # Sicherer Präfix-Check via commonpath (verhindert Geschwisterordner-Ausbruch wie obsidian_brain_evil!)
        if os.path.commonpath([str(self.root), str(target)]) != str(self.root):
            raise ValueError(f"Zugriff außerhalb des Vaults verweigert: {rel_path}")
        return target

    def list_notes(self, folder: str = "") -> List[str]:
        base = self._safe_path(folder) if folder else self.root
        if not base.exists():
            return []
        return sorted(
            str(p.relative_to(self.root)).replace("\\", "/")
            for p in base.rglob("*.md")
        )

    def read_note(self, rel_path: str) -> str:
        path = self._safe_path(rel_path)
        if not path.exists():
            return f"[FEHLER] Notiz nicht gefunden: {rel_path}"
        return path.read_text(encoding="utf-8")

    def append_tagebuch(self, entry: str) -> str:
        path = self._safe_path("Tagebuch.md")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        block = f"\n### {timestamp}\n{entry.strip()}\n"
        if not path.exists():
            path.write_text("# Tagebuch\n" + block, encoding="utf-8")
        else:
            with path.open("a", encoding="utf-8") as f:
                f.write(block)
        return f"Tagebuch-Eintrag hinzugefügt ({timestamp})."
