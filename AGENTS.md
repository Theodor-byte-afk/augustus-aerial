# AGENTS.md – Regeln für die Coding-Agenten (Augustus Aerial v2)

Dieses Repo wird von **drei Agenten parallel** bearbeitet. Jeder Agent arbeitet in
**seinem eigenen Git-Worktree auf seinem eigenen Branch** und nur in **seinem Bereich**.
So kommen sich die Agenten nicht in die Quere, und jede Änderung ist nachvollziehbar.

**Projekt in einem Satz:** Lokale Edge-Lagebild-Plattform für Sicherheitsdienste bei
Großveranstaltungen. Kameras (fest, PTZ, Mast oder optional an der Drohne) und
Laser-Entfernungsmesser bauen ein metrisches 3D-Lagebild auf, messen Dichte und Bewegung
und schlagen Einsatzkräften Warnungen mit Position vor. Keine Bildspeicherung, keine
Gesichtserkennung, die Entscheidung trifft immer ein Mensch.

Architektur-Übersicht: siehe `ARCHITECTURE_V2.md`.
Alter Drohnen-/Simulator-Stand: archiviert im Git-Branch `legacy-drohne`.

---

## 1. Die drei Agenten und ihre Bereiche (6 Schichten)

### Agent 1 – Wahrnehmung (Schichten 1 & 2: Sensoren & Modelle) · Branch `agent/wahrnehmung`
Ziel: Sensoren (Kamera, PTZ, Laser-Entfernungsmesser, schmaler Drohnen-Adapter) und
Modell-Pipeline (VisDrone-YOLO, Kopfpunkt-Modell APGCC/P2PNet, Tiefe Depth Anything V2,
situatives Skelett nur bei Verdacht).
- `augustus/sensors/`, `augustus/perception/`
- `training/`, `data_factory/` (nur Skripte, Prompts, Workflows), `kaggle_head_yolo/`
- `depth_estimator.py`, `panoptic_segmenter.py`, `vision_tracker.py`, `crowd_analyzer.py`
- `camera_hub.py`, `camera_model.py`, `camera_autocalib.py`, `camera_pose.json`
- Tests: neue Tests als `tests/test_wahrnehmung_*.py`

### Agent 2 – Lagebild (Schichten 3 & 4: Raum & Lage) · Branch `agent/lagebild`
Ziel: laser-geeichte metrische 3D-Karte, anonyme 3D-Punktwolke, Dichte (Personen/m²),
Geschwindigkeitsfeld, Helbing-Turbulenz, Heatmap und deterministische Regel-Warnungen.
- `augustus/spatial/`, `augustus/situation/`
- `unified_map_3d.py`, `scene_reconstructor_3d.py`, `live_pointcloud.py`, `terrain_mapper.py`
- `crowd_physics.py`, `situation_map.py`, `situational_pose.py`, `ptz_scheduler.py`
- `osm_prior.py`, `predictor.py`, `schemas/`
- Tests: `tests/test_prio1_*.py`, `tests/test_prio2_*.py`, neue als `tests/test_lagebild_*.py`

### Agent 3 – Leitstand & Integration (Schichten 5 & 6: Assistenz & Leitstand) · Branch `agent/plattform`
Ziel: rein beratende LLM-/Jev-Assistenz (löst nie selbst Alarme aus), Leitstand-UI
(Live-Heatmap, 3D-Karte, Freigeben/Verwerfen), API-Schnittstellen und anonymes Audit-Log.
- `augustus/assistant/`, `augustus/command/`, `run_v2.py`
- `jev_client.py`, `jev_state.py`, `decision_engine.py`, `brain_ui.html`
- Tests: `tests/test_v2_pipeline.py`, neue als `tests/test_plattform_*.py`

### Gemeinsame Dateien (nur nach Absprache)
`augustus/contracts.py`, `ARCHITECTURE_V2.md`, `COORDINATION.md`, `AGENTS.md`, `README.md`,
`requirements_*.txt`, `.gitignore`, `.gitattributes`, `shared_state.py`, `metrics.py`

Wer eine gemeinsame Datei ändern muss:
1. In `COORDINATION.md` eintragen (wer, welche Datei, warum, bis wann).
2. Die Änderung als **eigenen, kleinen Commit** machen – nicht mit anderer Arbeit mischen.
3. Schnittstellen (`augustus/contracts.py`, JSON-Schemas) nur **rückwärtskompatibel** erweitern.

---

## 2. Arbeitsablauf

```text
v2 / main  ←  agent/wahrnehmung   (Worktree: ..\augustus-worktrees\wahrnehmung)
           ←  agent/lagebild      (Worktree: ..\augustus-worktrees\lagebild)
           ←  agent/plattform     (Worktree: ..\augustus-worktrees\plattform)
legacy-drohne (Archiv für alte Drohnensteuerung / Simulatoren)
```

1. **Vor dem Start:** `git rebase v2` (bzw. `main`) im eigenen Branch.
2. **Kleine Commits**, je eine Sache. Format: `bereich: was geändert wurde`.
3. **Vor jedem Commit:** Tests im eigenen Worktree ausführen. Rote Tests nicht committen.
4. **Zusammenführen in `main` macht nur Theo** (oder ein Agent auf Theos ausdrückliche Anweisung):
   `git checkout main && git merge --no-ff <branch>`.
5. Kein `git push --force` auf `main`, kein Umschreiben fremder Branches.

---

## 3. Harte Regeln

- **Nie committen:** `.env`, API-Keys, `kaggle.json`, Modellgewichte (`*.pt`, `*.onnx`, `*.gguf`),
  Datensätze, Logs, Simulatoren. Die `.gitignore` deckt das ab – nicht umgehen (`git add -f`).
- Modelle liegen lokal bzw. auf Kaggle. Im Code nur Pfade über Konfiguration/Umgebungsvariablen,
  nie absolute Pfade wie `C:\Users\...`.
- **Datenschutz ist Kernanforderung:** keine Bilder dauerhaft speichern, keine Gesichtserkennung,
  keine Klassen zur Identifikation von Personen. Logs enthalten nur anonyme Positionen und Zahlen.
- **Der Mensch entscheidet:** Das System gibt regelbasierte Warnungen und beratende Vorschläge,
  löst aber selbst keine Maßnahmen bei Einsatzkräften aus. Das LLM löst niemals selbst Alarme aus.
- Antworten, Commit-Nachrichten und Kommentare auf Deutsch.
