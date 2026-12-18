# AGENTS.md – Regeln für die Coding-Agenten (Augustus Aerial)

Dieses Repo wird von **drei Agenten parallel** bearbeitet. Jeder Agent arbeitet in
**seinem eigenen Git-Worktree auf seinem eigenen Branch** und nur in **seinem Bereich**.
So kommen sich die Agenten nicht in die Quere, und jede Änderung ist nachvollziehbar.

Projekt in einem Satz: Frühwarnsystem für Großveranstaltungen. Kameras (fest oder an der
Drohne) laufen lokal auf einer Edge-Box, bauen ein metrisches 3D-Lagebild, messen Dichte und
Bewegung und warnen Einsatzkräfte mit Position. Keine Bildspeicherung, keine Gesichtserkennung,
die Entscheidung trifft immer ein Mensch.

---

## 1. Die drei Agenten und ihre Bereiche

### Agent 1 – Wahrnehmung (Modelle & Training) · Branch `agent/wahrnehmung`
Ziel: die Modell-Pipeline. YOLO-Seg (Gebäude, Fahrzeuge, Flächen), Kopfpunkt-Modell
(APGCC/P2PNet), Tiefe (Depth Anything V2), Skelett nur bei Verdacht (fertiges Pose-Modell).
- `training/`, `data_factory/` (nur Skripte, Prompts, Workflows), `kaggle_head_yolo/`
- `depth_estimator.py`, `panoptic_segmenter.py`, `vision_tracker.py`, `crowd_analyzer.py`
- Tests: neue Tests als `tests/test_wahrnehmung_*.py`

### Agent 2 – Lagebild (3D-Karte, Dichte, Warnung) · Branch `agent/lagebild`
Ziel: aus Kopfpunkten + Tiefe/LiDAR die metrische 3D-Karte, Dichte (Personen/m²),
Geschwindigkeitsfeld, Turbulenz und die Warnlogik.
- `unified_map_3d.py`, `world_model_3d.py`, `scene_reconstructor_3d.py`, `live_pointcloud.py`
- `pointcloud_crowd_monitor.py`, `crowd_physics.py`, `situation_map.py`, `situational_pose.py`
- `map_store.py`, `terrain_mapper.py`, `osm_prior.py`, `predictor.py`, `temporal_memory.py`
- `camera_hub.py`, `camera_model.py`, `camera_autocalib.py`, `camera_pose.json`, `ptz_scheduler.py`
- `jev_client.py`, `jev_state.py`, `schemas/`
- Tests: `tests/test_lagekarte_*.py`, `tests/test_prio1_*.py`, `tests/test_prio2_*.py`, neue als `tests/test_lagebild_*.py`

### Agent 3 – Plattform (Drohne, Steuerung, UI, Harness) · Branch `agent/plattform`
Ziel: Drohnen- und Simulator-Anbindung, Flugfähigkeiten, Sicherheit, Cockpit-UI, LLM-Harness.
- `drone_bridge.py`, `airsim_bridge.py`, `carla_bridge.py`, `ugv_bridge.py`, `ugv/`
- `fleet_manager.py`, `flight_skills.py`, `nbv_planner.py`, `visual_odometry.py`, `live_flight_logger.py`
- `drone_harness.py`, `harness_tools.py`, `decision_engine.py`, `reflex_engine.py`, `reflexes.yaml`
- `safety_gate.py`, `skill_gatekeeper.py`, `competence_monitor.py`, `effort_router.py`
- `episodic_memory.py`, `obsidian_vault.py`, `obsidian_brain/`, `skills/`, `brain/`
- `brain_ui.py`, `brain_ui.html`, `start_all.bat`, `start_sim.bat`, `rosetta_video.sdp`
- `sim_*.py`, `scenario_runner.py`, `sim/scenarios/`
- Tests: `tests/test_carla_suite.py`, `tests/test_precision_landing_*.py`, `tests/test_rosetta_protocol.py`,
  `tests/test_safety_and_gatekeeper.py`, `tests/test_sandbox.py`, neue als `tests/test_plattform_*.py`

### Gemeinsame Dateien (nur nach Absprache)
`shared_state.py`, `metrics.py`, `requirements_*.txt`, `.gitignore`, `.gitattributes`,
`AGENTS.md`, `README.md`, `tests/test_wiring.py`, `tests/test_phases_1_to_6.py`

Wer eine gemeinsame Datei ändern muss:
1. In `COORDINATION.md` eintragen (wer, welche Datei, warum, bis wann).
2. Die Änderung als **eigenen, kleinen Commit** machen – nicht mit anderer Arbeit mischen.
3. Schnittstellen (Funktionssignaturen, JSON-Schemas, Felder in `shared_state`) nur
   **rückwärtskompatibel** erweitern. Felder umbenennen oder löschen nur nach Eintrag
   in `COORDINATION.md` und Freigabe durch Theo.

Dateien außerhalb des eigenen Bereichs: **lesen ja, ändern nein.** Braucht ein Agent dort
etwas, schreibt er es als Aufgabe in `COORDINATION.md` an den zuständigen Agenten.

---

## 2. Arbeitsablauf

```
main  ←  agent/wahrnehmung   (Worktree: ..\augustus-worktrees\wahrnehmung)
      ←  agent/lagebild      (Worktree: ..\augustus-worktrees\lagebild)
      ←  agent/plattform     (Worktree: ..\augustus-worktrees\plattform)
```

1. **Vor dem Start:** `git fetch` (falls Remote) und `git rebase main` im eigenen Branch.
2. **Kleine Commits**, je eine Sache. Format:
   `bereich: was geändert wurde` – z. B. `lagebild: Dichte pro Zelle in Personen/m²`.
3. **Vor jedem Commit:** `python -m pytest -q` im eigenen Worktree. Rote Tests nicht committen.
   Tests, die Simulator oder GPU brauchen, mit `@pytest.mark.slow` markieren.
4. **Zusammenführen in `main` macht nur Theo** (oder ein Agent auf Theos ausdrückliche Anweisung):
   `git checkout main && git merge --no-ff agent/<name>`.
5. Kein `git push --force` auf `main`, kein Umschreiben fremder Branches.

---

## 3. Harte Regeln

- **Nie committen:** `.env`, API-Keys, `kaggle.json`, Modellgewichte (`*.pt`, `*.onnx`, `*.gguf`),
  Datensätze, Logs, Simulatoren. Die `.gitignore` deckt das ab – nicht umgehen (`git add -f`).
- Modelle liegen lokal bzw. auf Kaggle. Im Code nur Pfade über Konfiguration/Umgebungsvariablen,
  nie absolute Pfade wie `C:\Users\...`.
- **Datenschutz ist Kernanforderung:** keine Bilder dauerhaft speichern, keine Gesichtserkennung,
  keine Klassen zur Identifikation von Personen. Logs enthalten nur anonyme Positionen und Zahlen.
- Der Mensch entscheidet: Das System gibt Warnungen und Vorschläge, löst aber selbst keine
  Maßnahmen bei Einsatzkräften aus.
- Antworten, Commit-Nachrichten und Kommentare auf Deutsch.
