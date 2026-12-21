# Augustus Aerial v2 – Architektur: Edge-Lagebild für Sicherheitsdienste

> **Leitbild:** Lokale Edge-Software für ein metrisches 3D-Lagebild bei Großveranstaltungen.
> Kameras (fest, PTZ, Mast oder optional an der Drohne) und Laser-Entfernungsmesser liefern
> Messdaten; das System berechnet Dichte, Fluss, Turbulenz und Risiken lokal ohne Bildspeicherung
> und ohne Gesichtserkennung. Feste, nachvollziehbare Regeln schlagen Warnungen vor – **der Mensch
> im Leitstand entscheidet immer.**

---

## 1. Die sechs Schichten (`augustus/`)

```text
[1] augustus/sensors/     Sensoren: feste Kameras, PTZ, Laser-Entfernungsmesser, optional Drohne, LiDAR-Scan
         │  SensorFrame (Bild + Zeitstempel + Pose + Laser-Punkte)
         ▼
[2] augustus/perception/  Wahrnehmung: YOLO (VisDrone/Szene), Kopfpunkte (HeadYOLO/P2PNet), Tiefe, Skelett (nur Verdacht)
         │  PerceptionFrame (Detektionen + Kopfpunkte + relative Tiefenkarte + Segmentierung)
         ▼
[3] augustus/spatial/     Raum: Laser-Eichung der Tiefe → echte Meter, 3D-Punktwolke, metrische 3D-Karte (RANSAC-Fassaden)
         │  SpatialFrame (anonyme 3D-Personenpunkte + 3D-Strukturen + Bodenebene)
         ▼
[4] augustus/situation/   Lage: Dichte (Pers./m²), Fluss, Helbing-Turbulenz, Heatmap, Prognose, feste Schwellwert-Regeln
         │  SituationSnapshot (Zellen + Risiken + regelbasierte Alarm-Vorschläge)
         ▼
[5] augustus/assistant/   Assistenz (LLM / Jev): Lagezusammenfassung, Kamera-/PTZ-Priorisierung, Meldungstexte
         │  AssistantBriefing (NIEMALS eigene Alarmauslösung!)
         ▼
[6] augustus/command/     Leitstand & Schnittstellen: Live-Heatmap, 3D-Karte, Freigabe/Verwerfen, API, anonymes Audit-Log
```

---

## 2. Feste Schnittstellen (`augustus/contracts.py`)

Jede Schicht tauscht ausschließlich typisierte Datenobjekte aus:

| Übergang | Datenobjekt | Inhalt (ohne Rohbilder in Logs/Cloud) |
|---|---|---|
| `1 → 2` | `SensorFrame` | `cam_id`, `ts_wall`, `ts_mono`, `pose` (`CameraPose`), `laser_points` (`List[LaserPoint]`), `frame_bgr` (nur im RAM!) |
| `2 → 3` | `PerceptionFrame` | `cam_id`, `ts_wall`, `detections` (YOLO), `head_points` `(u, v, conf, source)`, `depth_map_rel`, `aerial_map`, `pose_result` |
| `3 → 4` | `SpatialFrame` | `cam_id`, `ts_wall`, `depth_scale_m`, `depth_calib_source` (`laser`/`ground`/`default`), `persons_3d` (`id, e, n, z, vx, vy, state`), `map3d_rev` |
| `4 → 5/6` | `SituationSnapshot` | `ts_wall`, `person_count`, `max_density_pm2`, `helbing_pressure`, `divergence`, `counterflow_ratio`, `risk_level`, `proposals` (`AlertProposal[]`) |
| `5 → 6` | `AssistantBriefing` | `summary_de`, `camera_priorities`, `draft_message`, `model`, `advisory_only=True` |

---

## 3. Übernahme bewährter Module vs. `legacy-drohne`

Alle alten Dateien bleiben vollständig im Git-Branch **`legacy-drohne`** erhalten. Auf **`v2`**
werden ausschließlich die erprobten Kernmodule über saubere Adapter eingebunden:

| Bereich | Übernommen / Neu in `v2` (`augustus/`) | Archiviert in `legacy-drohne` |
|---|---|---|
| **Schicht 1: Sensoren** | `augustus/sensors/laser_calib.py` (NEU), `camera_source.py` (NEU), `camera_hub.py`, `camera_model.py`, `camera_autocalib.py` | `drone_bridge.py`, `airsim_bridge.py`, `carla_bridge.py`, `ugv_bridge.py`, `rosetta_video.sdp`, `RosettaDrone.apk`, `visual_odometry.py` |
| **Schicht 2: Wahrnehmung** | `augustus/perception/pipeline.py`, `depth_estimator.py`, `panoptic_segmenter.py`, `situational_pose.py`, `vision_tracker.py` | `sim_carla_scenarios.py`, `sim_crowd_scenario.py`, `sim_dynamic_traffic.py`, `scenario_runner.py` |
| **Schicht 3: Raum** | `augustus/spatial/projector.py`, `unified_map_3d.py`, `live_pointcloud.py`, `terrain_mapper.py`, `osm_prior.py`, `scene_reconstructor_3d.py` | `world_model_3d.py` (alte Drohnen-Landeflächen-Logik), `nbv_planner.py` |
| **Schicht 4: Lage** | `augustus/situation/engine.py`, `crowd_physics.py`, `situation_map.py`, `ptz_scheduler.py`, `predictor.py` | `reflex_engine.py`, `reflexes.yaml`, `safety_gate.py`, `skill_gatekeeper.py`, `competence_monitor.py` |
| **Schicht 5: Assistenz** | `augustus/assistant/advisor.py`, `jev_state.py`, `jev_client.py` | `drone_harness.py`, `harness_tools.py`, `flight_skills.py`, `fleet_manager.py`, `effort_router.py`, `episodic_memory.py`, `obsidian_vault.py` |
| **Schicht 6: Leitstand** | `augustus/command/server.py`, `augustus/command/audit.py`, `run_v2.py`, `brain_ui.html` (wird schrittweise auf v2-API umgestellt) | `brain_ui.py` (alter Monolith mit AirSim/Mavic-Startpfad), `live_flight_logger.py` |

---

## 4. Zuordnung für die drei Coding-Agenten

| Agent | Branch | Zuständige Schichten |
|---|---|---|
| **Agent 1 – Wahrnehmung** | `agent/wahrnehmung` | Schichten **1 & 2** (`augustus/sensors/`, `augustus/perception/`, `training/`, `data_factory/`) |
| **Agent 2 – Lagebild** | `agent/lagebild` | Schichten **3 & 4** (`augustus/spatial/`, `augustus/situation/`, `schemas/`) |
| **Agent 3 – Leitstand & Integration** | `agent/plattform` | Schichten **5 & 6** (`augustus/assistant/`, `augustus/command/`, `run_v2.py`) |

---

## 5. Datenschutz- & Sicherheits-Invarianten (hart)

1. **Keine Bildspeicherung:** `SensorFrame.frame_bgr` existiert ausschließlich flüchtig im RAM.
2. **Keine Gesichtserkennung / Personen-Identifikation:** nur anonyme Track-IDs, 3D-Koordinaten und Dichte-Zahlen.
3. **LLM löst nie Alarme aus:** Warnungen entstehen ausschließlich in Schicht 4 (`augustus/situation/engine.py`) aus nachvollziehbaren Schwellwert-Regeln.
4. **Mensch entscheidet:** Jeder Einsatzvorschlag landet im Leitstand (`Freigeben` / `Verwerfen`) und wird anonym in `logs/v2_audit.jsonl` protokolliert.
