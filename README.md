# Augustus Aerial v2 – Edge-Lagebild für Sicherheitsdienste

Lokale Edge-KI-Plattform für die Sicherheit von Menschenmengen bei Großveranstaltungen
(Weihnachtsmärkte, Festivals, Stadien). Kameras (fest, PTZ, Mast oder optional eine Drohne)
und Laser-Entfernungsmesser erzeugen ein metrisches 3D-Lagebild mit Live-Heatmap,
Crowd-Physik und regelbasierten Warnvorschlägen für den Leitstand.

- **100 % lokal auf der Edge-Box:** keine dauerhafte Bildspeicherung, keine Gesichtserkennung.
- **Nachvollziehbare Regeln:** Alarme entstehen aus festen Schwellwerten (Dichte, Helbing-Druck,
  Divergenz, liegende Person) – **der Mensch im Leitstand entscheidet immer.**
- **6-Schichten-Architektur:** siehe [ARCHITECTURE_V2.md](ARCHITECTURE_V2.md).

## Schnellstart (v2 Leitstand)

```powershell
python run_v2.py --port 8081
```

Anschließend im Browser öffnen: `http://127.0.0.1:8081/`

- **Live-Feed & Heatmap:** entkoppelter 20+-FPS-Stream mit asynchroner 4K-/HD-KI-Pipeline
- **3D-Karte:** metrische 3D-Punktwolke, Crowd-Dichtezellen und orientierte 3D-Strukturen
- **Laser-Kalibrierung:** `POST /api/v2/laser` mit `(u_norm, v_norm, distance_m)`
- **Audit-Log:** anonyme JSONL-Protokollierung in `logs/v2_audit.jsonl`

## Tests

```powershell
python -m pytest tests/test_v2_pipeline.py tests/test_prio1_map3d_multicam.py tests/test_prio2_crowd_physics_privacy.py -q
```

## Git-Struktur

- `v2`: aktuelle 6-Schichten-Architektur (`augustus/`)
- `legacy-drohne`: archivierte autonome Drohnensteuerung, AirSim/CARLA-Bridges & Flug-Skills
- `agent/wahrnehmung`, `agent/lagebild`, `agent/plattform`: Worktrees der drei Entwicklungsbereiche (siehe [AGENTS.md](AGENTS.md))
