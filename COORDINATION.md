# COORDINATION.md – Absprachen zwischen den Agenten

Hier tragen die Agenten ein, wenn sie **gemeinsame Dateien** ändern wollen oder vom
anderen Bereich etwas brauchen. Erledigtes nach unten in „Erledigt“ verschieben.

## Offen

| Datum | Von | An | Datei / Thema | Was & warum | Status |
|---|---|---|---|---|---|
| 2026-12-21 | Review | **Agent 1 (Wahrnehmung)** | `augustus/perception/`, `training/` | **Prio 5 – Dichte Menge (APGCC/P2PNet + SAHI-Kacheln):** Höhere Erfassungsquote in der hinteren dichten Budengasse; Lichterketten-Fehlalarme prüfen/filtern; mehr Fahrzeug-Klassen-Recall. | offen |
| 2026-12-21 | Review | **Agent 2 (Lagebild)** | `augustus/spatial/projector.py` | **Prio 6 – Frame-Rate-Tracking (21 FPS Propagation):** Zwischen KI-Ticks (4–6 Hz) Positionen pro Video-Frame weiterschätzen, um ID-Churn bei langen Läufen weiter zu senken. | offen |

## Schnittstellen (verbindlich)

- **Kopfpunkte (Wahrnehmung → Lagebild):** Liste von Punkten `(x_px, y_px, score)` je Bild
  plus Kamera-ID und Zeitstempel. Genaues Format hier festhalten, sobald es steht.
- **Tiefe (Wahrnehmung → Lagebild):** Tiefenkarte in Metern oder relativ – hier festhalten.
- **Warnung (Lagebild → Plattform/UI):** Schema in `schemas/situation_map_v1.schema.json`.

## Erledigt

| Datum | Von | Datei / Thema | Ergebnis |
|---|---|---|---|
| 2026-12-21 | Agent 2+3 | `augustus/contracts.py`, `augustus/situation/engine.py`, `augustus/command/server.py` | **Prio 1–4 umgesetzt:** Zell-Dichte (2×2 m) mit Hotspot + `UNKALIBRIERT`-Kennzeichnung bei `CALIB:DEFAULT`, eigene Warnung `R_VEHICLE_IN_PEDESTRIAN_ZONE` (WO/WAS/SEIT WANN), ruhige Heatmap + Warnzonen statt ID-Salat (`DEBUG-IDS` optional), `M3 Pose` streng nur auf PTZ-Verdacht/Manuell, Layout/Seitenleiste ohne Abschneiden. |
