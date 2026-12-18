# COORDINATION.md – Absprachen zwischen den Agenten

Hier tragen die Agenten ein, wenn sie **gemeinsame Dateien** ändern wollen oder vom
anderen Bereich etwas brauchen. Erledigtes nach unten in „Erledigt“ verschieben.

## Offen

| Datum | Von | An | Datei / Thema | Was & warum | Status |
|---|---|---|---|---|---|
| | | | | | |

## Schnittstellen (verbindlich)

- **Kopfpunkte (Wahrnehmung → Lagebild):** Liste von Punkten `(x_px, y_px, score)` je Bild
  plus Kamera-ID und Zeitstempel. Genaues Format hier festhalten, sobald es steht.
- **Tiefe (Wahrnehmung → Lagebild):** Tiefenkarte in Metern oder relativ – hier festhalten.
- **Warnung (Lagebild → Plattform/UI):** Schema in `schemas/situation_map_v1.schema.json`.

## Erledigt

| Datum | Von | Datei / Thema | Ergebnis |
|---|---|---|---|
