# Synthetische Trainingsdaten aus AirSim – Anleitung

`augustus_simdata.py` erzeugt automatisch gelabelte Daten. Die Labels kommen aus AirSims Segmentierungskamera,
also pixelgenau und ohne Handarbeit.

| Ausgabe | Wofür |
|---|---|
| `det/` | YOLO-Boxen, gleiche 8 Klassen wie `augustus_crowd_train.py` |
| `seg/` | YOLO-Segmentierung (Polygone) für das `-seg`-Modell (yolo11s-p2-seg) |
| `pointclouds/*.ply` | 3D-Punktwolke aus der Tiefenkamera, Welt-NED, mit Farbe, Klasse und Instanz-ID je Punkt |
| `lidar/*.ply` | optional: LiDAR-Punkte mit Klasse (für ein späteres Punktwolken-Modell, z. B. PointNet++) |
| `meta.jsonl` | je Bild: Position, Höhe, Gimbal, Yaw, Tageszeit, Wetter, Kamera-Pose, Objektzahlen |

Variiert wird pro Bild: Position im Radius, Höhe 15–80 m, Gimbal −90° bis −35°, Yaw.
Alle 25 Bilder wechseln Tageszeit (morgens bis 23 Uhr) und Wetter (klar, Nebel, Regen, Schnee, Staub).

## Ablauf auf dem PC
```powershell
pip install airsim msgpack-rpc-python numpy opencv-python
# 1. settings.json anpassen (Vorlage: python augustus_simdata.py --help), Umgebung starten
# 2. Welche Objekte gibt es? Personen und Fahrzeuge finden:
python augustus_simdata.py --list-objects > objekte.txt
# 3. Falls die Namen nicht passen: classmap.json, z. B. {"person": "BP_Walker|Crowd", "car": "SM_Car|Vehicle"}
python augustus_simdata.py --out D:\augustus_sim --frames 3000 --radius 200 --classmap classmap.json
# optional mit LiDAR:  --lidar Lidar1
```
Etwa 2–4 Bilder pro Sekunde, also 3000 Bilder in rund 20 Minuten. **Nicht gleichzeitig mit brain_ui.py
fliegen**: das Skript teleportiert die Drohne.

Danach zusammen mit den echten Datensätzen trainieren (Kaggle oder lokal):
```bash
python augustus_crowd_train.py prepare --synthetic /kaggle/input/augustus-sim --crowdhuman /kaggle/input/crowdhuman
python augustus_crowd_train.py train --epochs 120 --imgsz 1280
```
Für das Segmentierungsmodell direkt: `yolo train model=yolo11s-seg.pt data=D:\augustus_sim\seg\augustus_sim_seg.yaml imgsz=1280`

## Wichtig: welche Umgebung?
Das Skript labelt, was in der Umgebung steht. Die bisherigen Umgebungen sind dafür dünn besetzt:
- **AirSimNH:** Häuser und ein paar Autos, keine Menschen. Taugt nur für Fahrzeuge und Dächer.
- **CityEnviron:** Straßen und Fahrzeuge, kaum Fußgänger.
- **Für Menschenmengen** (Festival, Weihnachtsmarkt) braucht es eine Umgebung mit Figuren. Möglichkeiten:
  1. **Colosseum (AirSim-Fork für Unreal Engine 5) mit der Epic-Demo „City Sample“**: Straßen, Verkehr und
     Menschenmengen sind fertig vorhanden. Aufwendig: über 100 GB, starke GPU, einige Tage Einrichtung.
  2. **Eigene Szene in Unreal**: ein Platz mit Buden (Weihnachtsmarkt) bzw. Bühne und Zaun (Festival),
     dazu viele Figuren aus kostenlosen Assets (z. B. Mixamo-Charaktere) per Blueprint verteilt.
     Die Namen der Figuren mit `BP_Ped` o. ä. beginnen lassen, dann greift die Klassenzuordnung automatisch.
- Vor dem großen Lauf mit `--frames 20` testen und in ein paar `seg/labels`-Dateien schauen, ob Personen auftauchen.
  Skelett-Meshes (animierte Figuren) bekommen in manchen AirSim-Versionen keine eigene Segmentierungs-ID; das zeigt
  dieser Test sofort.

## Grenzen
- Köpfe (`head`) werden synthetisch nicht gelabelt: die Figuren sind ein einziges Mesh. Köpfe kommen weiter aus CrowdHuman.
- Synthetische Bilder sehen anders aus als echte. Faustregel: höchstens etwa 50 % synthetisch mischen und
  **nur auf echten Bildern auswerten** (VisDrone-Validierung).
- Bei mehr als 254 Zielobjekten teilen sich Objekte eine ID. Getrennt wird dann über zusammenhängende
  Flächen; stark überlappende Personen können dabei zu einer Box verschmelzen.
