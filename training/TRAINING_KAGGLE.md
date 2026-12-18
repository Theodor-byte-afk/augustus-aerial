# Augustus Aerial – Crowd- und Fahrzeug-Detektor trainieren (Kaggle, kostenlos)

Ergebnis: ein ONNX-Modell mit 8 Klassen (`person, bicycle, car, van, truck, bus, motorcycle, head`),
das über DirectML auf der RX 5700 XT läuft.

## 1. Kaggle-Notebook anlegen
1. Auf kaggle.com einloggen, Telefonnummer verifizieren (nötig für GPU + Internet).
2. **Create → New Notebook**.
3. Rechts unter **Settings**: *Accelerator* = **GPU T4 x2** oder **P100**, *Internet* = **On**.
4. Kostenlos sind etwa 30 GPU-Stunden pro Woche. Ein Lauf mit 120 Epochen bei 1280 px dauert etwa 15–25 Stunden,
   also über zwei Sitzungen mit `resume` (siehe unten) oder zuerst mit 60 Epochen.

## 2. CrowdHuman hinzufügen (für Köpfe in dichten Mengen)
Rechts **Add Input**, nach „CrowdHuman“ suchen und einen Datensatz wählen, der `annotation_train.odgt`,
`annotation_val.odgt` und die Bilder enthält. Der Pfad erscheint unter `/kaggle/input/<name>`.
VisDrone braucht keinen Zwischenschritt, das lädt das Skript selbst.

## 3. Zellen im Notebook
```python
!pip install -q ultralytics onnx onnxslim
# augustus_crowd_train.py über "Add Input → Upload" hochladen oder per %%writefile einfügen
!cp /kaggle/input/augustus-skript/augustus_crowd_train.py .
!python augustus_crowd_train.py selftest --model yolo11n.pt          # 1 Minute, prüft alles
!python augustus_crowd_train.py prepare --crowdhuman /kaggle/input/crowdhuman
!python augustus_crowd_train.py train --epochs 120 --imgsz 1280 --batch 8 --device 0,1
!python augustus_crowd_train.py export --imgsz 1280
```
Bei einer P100 (eine GPU) heißt es `--device 0`. Bei zu wenig Speicher `--batch 4`.

Abgebrochenen Lauf fortsetzen:
```python
from ultralytics import YOLO
YOLO("runs/augustus/crowd_v1/weights/last.pt").train(resume=True)
```

## 4. Ergebnis herunterladen
Aus `runs/augustus/crowd_v1/weights/` diese Dateien holen:
- `best.onnx` (für die Software)
- `best.json` (Klassenliste)
- `best.pt` (zum Weitertrainieren)

Die Kurven in `results.png` und die Matrix in `confusion_matrix.png` zeigen, wie gut es geworden ist.
Wichtigste Zahl: **mAP50 für `person` und `head`** im Vergleich zum alten Modell.

## 5. Für Antigravity: Einbau in die Software
- Ausgabe des ONNX-Modells: `(1, 12, N)` = 4 Boxwerte + 8 Klassenwerte; NMS selbst machen (wie beim bisherigen YOLO).
- Eingabe 1280 × 1280, RGB, 0–1 skaliert, Letterbox.
- Läuft **neben** dem Segmentierungsmodell oder ersetzt dessen Detektionspfad. SegFormer bleibt für die Flächen.
- Danach: Fahrzeuge an BoT-SORT übergeben, Köpfe und Personen an ByteTrack; für dichte Bereiche später das Dichtenetz.
- Weiterhin `DML_GPU_LOCK` verwenden. Bei 1280 px auf der RX 5700 XT etwa 8–12 FPS erwarten; für
  Live-Betrieb `--imgsz 960` exportieren oder nur jedes 2. Bild auswerten.

## Hinweise
- VisDrone und CrowdHuman sind nur für Forschung lizenziert, passend zu eurem Projekt.
- Kopf-Boxen stammen aus CrowdHuman (Bodenperspektive). In VisDrone-Bildern sind Köpfe nicht markiert,
  deshalb erkennt das Modell Köpfe aus großer Höhe zunächst schwächer. Nächster Schritt: DroneCrowd
  (Kopfpunkte aus der Drohnensicht) oder synthetische Szenen aus dem Simulator ergänzen.
- Bewusst keine Bilder von echten Demos oder Märkten aus dem Netz: darauf sind erkennbare Personen
  ohne Einwilligung (DSGVO), und solche Daten würden jeden Förderantrag belasten.
