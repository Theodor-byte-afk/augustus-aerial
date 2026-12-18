# MasterPi Setup – Meilenstein 1: Hardware & Brücke

Dieses Setup bildet die Grundlage für die Steuerung des **Hiwonder MasterPi** vom PC aus inklusive **Watchdog** und **320x240 MJPEG-Stream**.

## Dateien
- `pi_server.py` – Läuft auf dem Raspberry Pi (Kamera-Stream, Mecanum-Räder, Greifarm, Watchdog).
- `main.py` – Läuft auf dem PC (Live-Stream im `FrameBuffer`, Tastatursteuerung, HUD).
- `requirements_pi.txt` / `requirements_pc.txt` – Python-Abhängigkeiten.

## 1. Schnelltest lokal auf dem PC (Simulations-/Mock-Modus)
`pi_server.py` erkennt automatisch, wenn kein `HiwonderSDK` (oder keine Kamera) vorhanden ist, und startet im Mock-Modus mit Testbild.

```bash
pip install -r requirements_pc.txt -r requirements_pi.txt
```

Terminal 1 (Server):
```bash
python pi_server.py
```

Terminal 2 (PC-Client):
```bash
python main.py --url http://127.0.0.1:5000
```

## 2. Betrieb auf dem MasterPi
1. `pi_server.py` und `requirements_pi.txt` auf den Raspberry Pi kopieren.
2. Auf dem Pi starten:
   ```bash
   pip install -r requirements_pi.txt
   python3 pi_server.py --port 5000
   ```
3. Auf dem PC starten (IP des Raspberry Pi eintragen):
   ```bash
   python main.py --url http://<PI-IP>:5000
   ```

## Steuerung (PC)
| Taste | Funktion |
| :--- | :--- |
| `W` / `S` | Vorwärts / Rückwärts |
| `A` / `D` | Seitwärts Links / Rechts (Mecanum) |
| `Q` / `E` | Drehen Links / Rechts |
| `Leertaste` | Sofort-Stopp |
| `O` / `C` | Greifer öffnen / schließen |
| `I` / `K` | Arm-Pitch hoch / runter |
| `J` / `L` | Arm-Basis links / rechts |
| `H` | Arm in Grundstellung (Home) |
| `ESC` | Beenden (sendet automatisch Stopp) |

> **Watchdog:** Wenn länger als `0.6 Sekunden` kein Fahrbefehl mehr ankommt, stoppt `pi_server.py` die Motoren automatisch.
