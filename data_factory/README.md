# Augustus Aerial – Lokale SDXL Data Factory (AMD RX 5700 XT / 8 GB VRAM)

Isolierte, 100 % lokale Bildgenerierungs-Umgebung zur Erzeugung fotorealistischer Drohnen- und Mastkamera-Trainingsbilder für unsere YOLO- und Crowd-Safety-Modelle (Weihnachtsmärkte, Festivals, Stadion-Vorplätze, blockierte Notausgänge, medizinische Notfälle, Fahrzeug-Frühwarnung & Hard Negatives).

## Modell-Stack (optimiert für 8 GB VRAM + DirectML)
| Baustein | Datei in `ComfyUI/models/` | Rolle |
|---|---|---|
| Basis-Checkpoint | `checkpoints/RealVisXL_V5.0_fp16.safetensors` | Fotorealistisches SDXL-Basismodell (FP16) |
| 4-Step LoRA | `loras/dmd2_sdxl_4step_lora_fp16.safetensors` | DMD2 4-Step-Destillation (`steps=4`, `cfg=1.0`, `lcm`) |
| FP16-VAE-Fix | `vae/sdxl_vae_fp16_fix.safetensors` | Verhindert FP32-VAE-Fallback & schwarze NaN-Bilder |
| ControlNet Depth | `controlnet/diffusers_xl_depth_mid.safetensors` | Überträgt Simulator-Tiefengeometrie (16:9) |
| IP-Adapter Plus | `ipadapter/ip-adapter-plus_sdxl_vit-h.safetensors` + `clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | Leicht gewichtete (`0.28`, `style transfer`) DJI-Mavic-Pro-Sensor- & Farbreferenz |

## Isolation
Diese Umgebung nutzt ihre eigene Python-3.10-Umgebung in `data_factory/.venv` mit `ComfyUI v0.3.77` (letzte stabile Release-Reihe mit nativem `--directml`-Support) und `torch-directml==0.2.5.dev240914`. Die Haupt-Python-Umgebung des Drohnen-Cockpits (`onnxruntime-directml`, `airsim`, `carla`, `ultralytics`) bleibt vollständig unberührt.

## Workflow (3 Schritte)

### 1. ComfyUI auf der RX 5700 XT starten
Doppelklick auf `start_comfyui_amd.bat` (oder im Terminal):
```powershell
.\data_factory\start_comfyui_amd.bat
```
Startet ComfyUI unter `http://127.0.0.1:8188` mit `--directml --lowvram --fp16-vae --disable-smart-memory`.

### 2. Prompts + Tiefenkarten / Mavic-Referenzen vorbereiten
- **Echte Mavic-Pro-Referenzbilder:** 2–8 echte Standbilder der DJI Mavic Pro einfach in `data_factory/inputs/mavic_refs/` ablegen (alte Platzhalter dort vorher löschen).
- **Tiefenkarten aus Simulator-Frames erzeugen:**
  ```powershell
  .\data_factory\.venv\Scripts\python.exe .\data_factory\02_prepare_depth_and_refs.py --max-depth 20
  ```
- **Strukturierte Trainings-Prompts erzeugen (z. B. 200 Stück):**
  ```powershell
  .\data_factory\.venv\Scripts\python.exe .\data_factory\01_generate_prompts.py --count 200 --seed 42
  ```

### 3. Headless Batch-Generierung starten
- **Schnell & maximal vielfältig (Text → Bild, DMD2 4-Step):**
  ```powershell
  .\data_factory\.venv\Scripts\python.exe .\data_factory\03_batch_generate_comfy.py --count 100 --resume
  ```
- **Mit Simulator-Tiefengeometrie + Mavic-Pro-Farbreferenz (ControlNet Depth + IP-Adapter):**
  ```powershell
  .\data_factory\.venv\Scripts\python.exe .\data_factory\03_batch_generate_comfy.py --count 100 --use-depth --use-ipadapter --resume
  ```

Alle Bilder landen in `data_factory/output/images/`, die zugehörigen Metadaten (Szenario, Prompt, Seed, Ziel-Klassen, Generierungsdauer, Depth-/Referenzquelle) in `data_factory/output/meta/`. Mit `--resume` lassen sich unterbrochene Nachtläufe jederzeit nahtlos fortsetzen.
