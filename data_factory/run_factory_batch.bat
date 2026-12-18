@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Augustus Aerial - Synthetic YOLO Data Factory Batch Run
echo ============================================================
echo 1) Generating 100 structured aerial crowd prompts...
".venv\Scripts\python.exe" "01_generate_prompts.py" --count 100 --seed 42
echo.
echo 2) Running headless ComfyUI batch (DMD2-SDXL 4-step + ControlNet Depth + IP-Adapter)...
echo    (Make sure start_comfyui_amd.bat is running on http://127.0.0.1:8188)
".venv\Scripts\python.exe" "03_batch_generate_comfy.py" --use-depth --use-ipadapter --resume %*
pause
