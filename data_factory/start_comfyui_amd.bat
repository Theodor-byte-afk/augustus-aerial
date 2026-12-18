@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Augustus Aerial - ComfyUI AMD DirectML (RX 5700 XT 8GB)
echo   http://127.0.0.1:8188
echo ============================================================

".venv\Scripts\python.exe" "ComfyUI\main.py" --directml --lowvram --fp16-vae --disable-smart-memory --listen 127.0.0.1 --port 8188 %*
pause
