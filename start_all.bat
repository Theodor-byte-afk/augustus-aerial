@echo off
cd /d "%~dp0"
echo Starte Mavic Pro Autonomous Flight Cockpit (DeepSeek Harness + DirectML Vision + RosettaDrone)...
start "Mavic Flight Cockpit" cmd /k "python brain_ui.py --port 8080"
timeout /t 3 /nobreak >nul
start http://127.0.0.1:8080
