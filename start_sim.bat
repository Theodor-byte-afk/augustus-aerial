@echo off
cd /d "%~dp0"
set TARGET=%~1
if /i "%TARGET%"=="nh" (
    echo Starte AirSimNH (Photorealistische 3D-Nachbarschaft, 640x360, Mavic-Pro-Profil)...
    start "" "%~dp0sim\AirSimNH\AirSimNH\WindowsNoEditor\AirSimNH\Binaries\Win64\AirSimNH.exe" -ResX=640 -ResY=360 -windowed -NoVSync -unattended
) else (
    echo Starte AirSim CityEnviron (Mavic Pro Digital Twin, 640x360)...
    start "" "%~dp0sim\CityEnviron\CityEnviron\WindowsNoEditor\CityEnviron\Binaries\Win64\CityEnviron.exe" -ResX=640 -ResY=360 -windowed -NoVSync -unattended
)
