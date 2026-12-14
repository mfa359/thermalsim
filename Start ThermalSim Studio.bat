@echo off
set "PY=%LOCALAPPDATA%\thermalsim\venv\Scripts\pythonw.exe"
if not exist "%PY%" (
  echo Run setup.ps1 first.
  pause
  exit /b 1
)
cd /d "%~dp0"
"%LOCALAPPDATA%\thermalsim\venv\Scripts\python.exe" -c "from PySide6 import QtWidgets" >nul 2>&1
if errorlevel 1 (
  echo Run setup.ps1 to install Qt 6 for ThermalSim Studio.
  pause
  exit /b 1
)
start "" "%PY%" -m thermalsim.studio %*
