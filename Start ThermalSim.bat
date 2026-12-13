@echo off
set "PY=%LOCALAPPDATA%\thermalsim\venv\Scripts\pythonw.exe"
if not exist "%PY%" (
  echo Run setup.ps1 once first.
  pause
  exit /b 1
)
start "" "%PY%" -m thermalsim.gui
