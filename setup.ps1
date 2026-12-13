# One-time setup:  right-click > Run with PowerShell  (or  .\setup.ps1)
# The Python environment is kept outside OneDrive so it is not synced.
$ErrorActionPreference = "Stop"
$venv = Join-Path $env:LOCALAPPDATA "thermalsim\venv"
if (-not (Test-Path "$venv\Scripts\python.exe")) { py -3.12 -m venv $venv }
& "$venv\Scripts\python.exe" -m pip install --upgrade pip
& "$venv\Scripts\python.exe" -m pip install -e "$PSScriptRoot[dev]"
Write-Output "Ready. Start the app with 'Start ThermalSim.bat'."
