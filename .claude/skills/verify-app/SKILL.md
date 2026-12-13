---
name: verify-app
description: Run, test and screenshot ThermalSim. Use to run or launch the app, run the tests, or confirm a change works in the real GUI before saving a milestone.
---

# Verify ThermalSim

`python` is not on PATH. Use the project venv (rebuild it with `.\setup.ps1`).

```powershell
$py = "$env:LOCALAPPDATA\thermalsim\venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
```

## Tests

```powershell
& $py -m pytest tests -q -p no:cacheprovider -W ignore
```

## GUI check

Builds every package, runs each analysis, saves and reopens a project.
Screenshots only the app's own window into the folder you pass.

```powershell
New-Item -ItemType Directory -Force "$env:TEMP\thermalsim-shots" | Out-Null
& $py -u tools\gui_check.py "$env:TEMP\thermalsim-shots"
```

It passes when it prints `errors: []` and `reload matches: True`.
Then look at the screenshots: a passing script does not show that a plot is
readable. Add a step to the script for every new GUI feature.

## Launch for the user

`Start ThermalSim.bat`, or `& $py -m thermalsim.gui`. Stop only processes you
started, by id.

## Gotchas

- Scripts that solve in parallel need an `if __name__ == "__main__":` guard,
  or Windows worker processes re-run them.
- Read `render.py` and `theme.py` before adding a plot, and invoke the dataviz
  skill before writing chart code.
