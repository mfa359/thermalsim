# ThermalSim developer handoff

Start each new main session by checking usage and launching the project
autosave watcher once from the repository root. Skip this in subagents.

```powershell
$py = "$env:LOCALAPPDATA\thermalsim\venv\Scripts\python.exe"
& $py -B tools\quota.py
Start-Process -FilePath $py -ArgumentList '-B tools\quota.py --watch' -WorkingDirectory $PWD.Path -WindowStyle Hidden
```

Recheck `& $py -B tools\quota.py` before long jobs and at milestones. If the
five-hour window reports 85% or more used, update PROGRESS.md immediately,
save the current work, and avoid starting another long job. The watcher saves
changed source every five minutes or every 30 seconds above the threshold.
It exits after 30 minutes without source edits. Quota events are best effort.
Keep manual milestone saves even if the watcher runs.

Read PROGRESS.md, README.md and CLAUDE.md, then run
`git status --short --branch` and `git log -3 --oneline`. Treat work in the
tree as potentially newer than the last milestone. Keep work already present.

The owner's long-term goal is broad SolidWorks-style CAD plus Ansys Icepak-style
electronics cooling, focused on IC packages and small boards. The owner values
both disciplines equally, has no small installer target, wants independently
maintainable modules, and chose Qt 6 Studio alongside the original desktop.
Keep Python for automation and workflow, OpenCascade and VTK for geometry and
rendering, and compiled numerical kernels for expensive operations. Profile
before porting further kernels to C++. No evidence supports a parity percentage.
Report measured capabilities, validation gaps and approximations.

Use matching skills and independent agents for clearly separable engineering
tasks when available. Check relevant GitHub examples, document provenance
and keep third-party code and its permissive licence under thirdparty.
Keep private customer designs, measurements, screenshots and local settings
out of Git. Do not publish or push without an explicit request.

Save progress automatically at working milestones, including before a
handoff. Follow .claude/skills/verify-app/SKILL.md and
.claude/skills/save-milestone/SKILL.md. For Studio, run tools/studio_check.py
as described in PROGRESS.md. Record pending work and failed checks accurately.
Update the handoff, review the diff, commit locally and create a checkpoint ZIP.
If tools require approval use their normal approval flow. Chat history and
permissions from a prior session cannot be assumed.
