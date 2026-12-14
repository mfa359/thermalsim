# ThermalSim developer handoff

Start every session by reading PROGRESS.md, README.md and CLAUDE.md, then run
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
