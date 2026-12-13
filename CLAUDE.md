# ThermalSim

Python thermal simulation tool modelled on Ansys Icepak, focused on chip
packaging and small boards. Read `PROGRESS.md` ("Start here next session")
before starting work, and `README.md` for what the app can and cannot do.

## Rules from the owner

- Extend the tool; do not change its structure or objective. New features are
  self-contained modules that follow existing patterns (like `idf.py`), with
  minimal changes to existing files.
- Third-party code goes in `src/thermalsim/thirdparty/` with its licence. Copy
  only permissively licensed code.
- Save progressively: after each working milestone, use the `save-milestone`
  skill before starting the next. Use other matching skills too.
- Keep the UI plain and guided. Say clearly where Icepak, Granta or SolidWorks
  parity is not reached.
- This repository is public: do not commit personal data or private boards,
  CAD models or measurements.
