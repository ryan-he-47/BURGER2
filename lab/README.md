# `lab/` — Simulation, Curation, Insertion, and Reachability Modules

| Directory | Role | Guide |
| --- | --- | --- |
| `layout/` | 36 mm patch placement & 108-trial spatial layout checks | [`../docs/experiments_and_diagnostics.md`](../docs/experiments_and_diagnostics.md) |
| `dual/` | Dual-Panda kinematics, surface teacher, and 500 Hz physics stepping | [`dual/README.md`](dual/README.md) |
| `scale/` | Same-side station, tilt-bounded roll segmentation, and primary panel | [`scale/README.md`](scale/README.md) |
| `labels/` | Structured English instruction lexicon & counterfactual slot checks | [`labels/README.md`](labels/README.md) |
| `cose9/` | Frozen 21.8M CoSE-style sketch adapter, calibration, and missed-lift detection | [`cose9/README.md`](cose9/README.md) |
| `insert/` | LIBERO-Object mid-transfer drawing insertion pipeline | [`insert/README.md`](insert/README.md) |
| `rua/` | Surface-chart bimanual agent station & `impratio` sensitivity sweeps | [`rua/README.md`](rua/README.md) |
| `cartesian/` | World-space XYZ pen control & 500 Hz overload recovery | [`cartesian/README.md`](cartesian/README.md) |
| `apple/` | Free-apple autonomous grasp, in-air drawing & return | [`apple/README.md`](apple/README.md) |
| `id/` | Minimal LIBERO worker (`libero_env.py`) required by `insert/native_env.py` | [`insert/README.md`](insert/README.md) |

PowerShell launchers (`*/run.ps1`) read `$env:BURGER_PYTHON` (defaulting to `python`).
