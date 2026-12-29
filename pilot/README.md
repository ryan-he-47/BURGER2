# `pilot/` — Core Rig, Scan Screening, and Export

Contains the single-arm MuJoCo drawing prototype, third-party scan downloader/checker, geometry metrics, and LeRobot v3 export utilities.

- `fetch_scans.py` / `check_scans.py`: Download and validate the 7 rigid 3D object scans listed in `../assets/scans/manifest.json` (GSO, YCB, OmniObject3D).
- `scan_rig.py`, `scans.py`, `scan_run.py`, `scan_compare.py`, `scan_metrics.py`: Rigid scan screening and the 12-run geometry ablation (`70.2% → 83.9% → 93.9%` coverage at 0.30 mm).
- `record.py`, `replay.py`, `robot.py`, `camera.py`, `lerobot_export.py`: Core simulation execution, replay verification, rendering, and LeRobot v3 export.
- `grip_screen.py`, `texture_screen.py`, `metrics.py`, `observations.py`, `task_pairs.json`: Opening-width/texture screening and pilot metrics.
- `third_party/panda/`: Bundled Franka Emika Panda MJCF and collision meshes from MuJoCo Menagerie (Apache-2.0; see `LICENSE` and `sources.json`).
- `zero/`: Minimal tool-use harness adapters (`astra.py`, `arena.py`) imported by `lab/rua/`, `lab/cartesian/`, and `lab/apple/`.

See [`../docs/reproduction.md`](../docs/reproduction.md) for dependencies and commands.
