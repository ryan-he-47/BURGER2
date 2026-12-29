# `lab/dual/` — Dual-Panda Kinematics and Physics Core

Implements the dual Franka Panda simulation dynamics, contact/ink tracking, object-local trajectory mapping, and force-feedback servo shared across the bimanual stations.

- `physics.py`: 500 Hz MuJoCo stepping with interruptible 50 ms command ramps (used by the overload guard in `lab/cartesian/`).
- `tasks.py`, `view.py`, `movie.py`: Object-local curve mapping (`R p + t`, `R n`), rendering, and FFmpeg video utilities (`ffmpeg` resolved via `FFMPEG` env var or `PATH`).
- `run.ps1`: Launcher respecting `$env:BURGER_PYTHON` (default `python`).
