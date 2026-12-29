# `lab/insert/` — Mid-Transfer LIBERO Drawing Insertion

Embeds 3D surface drawing mid-transfer inside existing `LIBERO-Object` cream-cheese pick-and-place demonstrations by mounting an orthogonal fixed-pen arm and pausing/resuming the untouched original OSC command stream with zero state reset.

- `source.py`, `native_env.py`: Pinned HDF5 verification and isolated Python 3.10 LIBERO worker interface (`../id/libero_env.py`).
- `trial.py`, `insert.py`, `augment.py`, `libero9.py`: Pause/hover/draw controls, face/edge grasp checks, and cross-layout execution (same 9-stroke generated cat across bottle and cream-cheese package).
- `render.py`: Replay renderer using `FFMPEG` env var or `ffmpeg` on `PATH`.
- `run.ps1`: Launcher respecting `$env:BURGER_PYTHON` (default `python`).

Key finding: in *Demo 09*, completing a heart (0.317 N peak) still ended in a drop 0.296 s after resuming transport, identically reproduced by equal-duration pen-parked pause and hover controls (0.332 s). See [`../../docs/experiments_and_diagnostics.md`](../../docs/experiments_and_diagnostics.md).
