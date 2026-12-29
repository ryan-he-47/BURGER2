# `lab/scale/` — Same-Side Station and Roll Segmentation

Builds the same-side dual-Panda station (0.8 m base spacing), intersects feasible holder-roll intervals along long strokes under a 42° pen-tilt cap, and coordinates the 32-task primary panel and LeRobot v3 export checks.

- `station.py`: Same-side dual-Panda scene definition and controls.
- `teacher.py`, `between.py`: Feedback controller and tilt-bounded stroke segmentation (`105.27° → 40.07°` peak tilt on the 120 mm cylindrical arc, `0.064 mm` max seam gap).
- `registry.py`, `assemble.py`: Task registry and panel assembly linking structured English instructions, object scans, and execution records.
- `run.ps1`: Launcher respecting `$env:BURGER_PYTHON` (default `python`).
