# Free-apple drawing with two arms

Explorer (`../../output/rua_apple/index.html`) · [Results](REPORT.md) · [Camera comparison](../../output/rua_apple/camera-strip.png) · [First-attempt rules](PROTOCOL.md) · [Separate follow-up](RESUME.md)

The right arm starts clear of the fruit. The agent supplies a gripper-centre target in world millimetres, gap and speed on every `hand` call. The left `move` interface takes 3D pen waypoints. The gripper and pen are both position controlled. The geometry and mass at startup belong to the evaluator. Open `evidence/<id>/prompt.txt` and `schema.json` in the release to see the available tools and calibration. The original four photographs at each step are named by call number. The station uses a simulated RGB camera.

## Recheck the recorded experiment

The portable zip (`../../output/BURGER2-Astra-Apple.zip`) needs no credentials or running server. Extract it, open `index.html` and run `python apple_verify.py` with NumPy. Keep assertions enabled. The interactive viewer shows a downsampled time history. The archived `sensors.npz` is at 500 Hz. Use the half-open interval from `begin_step` to `end_step` in `calls.json` to index the samples for an action. `trace.npz` stores the joint targets and actual durations. `ink.npz` records wet sample indices, contact coordinates and corresponding positions on the rendered scan.

In the full BURGER2 checkout, use PowerShell from the workspace root. The following commands replay past calls without contacting a model. They use the same Python setup as `run.ps1`.

```powershell
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONPATH='lab/apple;lab/cartesian;lab/rua;lab/dual;pilot;lab/layout;lab/scale;lab/labels;tmp/zero/ura;pilot/zero;tmp/lr_av15;tmp/lr_deps'
$python='python'
& $python -B lab/apple/apple_lock.py
& $python -B lab/apple/apple_audit.py smile worm eight smile_resume --verify-only
& $python -B output/rua_apple/apple_verify.py
```

To regenerate the derived records, omit `--verify-only`. Then run `apple_film.py smile worm eight smile_resume`, `apple_publish.py`, `node lab/apple/check.cjs` and `apple_pack.py` in that order. Python scripts are in this folder. The Chrome check uses a local Playwright installation. It accepts the extracted root folder as an optional argument. The pack builder verifies the original contract, decodes the films and checks their timing before writing the archive. Regenerate the package after changing a published file to refresh the checksums.

## Boundaries and provenance

- `apple_station.py`, `apple_view.py` and `apple_spec.py` define the station, camera renderer and task interface. `apple_checks.py` contains engineering controls that did not use the model.
- `run.ps1` and `apple_agent.py` launch a live signed-in client. They require an unused trial directory. Baseline folders under `tmp/rua_apple/live_*` contain the recorded first attempts. Keep new experiments in a fresh run namespace and save their own protocol. The existing score exporter expects one started attempt per task.
- `apple_resume.py` and `resume.ps1` cover the post hoc continuation. `resume_smile_1` repeats the first 3 calls, then adds 22 more. Each published record is self-contained. Exclude the repeated prefix for aggregate counts. The supplementary result is separate from the three primary attempts.
- `output/rua_apple/episodes` contains the full simulator replay layers used by the films. The smaller `evidence` folder retains the action trace, measured signals, camera files, client metadata and evaluator results. The downloadable kit excludes working caches and local account configuration.
