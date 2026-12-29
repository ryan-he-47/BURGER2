# Bimanual surface drawing with GPT-6.3 Astra

Read [the addendum](../../output/rua_wrap/REPORT.md) or open the offline explorer (`../../output/rua_wrap/index.html`). [PROTOCOL.md](PROTOCOL.md) distinguishes the six primary instructions from the two later signal trials. All task data and prompts are in English.

## Local reproduction

Run from the BURGER2 workspace. The simulation uses the existing same-side station, Panda meshes, Google Scanned Objects bottle, spring nib, MuJoCo environment and Uni-Robot-Agent checkout. This is an extension of the local research tree. The small public-facing viewing pack omits the simulator and third-party assets.

The following commands require no model calls. The first works in an extracted pack with Python and NumPy. The others assume this machine's research environment.

```powershell
& 'python' -B output/rua_wrap/check_data.py
$env:PYTHONPATH='lab/rua;lab/dual;pilot;lab/layout;lab/scale;lab/labels;tmp/zero/ura;pilot/zero;tmp/lr_av15;tmp/lr_deps'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$python='python'
$cases='eight','fish_right','train_left','peaks','fish_left','train_right','cue_01','cue_02'
& $python -B lab/rua/evaluate.py @cases --verify-only
```

For each trial `evaluate.py` starts the original dynamics from the logged initial positions and 15-dimensional joint commands. It compares 15 live arrays, final positions, final velocities and collision records. It also checks the tool-to-action mapping and returns the existing physical scores. `--verify-only` skips saving the episode layers. The paired mode reuses recorded roll controls when present. `test_live.py` exercises atomic rejection and compares the historical 120 mm teacher path to a multi-call run.

## File map

- `experiment.py` fixes budgets, English task text, signal colours and the manifest order. `runagent.py` binds the four tools. `run.ps1` uses the existing signed-in client from `pilot/zero/astra.py`. The only change to that client is a configurable timeout with its previous default.
- `station_live.py` preserves the live simulation between calls. A candidate extends a schedule on a planning copy. Assertions check the already executed prefix before advancing. No force or collision outcome is previewed. `cameras.py` renders current measured poses and previous contacts in a separate scene.
- `evaluate.py` runs the matched automatic roll control and the single-roll geometric bound. `diagnose.py` parks the pen arm while retaining the same holder commands. It writes each `drift.json` and full-rate `grip.npz`. `stability.py` and `charts.js` display these signals.
- `sensitivity.py` fixes Astra's tool decisions and reruns the low-level controller at 100, 200 and 400 for the MuJoCo elliptic contact impedance ratio. These are post-hoc controls, with all three outcomes reported. See simulation results (`../../output/rua_wrap/audit/solver.csv`). The program verifies the baseline against the original live run and performs action-only replay at every setting.
- `tmp/rua_wrap/` contains the raw sessions. `output/rua_wrap/episodes/` contains the large replay layers, including `dynamics.npz` and `poses.npz`. `output/rua_wrap/evidence/` holds the transportable subset. `manual` means model-selected roll. No human operator selected the strokes.
- `film.py` renders from verified physics logs. `sheet.py` plots measured ink. `publish.py` builds the tables and viewer bundle. `check.cjs` opens the viewer in offline Chrome at two widths. `pack.py --videos` decodes the videos, then `pack.py` checks files and produces a separate ZIP. `check_data.py` audits the ZIP's contents offline.

To rebuild the exported data from existing logs, use the commands below after setting the variables above. Keep the hand-reviewed `annotations.json` and `REPORT.md` aligned with the same session IDs.

```powershell
& $python -B lab/rua/evaluate.py @cases
& $python -B lab/rua/diagnose.py @cases
& $python -B lab/rua/sensitivity.py --jobs 4
& $python -B lab/rua/film.py @cases
& $python -B lab/rua/publish.py
& $python -B lab/rua/reader.py
& 'node' lab/rua/check.cjs
& $python -B lab/rua/pack.py --videos
& $python -B lab/rua/pack.py
```

## Starting new model sessions

`.\lab\rua\run.ps1 eight` launches a live subscription trial in a clean workspace with these assets. This consumes ChatGPT usage. There is no API fallback. The driver refuses to overwrite a run directory. Use a separate copy or change `CACHE` and `DEST` together before any new sample. The scorer rejects multiple started attempts for the same condition. A new model response will generally differ. The release's logged joint commands define the reproducible physics experiment.
