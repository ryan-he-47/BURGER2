# Direct world-space pen control

Use the [study report](../../output/rua_xyz/REPORT.md) for results and the offline explorer (`../../output/rua_xyz/index.html`) for call-level observations. [PROTOCOL.md](PROTOCOL.md) states the rules used for the new trials. The [surface chart study](../rua/README.md) remains a separate experiment.

## Data path

1. `xyz_spec.py` defines the English task, the world frame and the budgets. `xyz_lock.py` stores a local pre-run record of the exact prompt texts and intervention code. The record helps detect edits in this workspace. It is not an external registration.
2. `xyz_agent.py` exposes six Uni-Robot-Agent tools in one environment per client. The client in `pilot/zero/astra.py` uses an ephemeral Codex run with an empty working directory and no shell or search tools. The model chooses every submitted pen waypoint and each drawing-time holder turn. The grasp, pivot mechanics and return are calibrated skills.
3. `xyz_station.py` plans the requested unloaded nib trajectory. It interpolates world coordinates, checks the joint path and applies incremental joint targets. The pen arm never calls the bottle's surface map. `lab/dual/physics.py` can now truncate a 50 ms ramp at any 2 ms step. Motor lag, the spring and the bottle continue to evolve during a safety withdrawal. There is no state reset when the agent continues.
4. `xyz_images.py` draws observed ink after physical contact for the three camera views. The model receives no unwrapped chart. `xyz_checks.py` exercises overload, relief, cancellation, explicit restart, force-log recall and rejection in the same toolkit without an inference request. `xyz_reference.py` uses a known scan, pose and prior path for an independent feasibility check. Both fixtures are excluded from trial scores.
5. `xyz_audit.py` starts a fresh simulation using the logged start state, joint targets and their actual durations. It checks every saved live-array digest, the final state and collision log. It also reconstructs the call intervals, overload response, ink bursts, geometry and distance to the next contact on the moving bottle. `xyz_film.py` renders silent films from that replay.
6. `xyz_publish.py` exports the data, same-scale ink comparisons and local viewer. `xyz_observations.py` adds exploratory measurements of the feedback volume, geometry visible in telemetry, tilt commands and endpoint distances. `xyz_recovery.py` locates the first subsequent burst and measures its direction where both adjacent traces are long enough. `xyz_kinematics.py` checks the joint commands against the submitted pen poses with the spring unloaded.
7. `verify.py` checks the portable evidence with NumPy. `check.cjs` runs the offline UI at desktop and phone widths. `xyz_pack.py` checks video and package integrity.

## Reading one trial

Open `output/rua_xyz/index.html`, choose a task and select an action. The images were rendered after the selected call. The film, chart and all per-sample signals were made available only for offline analysis. The pen trajectory in `calls.json` includes the full requested suffix even when part of it was cancelled. To recover executed joint targets and durations use `trace.npz`.

| File in `evidence/<task>/` | Contents |
|---|---|
| `prompt.txt` and `schema.json` | Instructions and tool definitions seen by the agent |
| `calls.json` and `obs_*.png` | Submitted arguments, observations, errors and three views per non-recall call |
| `params.json` and `client.json` | Task condition, requested model, client status and final statement. The signal and task ID are experiment metadata. |
| `trace.npz` | Initial positions, 15 joint targets per command, actual sample counts, call index, phase, waypoint, intended endpoint and final state. Commands are 50 ms ramps unless interrupted. |
| `sensors.npz` | Normal force and finger loads in N, tip position and compression in m, pen axis and a 0.002 s time step |
| `ink.npz` | Zero-based indices of force samples at or above 0.15 N, raw object-frame contact positions, rendered points, surface normals and unwrapped coordinates in m |
| `entry.json` and `state.json` | Offline measurements, overload events, simulator parameters, hashes and replay verdict |

Calls and waypoints are numbered from 1. The half-open interval `[begin_step, end_step)` indexes the 500 Hz samples. The first physics sample corresponds to `t=0`, before the first integration. The agent sees normal force in N, not stress in pascals. `F5.N` stores [mean, maximum] per 100 samples. Zero-pad to the left by `offset` and to the right up to `bins`. The final bin may be partial. The separate interruption record includes the first threshold crossing and the subsequent peak. A `force_log` recall advances zero steps.

## Verification without new inference

Run `python output/rua_xyz/verify.py` with NumPy installed, or `python verify.py` from the extracted review pack. No model account or simulator is needed for that check. For full physics replay in this workspace use PowerShell from the repository root.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONPATH='lab/cartesian;lab/rua;lab/dual;pilot;lab/layout;lab/scale;lab/labels;tmp/zero/ura;pilot/zero;tmp/lr_av15;tmp/lr_deps'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$python='python'
$cases='eight','fish_right','train_left','peaks','fish_left','train_right','cue_01','cue_02'
& $python -B lab/cartesian/xyz_lock.py
& $python -B lab/cartesian/xyz_audit.py @cases --verify-only
```

The raw trial folders under `tmp/rua_xyz/` are the original evidence for full replay. Keep them together with the MuJoCo version and assets used for this run. `output/rua_xyz/episodes/` contains the larger per-step export. The viewer and portable evidence can be rebuilt with the same variables.

```powershell
& $python -B lab/cartesian/xyz_audit.py @cases
& $python -B lab/cartesian/xyz_film.py @cases
& $python -B lab/cartesian/xyz_publish.py
& $python -B lab/cartesian/xyz_observations.py
& $python -B lab/cartesian/xyz_recovery.py
& $python -B lab/cartesian/xyz_kinematics.py
& 'node' lab/cartesian/check.cjs
& $python -B lab/cartesian/xyz_pack.py --videos
& $python -B lab/cartesian/xyz_pack.py
```

`run.ps1` starts new subscription-backed inference. It is unnecessary for verification. Each trial uses an exclusive output directory. The audit refuses to choose between multiple attempts that reached the tools. Keep replications in a separate study directory with a new manifest.
