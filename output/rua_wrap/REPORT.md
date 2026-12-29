# Can a language agent plan a drawing around a held bottle?

> **Repository note:** Interactive HTML viewers, MP4 replays, and full-rate binary archives (`evidence/`, `episodes/`, `audit/`) are omitted from this public Git repository to keep it lightweight. Summary tables, CSV/JSON scores, and PNG figures are preserved here directly.

**BURGER2 · 28 December 2026 · Simulation study**

Watch and inspect the trials (`index.html`) · [Measured ink](contact-sheet.png) · [All scores](runs.csv) · [Protocol](PROTOCOL.md)

GPT-6.3 Astra planned six drawings from text and two more from the colour of a signal revealed after pickup. All eight covered the requested span and returned the bottle to its stand. Only the infinity sign and the mountain scene passed every physical check in the original simulation. Replaying the same high-level plans with a single simulator setting changed the pass count from zero to six out of eight. A controller that knows the moving object pose can keep the drawing legible even as the bottle turns inside the grasp.

![Ink from the independent simulations, shown in bottle coordinates](contact-sheet.png)

## Six language instructions

Each session started from a blank bottle with no reference sketch. Astra supplied absolute holder rolls and pen-down polylines. The directions in the fish and train prompts were reversed in separate sessions with identical starting views. All six returned the bottle to the stand. There was one sample per instruction.

| Instruction | Measured ink, mm | Segments | Turns | Robot s | Peak N | Shift mm | Rotation ° | Failed checks |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Infinity (`films/eight.mp4`) | 112.10 × 34.02 | 4 | 2 | 50.25 | 0.989 | 2.25 | 2.52 | None |
| Three peaks (`films/peaks.mp4`) | 112.07 × 33.86 | 9 | 2 | 65.00 | 1.401 | 2.68 | 3.05 | None |
| Fish right (`films/fish_right.mp4`) | 112.02 × 34.09 | 10 | 2 | 72.95 | 1.303 | 3.15 | 3.54 | Drift |
| Fish left (`films/fish_left.mp4`) | 112.23 × 34.13 | 14 | 3 | 87.25 | 1.535 | 3.35 | 3.76 | Drift |
| Train left (`films/train_left.mp4`) | 111.54 × 34.38 | 20 | 3 | 128.65 | 1.587 | 5.93 | 6.58 | Drift |
| Train right (`films/train_right.mp4`) | 112.01 × 34.01 | 24 | 3 | 141.35 | 1.859 | 6.17 | 6.88 | Drift, force |

The target was 112 × 34 mm, with ±4 mm on each extent and a 2.5 mm limit on the centre offset. The largest recorded offset was 0.752 mm. Width measures the bounding span in nominal arc length. A thin line can span 112 mm while covering little surface area.

The visible features agree with the instructions on inspection. The fish eyes and tails switch ends. Both trains have a smokestack, a cab, a coupled car with four windows and five separate wheels. The landscape contains three connected peaks, a higher central summit, a sun on the left and a fir on the right. These observations come from inspecting the unwrapped contact maps. They are qualitative and were made with the prompts visible. No blind raters or recognition model were used.

### A path that needs two arms on this rig

For the infinity sign, Astra drew the two centre diagonals at 0°, then closed the outer arcs at −65° and +65°. The four joins were separated by about 0.02–0.05 mm in the simulated contacts. They occur between nonconsecutive strokes as well as successive ones. The audit therefore compares all coincident planned endpoints, including closures. It preserves the existing successive-restart test separately.

The band has nominal radius 33 mm. At a single fixed roll, a 42° tilt limit admits at most 2 × 33 × 42π/180 = 48.38 mm of arc. A centred 112 mm design would need 97.23° of tilt at its edges with the bottle fixed. Even the best-positioned 48.38 mm strip contains only 43.7% of the infinity path by chart length. Across the six designs this upper bound ranges from 43.7% to 57.6%. It is an optimistic bound for this radial tool rule, independent of arm reach. A different tool or allowable tilt could change it.

## What the two controls isolate

**Automatic roll.** Re-execute the exact accepted paths in the same order with the existing per-stroke planner. It chooses rolls independently and can split strokes at the tilt limit. The model had already segmented these six paths sufficiently. Across the six manual runs the holder changed target roll **15 times** between pen-down segments. The automatic planner changed it **64 times**. Total commanded travel including the first turn and return to neutral was 1,622° versus 2,123°. Simulated durations were 545.45 s and 544.40 s respectively. Grouping strokes reduced the number of turns without saving time here. Pen travel and settling also occupy the pen-up intervals. All six pass/fail outcomes stayed the same. This control inherits the agent's choices of geometry and pen lifts. It cannot tell us what a fresh agent would draw if relieved of roll planning.

**Parked pen.** Replay the complete support-arm and gripper commands at the same times, replacing the first seven joint targets with the pen arm's initial posture. This removes the pen trajectory and contact while retaining the time spent holding the object. Both train controls still crossed 3 mm. The left train's first drift failure occurred at 68.55 s during drawing and at 114.91 s with the pen parked. Its peak shift fell from 5.93 to 3.60 mm. The right train fell from 6.17 to 3.65 mm. Long holding times under this simulated grip already pose a problem. Comparing these two runs cannot isolate the cause of simulated creep or predict real hardware slip.

**Where drift was measured.** The inherited gate tracks displacement of the bottle chart origin in the gripper frame after clamping, through the last instant before opening. Rotation moves this off-centre point. On the right-facing fish the first violation occurred while lowering, after drawing had ended. At peak shift the origin had moved 3.15 mm, the modelled centre of mass 2.33 mm, and the nominal grasp point 0.15 mm. The nominal point is a geometric reference. Measuring local contact slip would require a separate estimate at the pads. The original 3 mm / 4° rule is unchanged. Time-resolved example (`evidence/manual_fish_right/drift.json`)

**Force.** The right train exceeded 1.60 N for 42 ms in total, reaching 1.859 N. Automatic roll also exceeded the limit at 1.700 N. The emergency stop is separate and triggers above 2.50 N. All force readings come from simulated normal contacts.

## Visual instruction pair

The two extra sessions received byte-identical prompts, tool schemas and starting images. The colour of the simulated stand changed when the measured bottle centre rose by more than 50 mm. After pickup only the camera pixels differed in the tool response. The colour was absent from the numeric observations. Both agents named the displayed colour and drew in the requested direction. This pair provides a qualitative check of a visual decision after pickup. It cannot establish how much visual feedback the agent used during tracing.

![Starting frames, post-pickup scene frames and measured drawings](signal-pair.png)

| Signal and task | Observed direction | Ink, mm | Robot s | Peak N | Shift mm | Rotation ° | Failed checks |
|---|---|---|---:|---:|---:|---:|---|
| Green, swim right (`films/cue_01.mp4`) | Right | 112.12 × 33.85 | 72.15 | 1.359 | 3.23 | 3.63 | Drift |
| Red, swim left (`films/cue_02.mp4`) | Left | 112.55 × 33.91 | 66.90 | 1.623 | 3.03 | 3.41 | Drift, force |

Both additional drawings passed the independent size and centring check. Across the entire batch, eight sessions finished and two passed all inherited physical checks. Counts describe these specific prompts and this single simulation setup.

The red-light case was the only one of the eight that changed its physical verdict under automatic roll. Keeping the same eight pen paths, the controller made seven inter-segment turns instead of two. Peak force fell to 1.454 N and peak shift to 2.81 mm. Robot time changed by just 0.05 s. This single comparison suggests testing a policy that trades extra turns for more favourable contact angles.

## Why a good picture can fail

In all four fish trials, drift first crossed the limit **while lowering the bottle**, after the last pen stroke. The two train trials first crossed it during drawing. This distinction narrows the diagnosis. The fish traces point to the return motion and the choice of reference point. The longer train runs also expose a limitation of the simulated grasp over time. The red-light fish separately spent 10 ms above the pen-force limit.

![Shift relative to the gripper in eight simulated runs and their parked-pen controls](grip-motion.png)

### A change in contact simulation changed the verdict

Seeing drift with the pen parked prompted a post-hoc sensitivity test. MuJoCo's `impratio` adjusts the relative impedance of the friction and normal constraints in the elliptic cone model. A larger value can reduce slow slip even when friction coefficients are unchanged. [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#option-impratio)

The original station uses 200. We halved and doubled that setting. All 24 runs retained the exact same high-level tool arguments, holder commands, execution times, object properties and scoring thresholds for each drawing. The pen servo recomputed its motion from the new simulated state. The model received no new observations and made no further decisions.

| Setting | Layout passed | All physical checks passed | Drift failures | Force failures | Median peak shift |
|---|---:|---:|---:|---:|---:|
| 100 | 8/8 | 0/8 | 8 | 2 | 5.60 mm |
| **200 · original** | **8/8** | **2/8** | **6** | **2** | **3.19 mm** |
| 400 | 8/8 | 6/8 | 2 | 1 | 1.68 mm |

Failure counts can overlap. At 100, the left train also failed the contact continuity check. At 400, only the two trains still failed. The red-light fish cleared the 1.60 N limit by less than 0.001 N at that setting. All 24 runs returned the bottle successfully, and all covered at least 99.8% of their own planned paths within 0.75 mm.

The setting applies to contact throughout the simulation. These replays cannot assign the entire change to the gripper, establish which value best matches a real bottle or measure how Astra would adapt to different observations. **The original result remains 2/8.** The other values show how much a binary score can change with identical agent decisions. Each replay at 200 reproduced the original joint commands, positions and forces exactly. Solver results (`audit/solver.csv`)

## How much work did Astra do?

The CLI requested `gpt-6.3-astra` through a signed-in ChatGPT account using Codex CLI 0.179.0 and Uni-Robot-Agent 0.2.0. Each ephemeral client received an English instruction, the coordinate conventions, a 39° nominal tilt limit per vertex, a roll range of ±87° and a tool budget. The client could see three RGB views after each call and read force, actual roll, ink bounds, last contact and time remaining. It received no reference image, example strokes or full unwrapped drawing. The four tools were observe, pick up, paint and finish. Example prompt (`evidence/manual_train_left/prompt.txt`) · Tool log (`evidence/manual_train_left/calls.json`)

Astra chose all vertices, stroke order, lifts, groups of strokes and absolute holder rolls. Reorientation was limited to pen-up transfers. The model could look ahead across its own design. The controller checked each request and had no semantic target to trace. Rejected calls consumed budget without advancing physics. Time paused between calls. No physical state or ink was reset. The limits were 145 simulated seconds, 20 tool calls, 15 paint calls, 28 pen-down segments and 400 accepted input points.

Both arms are Franka Pandas on the same side of the table with 0.8 m between their bases. A right gripper closes at a calibrated location 40 mm along the bottle axis. A spring-loaded pen is mounted on the left arm. This is one rigid Google Scanned Objects bottle with a nominal 90 g mass. Ray intersections locate points on the scanned surface. The nib collides with a convex proxy. The object moves under contact forces. It is free to slip in the grasp.

The controller uses a known surface map, measured object pose, inverse kinematics, a radial pen orientation and a 0.85 N force target. It issues 15 joint and gripper targets at 20 Hz. MuJoCo 3.12.0 integrates at 500 Hz. At 0.15 N a touch leaves an object-local stamp. The videos show only earlier contacts, rendered from stored states. No brush dynamics, fluid transport or physical robot was involved.

## Reading the scores

- **Path tracking** measures how faithfully the robot followed the model's own plan. The surface path is sampled densely and weighted by 3D length. At least 95% must be within 0.75 mm of a mark. At most 5% of deduplicated marks may be farther than that from the plan. These tests cannot tell which way a fish faces.
- **Physical checks** also cover pickup, finger load, grip drift, return and release, joint limits, surface offset, gaps, stray marks, peak force, pose alignment, measured tilt, and restarts. The peak tilt limit is 42°, with 3° reserved during planning. The grip rule fails above 3 mm translation or 4° rotation. Equality at a limit passes. The size and centring test is independent.
- **Turns** count changes of commanded roll between successive pen-down segments. Initial positioning and the final return to neutral enter total travel only. Small measured motion while holding a commanded angle can occur. Marks during a commanded turn are checked separately.
- **Evidence** includes each client's own statement. It may miss failures detected offline. The client metadata preserves the requested model and reported item types. The CLI retried connections during startup. One earlier sandbox launch ended before reaching any tool and is excluded from the eight started trials. No drawing was replaced on the basis of its result.

## What this supports

These examples show that a language agent given an explicit surface chart can choose recognisable geometry, partition the drawing and schedule holder rolls. The setup does not test direct prediction of joints from pixels, autonomous grasp discovery, transfer across objects or a trained vision-language-action policy. The agent can rely on a privileged low-level servo throughout. The single-run results do not estimate a success probability.

Before using a physical pass rate to rank agents, calibrate a held-bottle test against measured drift under known loads. Vary the grasp offset with equal hold times and record motion at both finger pads. Separately, randomise the signal order and swap the colour mapping across repeated sessions to test whether the visual decision generalises.

## Reproduction

The full workspace contains the original 500 Hz trajectories and the model-facing observations. Each agent and automatic-roll run was replayed from the initial state and recorded 20 Hz commands. All 15 time-series hashes, final joint positions and velocities, and collision reports must agree with the live run. The 120 mm historical teacher trajectory also reproduces all 1,311 action commands, joint positions and forces when executed through the new incremental interface. Regression checks (`audit/regression.json`)

The portable pack contains the explorer, videos, original camera PNGs, tool records, per-run metrics, submitted paths, measured ink, commands, initial states, and hashes. Open `index.html` offline after extraction. With Python and NumPy, run `python check_data.py` from the extracted folder to verify the files and recompute the main geometry and consistency checks. Replaying MuJoCo requires the workspace simulator and third-party assets. No model call is needed for verification.

- [CSV table](runs.csv) and [JSON table](runs.json) contain one row per agent run and automatic-roll control. Columns beginning with `parked_` describe the pen-parked diagnostic for that agent run.
- Within each evidence directory, `trace.npz` contains initial and final states and the 15-dimensional joint targets. `target.npz` stores the agent's accepted path vertices in metres with stroke offsets. `ink.npz` stores measured UV, reprojected surface locations and integer physics steps. `calls.json` uses millimetres and degrees. `drift.json` contains the stage breakdown.
- `grip.npz` spans the half-open interval from `first_step` to `stop_step` at 500 Hz. Shift is measured at the chart origin. The centre of mass and nominal grip centre are tracked separately. The explorer uses 50 ms block maxima for display and full-rate samples for threshold times. `solver_100.npz` and `solver_400.npz` contain the alternative joint actions and normal forces for each frozen agent plan.
- [Visual notes](annotations.json) describe the inspected ink. Pair checks (`audit/comparisons.json`) compare the scene evidence. The main project snapshot predates this addendum.
