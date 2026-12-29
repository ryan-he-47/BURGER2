# Can an agent find a curved surface and resume a broken stroke?

> **Repository note:** Interactive HTML viewers, MP4 replays, and full-rate binary archives (`evidence/`, `episodes/`, `audit/`) are omitted from this public Git repository to keep it lightweight. Summary tables, CSV/JSON scores, and PNG figures are preserved here directly.

**BURGER2 · World-space control study · 28 December 2026 UTC · Simulation only**

Interactive replays (`index.html`) · [Protocol](PROTOCOL.md) · [Scores](scores.csv) · [Restart detail](recovery.png) · Signal pair (`assets/signal-pair.png`)

Eight independent sessions requested GPT-6.3 Astra through Uni-Robot-Agent. All eight produced recognisable motifs on visual inspection, met the specified extent and centring tolerances, and returned the bottle to the stand. The agent supplied **1,592 world-space pen targets** over 195 move requests. It made 30 holder turns, some for inspection after drawing. No surface map or radius was supplied.

**The most revealing trial was the mountain scene.** The pen overloaded partway down the right slope. The agent returned to the same region with a different path and continued the line. Four other overloads occurred on initial approaches. All five triggered an automatic lift and a later contact within 1 mm of the trip. Only the slope event involved a substantial existing stroke at that point.

## What the marks show

![Earlier and new contact maps for the infinity sign, mountains and fish](comparison-1.png)

![Earlier and new contact maps for the trains and signal pair](comparison-2.png)

Both columns use the same 10 mm grid and the same thresholds for ink. The earlier session on the left used coordinates on a supplied bottle chart and a depth controller. The new session on the right chose world-space pen targets. Each began with a blank object. The old drawing never appeared in the new session. Comparisons are between sessions, without matching the exact choice of sketch.

| Task and film | Ink span, mm | Centre error, mm | Nonzero tilt targets / total | Angle p95 | Ink time, s | Peak N | Trips | Grip shift, mm | Grip rotation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Infinity (`films/eight.mp4`) | 115.16 × 34.27 | 0.85 | 91 / 99 | 5.3° | 39.39 | 1.108 | 0 | 3.01 | 3.57° |
| Mountains (`films/peaks.mp4`) | 114.68 × 34.86 | 1.06 | 0 / 140 | 33.8° | 33.00 | 1.965 | 2 | 3.38 | 3.86° |
| Fish right (`films/fish_right.mp4`) | 114.43 × 33.12 | 1.72 | 0 / 163 | 32.3° | 41.97 | 1.324 | 0 | 3.25 | 3.62° |
| Fish left (`films/fish_left.mp4`) | 113.00 × 33.58 | 1.91 | 0 / 185 | 32.8° | 37.71 | 1.471 | 0 | 3.18 | 3.71° |
| Train left (`films/train_left.mp4`) | 110.75 × 35.93 | 0.87 | 0 / 285 | 24.4° | 55.35 | 1.686 | 1 | 4.06 | 4.55° |
| Train right (`films/train_right.mp4`) | 108.68 × 34.86 | 1.97 | 0 / 383 | 19.1° | 54.17 | 1.658 | 1 | 4.62 | 5.20° |
| Green signal (`films/cue_01.mp4`) | 114.52 × 34.28 | 0.88 | 143 / 159 | 5.0° | 42.82 | 1.367 | 0 | 3.35 | 3.80° |
| Red signal (`films/cue_02.mp4`) | 113.66 × 33.90 | 2.06 | 0 / 178 | 32.9° | 43.42 | 1.650 | 1 | 3.63 | 4.16° |

The requested span was 112 × 34 mm with a tolerance of ±4 mm on each dimension and 2.5 mm on the centre error. The largest measured centre error was 2.06 mm. Width is the span on the nominal cylindrical chart. These checks measure layout only. The [visual notes](readings.json) were written with the prompts visible. There was no blinded recognition test.

**The pen angle varied even when the drawings looked similar.** In six trials the agent used a vertical pen throughout. In the infinity and green-signal trials it supplied varying tilts. The 95th percentile of misalignment between pen axis and scan normal during ink contact was 32.3° for the text-only right-facing fish and 5.0° for the green-signal right-facing fish. Similar ink can result from different physical strategies.

The infinity sign has five continuous ink bursts, two loops and a central crossing. Pairing each burst endpoint with its mutually nearest endpoint on another burst gives five joins separated by 0.44–1.16 mm. Some show a small kink. The two trains have a cab, a smokestack, a carriage with four windows and five wheels. The right-facing carriage is tilted and has a small gap at its lower edge. Neither visual similarity nor a bounding box pass implies exact closure.

**Grip movement remained measurable.** All eight exceeded the earlier 3 mm translation flag between final clamping and opening. The first exceedance of either the 3 mm or 4° flag occurred during a pen move for both trains, during withdrawal for the red-signal fish and during lowering for the other five. Only the two trains and the red-signal trial exceeded 4° over this interval. There is no combined pass rate.

## Did the cue change the drawing?

!Scene camera before and after pickup beside measured contact maps (`assets/signal-pair.png`)

The two cue sessions had identical prompt text and tool definitions. Before pickup all three images and numerical readings matched. After pickup all numerical readings still matched. The stand colour changed 459 scene pixels and 1,143 pen-wrist pixels, with zero changes in the holder view. Green was reported as green and produced a right-facing fish. Red was reported as red and produced a left-facing fish. The eye, gill and forked tail exchange sides. With one trial per colour this pair cannot establish reliable visual grounding.

For the two text-only fish and the two trains, the prompts exchanged direction words. Initial and post-pickup RGB and telemetry were identical within each pair. Both pairs reversed direction as requested. See the [paired-input checks](checks/pairs.json).

## What Astra knew

The client received the requested 112 × 34 mm extent, axial midline X = 470 mm, the approximate direction of the long axis and the reading convention. It knew the robot limits, nib radius (1.5 mm), spring stiffness (0.65 N/mm), ink threshold (0.15 N), target force (about 0.85 N), and stopping thresholds. Three RGB views and robot telemetry were available at action boundaries. These included gripper centre, holder roll, fingertip loads, last unloaded goal, measured nib centre, spring compression and duration of ink contact.

The simulator withheld bottle dimensions, mesh, object pose, hand aperture, surface coordinates, surface normals and the unwrapped ink map. The holder used calibrated pickup, pivot and return skills. Astra chose each holder roll with the pen clear. The left arm took piecewise linear trajectories of the unloaded nib centre in absolute world XYZ, a speed per move and optional tilt about two axes. The agent specified the approaches, travel, drawing and ordinary lifts. The driver solved inverse kinematics and drove the motors. During a move the model could not intervene until the tool returned. The gripper held the bottle still by command, but the object could slip. No force servo adjusted the depth.

The absence of a supplied radius left a useful route for estimating it. In the first infinity contact (`index.html`), the measured tip centre was [470.026, 0.029, 284.040] mm. The gripper centre was [510.069, −0.176, 250.337] mm. Assume that the gripper centre is on the axis of a circular cylinder parallel to X. The YZ distance between the two readings, less the 1.5 mm nib radius, gives **32.20 mm**. This calculation uses only the observation available to the agent. It is an analyst's estimate. The agent's internal estimate is unknown. The old surface chart used a nominal 33 mm radius.

In call 14 (`index.html`), after turning the bottle to +71°, Astra approached with a tilted pen. The peak reached 0.120 N and left no ink. Its next move (`index.html`) changed the initial Y by 0.45 mm and lowered Z by 0.90 mm. Ink contact then lasted 2.346 s. The sequence is compatible with feedback use, though a staged approach could have produced the same behaviour.

## What happened when pressure rose

Force is the sum of normal contact forces in newtons. The simulation does not measure pressure in pascals. Every 2 ms the simulator checked for a force above 1.60 N during a pen move or final withdrawal. On crossing, it interrupted the current motor ramp, discarded the remaining path and began a 12 mm positive-Z retreat on the next physics step. The first sample above the threshold and the later peak are distinct measurements. Ordinary motion could resume only after a new command. The physics clock paused while the model planned.

![A measured recovery on the right mountain slope](recovery.png)

The most informative event occurred during the right slope (`index.html`). At 4.314 s into call 15, the twelfth target of fourteen was 79% complete. Force had climbed from about 0.8 N to above 1.6 N. The first crossing was 1.6000036 N, which rounds to 1.60000 in the client event. Force reached 1.965 N another 2 ms later. The guard cancelled the rest of the descending segment and both remaining vertices, including the planned lift. The automatic retreat unloaded the tip.

Call 16 (`index.html`) supplied five new targets at 7 mm/s, down from 12 mm/s. Ink first returned 0.840 mm from the trip point on the bottle. The centre of contact then passed within 0.028 mm of the old point and extended the slope. The local direction changed by about 15° using 2 mm chords on each side. These distances describe simulated contact samples. They give no estimate of positioning accuracy on hardware.

The two train probes, the initial mountain probe and the red-signal probe illustrate a different behaviour. The arm was descending toward its first mark when the load rose. Reacquiring a point there required little lateral travel. In the left-facing train, the probe was followed by a horizontal coupling stroke through the same region. Those events test recovery from a depth error. The mountain slope also tests continuation of an existing stroke.

The [interruption records](interruptions.json) use the first subsequent ink from a commanded move, excluding residual ink from the lift. Nearby means at most 2 mm in the moving object's 3D frame. The extra measurements (`audit/recovery.json`) also show the closest contact in the first resumed burst and the angle between incoming and outgoing line segments when there is enough contiguous motion. The latter two measurements were added after inspecting the slope. They are descriptive.

## Interruption log

| Trial and call | Trigger N | Peak N | Over limit, ms | Next ink call | First gap, mm | Next speed, mm/s |
|---|---:|---:|---:|---:|---:|---:|
| Mountains · 5 (`index.html`) | 1.6034 | 1.654 | 6 | 6 | 0.165 | 7 |
| Mountains · 15 (`index.html`) | 1.6000 | 1.965 | 10 | 16 | 0.840 | 7 |
| Train left · 3 (`index.html`) | 1.6158 | 1.686 | 6 | 4 | 0.118 | 5 |
| Train right · 4 (`index.html`) | 1.6067 | 1.658 | 6 | 5 | 0.139 | 12 |
| Red signal · 4 (`index.html`) | 1.6028 | 1.650 | 6 | 5 | 0.154 | 8 |

Across all eight trials, 34 ms of samples exceeded 1.60 N. Ink continued for a total of 408 ms during the five safety withdrawals. The rigid bottle and spring nib can still carry load while the command changes. No severe overload above 2.50 N was recorded.

The simulator sampled 411,967 force values in 823.934 s. The tools automatically transmitted 2,470 mean/peak pairs after trimming leading and trailing zero bins. Each full bin covers 200 ms. No session separately requested a previous log. The return sequence alone cannot establish whether the agent relied on the mean/peak history, instantaneous force, compression, camera views or a geometric estimate.

## Verification totals

All eight clients exited normally. There were 249 recorded calls and no rejected requests. Across 13,122 nominal pen-move ramps, all intended targets matched linear interpolation of the submitted waypoints within the precision of the reported starting pose. The largest discrepancy between a commanded joint target and its intended unloaded XYZ endpoint was under 0.0011 mm. The command audit (`audit/command_path.json`) covers intended targets, separate from actual contact motion.

Using the gripper-centre approximation described above at the first move ending with ink contact gives estimates of 31.93–32.31 mm across the eight sessions. The object, grasp and task origin were fixed. This is why the result is most informative about motion on a nearly cylindrical object with an observable axis.

## Checks and limitations

- The [pre-run record](checks/contract.json) contains hashes of the eight prompts, protocol, interface and launcher. Each task used the first session to reach the tools. The signed-in Codex CLI requested GPT-6.3 Astra at medium reasoning effort in a fresh, empty working directory. The CLI reported connection retries. One local HTTP connection reset during the left-train run and a shutdown warning followed. The recorded actions continued through release. There was no resampling for performance.
- The command check (`audit/command_path.json`) reconstructs each nominal target from the client's waypoints and ramp fractions, then applies forward kinematics to the unloaded pen's commanded joint angles. For interrupted ramps it checks the intended endpoint of the short ramp, even though execution stopped early. This checks command translation. It does not bound the error of a moving, compressed pen.
- The separate physics replay starts from initial positions and uses joint targets and exact ramp durations. It compares 15 live arrays, final joint positions and velocities, and collisions. The camera views in the action log were captured during the trial. The film is a replay at 5× speed. The charts, movies, model parameters, true contact positions and raw sensor traces in the review pack were unavailable to the agent.
- The [engineering test](checks/safety.json) forced overloads and checked motion cancellation, lift, retrieval and explicit resubmission. An independent [privileged check](checks/privileged.json) used scan geometry, measured object pose and an old infinity path to construct XYZ goals. Its measured span was 111.74 × 34.06 mm and its peak force was 0.908 N. Neither fixture enters the model results.
- A spherical, compliant nib makes oblique contact possible. Ink continuity can coexist with poor normal alignment. An ink span says little about local stroke quality or whether the bottle shifted in the hand. The original task-space coverage score has no comparable denominator here because the agent did not label which part of its free-space path should deposit ink.
- The older interface gave the model a nominal radius, a surface chart and automatic normal and depth control. This round also changed the number of requests, lifting, probing, timing and feedback. The same 145 s physical budget and 400 submitted points applied. Several changes occurred together, so a difference between the images cannot be attributed to one change.
- Each condition used one simulation of the same rigid bottle, texture and grasp. These trials do not establish object generalization, autonomous grasp choice, high-rate learned control, reliable visual feedback, transfer to hardware or superiority to another model. No model was trained here.

A useful next test would randomize the cross-section and the offset between the actual bottle axis and the gripper centre. Keep the same action space and pair the same starting conditions with either a full force summary or only the trip alert. Retain the overload guard in both conditions. Report ink continuity, unwanted marks, normal alignment and recovery separately. This would make a one-touch cylinder estimate less reliable and help separate geometry estimation from force feedback.

## Files

Open index.html (`index.html`) in a local browser. Each call has its own images, XYZ targets, force summary and measured path. Drag the path to rotate it. The [CSV](scores.csv) and [JSON](scores.json) contain session metrics. The exploratory observations (`audit/observations.json`) record the radius proxy, tilt use, feedback volume and contact intervals. The review bundle includes prompts, tool schemas, images, joint commands, forces, ink and film files. Run `python verify.py` with NumPy from the extracted directory to check package hashes and recompute the log summaries. Full physics replay requires the research workspace.
