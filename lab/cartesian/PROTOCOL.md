# World-space pen control on a held bottle

## Question

Can a tool-using language agent find and follow a curved surface when each move specifies a spatial path and the simulator supplies no surface coordinates, bottle dimensions or contact servo? How does it respond when a load limit cancels the rest of a move?

## Fixed before the first new model session

Use eight fresh ChatGPT-authenticated Codex sessions requesting `gpt-6.3-astra`, one per prior task in the same sequence. The tasks are an infinity sign, right-facing fish, left-facing train, mountain scene, left-facing fish, right-facing train, then green and red post-pickup signals with identical instructions. Use the first session that reaches the tools. Preserve incomplete trials and all failed client launches separately. Never replace a drawing because of an error or a low score. Use the same MuJoCo bottle, camera rig, end grasp, same-side Pandas, compliant pen, 200 contact impedance ratio, friction settings and signal rule as in the earlier study. Clock time between calls is paused.

The requested outline spans 112 × 34 mm. The initial top side is the intended horizontal centre. The requested axial midline is a world-space task landmark at X=470 mm. The visual pair requires green to cue right and red to cue left. Each client can see the full task instruction, the frame directions, robot limits, clock, force thresholds, nib size and spring rate. It receives the robot's gripper centre and orientation, last unloaded nib target, measured tip centre and compression, finger loads, ink duration above threshold and three RGB frames. A request for an old log does not advance time or render new images.

## Action boundary

- `observe` reads measurements. `pick_up` runs a fixed, calibrated grasp and lift. `finish` withdraws the pen, unwinds the wrist, replaces the object and releases it.
- `move` specifies a polyline through world-space [X, Y, Z] targets in millimetres, with an optional pair of tilt angles in degrees. Each triple commands a vertical pen. For five values the downward shaft direction is proportional to [tan(tiltX), tan(tiltY), −1]. Rotation about the axis of the cylindrical pen is unconstrained. A target is the unloaded spherical nib centre. The model chooses the speed per call. Ordinary approaches, tracing, lifting and travel between strokes are all explicit.
- `turn` changes absolute wrist roll about world +X with no pen motion. The gripper uses a calibrated pivot. Rotation requires a free tip at commanded Z ≥ 320 mm. There is no simultaneous drawing and turning.
- `force_log` retrieves a previous call's force bins, peak and interruption record. Every physical call includes its own history. One 0.20 s bin contains mean and peak normal force, rounded to 0.001 N. The last bin may be shorter. Only leading and trailing zero bins are omitted and the original bin count and offset are stored.
- The low-level driver does joint inverse kinematics, piecewise linear motion, rate limiting and motor control. It does not project pen coordinates onto the scan, choose a normal, track the object with the pen, correct pressure, fill missing strokes, choose holder rolls or infer a stroke from the requested concept. No bottle radius, length, mesh, object pose, mapping formula, ink chart, answer image, example coordinates or hand aperture goes to the client. The simulated world still requires actual object geometry for contact, imaging and post-hoc measurements.

The 145 s robot budget includes a 15 s return reserve. Allow up to 40 calls, 28 move requests, 400 waypoints in admitted paths and 96 per move. A rejected request consumes a call. Waypoints after a trip count against the budget even though they never execute. The old chart interface allowed 20 calls and 15 paint requests. The new interface separates turning, travel, probing and recovery. The paired runs change several conditions together and cannot isolate a single cause.

## Load interlock

At the first 500 Hz physics sample with normal force above 1.60 N, cut the current 20 Hz target ramp short, discard the unexecuted suffix and command a 12 mm world +Z retreat on the very next physics step. The tip is compliant. A target change does not instantly remove load. Record the first crossing, peak including the retreat, object-relative contact for scoring, and a return to zero load. A severe overload above 2.50 N, a failed lift or an unrelated collision can terminate the episode. The client sees the interruption time, index of the interrupted waypoint, segment fraction, measured tip at the trigger, interrupted target and lifted pose. It must issue a new trajectory. Ink laid during an approach or safety lift is permanent.

## Outcomes and limits

1. Report grip and return, attempted movements, turn counts, pressure peaks, overload time and interruptions independently. The low-level replay uses only initial state, joint targets and exact executed step counts. Each retained replay must reproduce all 15 recorded signals plus terminal state and collisions.
2. Measure marks from contacts ≥ 0.15 N. Post-hoc only, unwrap them in the earlier bottle chart. Score width and height within 4 mm of target, centre error within 2.5 mm. Empty or tiny marks cannot count as a drawing. Inspect motif features, orientation and omissions separately from size. There is no automatic recognition score.
3. For each trip, record the next submitted motion and first later ink from a commanded move. The distance between that contact and the trip contact is evaluated on the moving object in 3D. Call distances ≤ 2 mm nearby recontacts. Such recontact alone is insufficient evidence of successful repair. A single later contact may follow several trips.
4. The earlier trajectory-coverage measure compares executed ink with a planned task-space stroke. Free-space waypoints include probes and travel with no supplied pen-down labels. Do not transfer that metric or report a combined physical pass rate for this interface. Shift and rotation use the original gripper-frame reference, with 3 mm and 4 degree flags.
5. The engineering fixtures contain a deliberate overload and a privileged conversion of the previous infinity sign. No client receives either fixture. They are excluded from model results. All experiments are simulations. This protocol still gives the agent privileged grasp and release skills, tool calibration and segment-level robot feedback.
