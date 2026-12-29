# Can Astra pick up an apple and draw on it?

> **Repository note:** Interactive HTML viewers, MP4 replays, and full-rate binary archives (`evidence/`, `episodes/`, `audit/`) are omitted from this public Git repository to keep it lightweight. Summary tables, CSV/JSON scores, and PNG figures are preserved here directly.

BURGER2 · 29 December 2026 · MuJoCo simulation

Watch the trials (`index.html`) · [Compare all four records](apple-results.png) · [Scores](scores.csv) · [First-attempt protocol](PROTOCOL.md) · [Follow-up conditions](RESUME.md)

Two of three first attempts completed the sequence. In one, the agent brought open jaws in from the side. In the other, it moved above the apple and descended. In both, it lifted the apple, drew on the upper surface, lowered it onto its stand, opened the jaws and withdrew. The smiling-face attempt stopped when the palm touched the fruit before the fingers closed. A separate session later finished that drawing from the paused state under a relaxed palm-contact rule.

![Gripping, lifting, drawing and returning the apple in the agent’s cameras](camera-strip.png)

## First attempts

Each prompt went to a fresh signed-in Codex CLI session requesting `gpt-6.3-astra` through Uni-Robot-Agent. Each row is the first session to reach the robot for that prompt. Both arms started at the same poses. The stand was at a different horizontal location for each trial. These are three observations on a single simulated object. A population success rate cannot be inferred from them.

| Task | Target (mm) | Peak lift (mm) | Ink time in air (s) | Measured span (mm) | Centre error (mm) | Peak pen force (N) | Return error (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Smiling face (`films/smile.mp4`) | 32 × 32 | 0.0 | 0 | — | — | 0 | — |
| Cartoon worm (`films/worm.mp4`) | 38 × 25 | 74.8 | 34.154 | 36.8 × 23.0 | 1.10 | 1.251 | 0.164 |
| Infinity sign (`films/eight.mp4`) | 42 × 26 | 79.8 | 20.678 | 40.7 × 25.6 | 0.18 | 1.276 | 0.146 |

**Smiling face.** The hand moved to (529, −14, 158) mm and then aimed for (463, −14, 158) mm with an 80 mm gap. On call 3 the palm grazed the apple at a peak of 0.118 N. The first-attempt rule stopped the episode after 4.85 simulated seconds. Both finger pads were unloaded. The apple stayed on the stand. View the stop (`evidence/smile/obs_03_front.png`).

**Cartoon worm.** The first approach went down beside the fruit at X = 545 mm. The gripper moved across to (481, 9, 156) mm. The model asked for a 58 mm opening, then 55 mm during the lift to Z = 231 mm. The fruit blocked the fingers at 73.94 mm, with measured loads of 7.56 and 7.59 N at the end of the lift. The model supplied 157 world-space pen waypoints over 14 calls. The contact map (`films/worm-ink.png`) shows a wavy segmented body, a head on the right, one eye and two feelers. After lowering the apple, the model opened to 80 mm and moved the hand out to X = 575 mm. Original calls (`evidence/worm/calls.json`) · Lift observation (`evidence/worm/obs_05_front.png`).

**Infinity sign.** The agent first moved to (455, 14, 224) mm, then descended to (456, 14, 156) mm. It asked for a 50 mm gap and raised the hand by 80 mm. It sent 83 pen waypoints over 13 calls. The force stayed above the ink threshold for a single continuous interval spanning both loops and the central crossing. The contact map (`films/eight-ink.png`) shows the requested horizontal figure. The model placed the apple, opened to 80 mm, and withdrew to X = 565 mm. Original calls (`evidence/eight/calls.json`) · Lift observation (`evidence/eight/obs_05_front.png`).

The drawings are read with the prompt visible. Their spans and centres meet the 4 mm tolerances in the protocol. The blue maps project measured contact positions into the initial top tangent view of the apple, with +Y to the right and −X up. Rotate an overhead camera image clockwise through 90° to read it in that orientation. The pale marks in camera images show the simulated ink on the scan. The evaluator generates the blue maps offline.

## Was the gripper really supporting the apple?

The free apple has an assumed mass of 105 g. A fitted stand supports it initially. Contact with two simulated finger pads and friction hold it during drawing. There is no hand–object attachment. As a [negative control](checks/empty_grip.json), empty jaws moved up 90 mm at all three stand locations. The apple settled downward by about 0.15 mm in each case. A separate [engineering fixture](checks/fixture.json) exercised the mechanism before policy testing.

The evaluator required at least 60 mm of centre rise, a load above 0.5 N on each pad and less than 0.05 N on the stand for 0.50 consecutive seconds. From the first to the last ink sample, including gaps between marks, both first-attempt drawings maintained those conditions. All 17,077 worm and 10,339 infinity ink samples occurred after lift confirmation. The maximum measured stand load during ink was zero.

| Measurement during drawing | Worm | Infinity | Smile follow-up |
|---|---:|---:|---:|
| Minimum rise during ink (mm) | 74.34 | 79.57 | 84.51 |
| Lowest individual pad load during ink (N) | 7.29 | 9.33 | 9.69 |
| Peak centre shift relative to hand from first to last mark (mm) | 0.35 | 0.15 | 0.22 |
| Peak relative rotation in that interval (degrees) | 0.30 | 0.19 | 0.70 |
| Final hand centre to fruit centre (mm) | 94.07 | 109.97 | 106.25 |

The return check requires an opening command, unloaded fingers, an open gap, sustained support from the stand and a final centre within 8 mm of its start. The hand also has to withdraw by the specified clearance. The small errors in this table and the first table are simulator measurements. The fitted stand can recenter the object.

## Separate follow-up after the palm contact

Film (`films/smile_resume.mp4`) · Contact map (`films/smile_resume-ink.png`) · New prompt (`evidence/smile_resume/prompt.txt`) · Prefix checks (`evidence/smile_resume/resume.json`)

After the first failure, we allowed the trial to continue through palm–apple contacts up to 1 N per contact. This threshold was chosen after observing the failure. A new session observed the paused state. The first three calls, 2,425 physics steps, 97 commands and 12 camera images were reproduced from the original run. The clock and budgets carried over and no pose was edited. As the new session backed the hand away by 3 mm, a further 6 ms of palm contact was recorded. Peak contact was 0.294 N. There was no such contact at or above the lift target.

The new session closed the fingers, lifted the apple 84.8 mm, drew an outline, two eyes and an upturned mouth, and returned the fruit within 0.30 mm of its starting centre. All 11,165 ink samples occurred in air. The drawing measured 31.2 × 31.6 mm, with a 0.58 mm centre offset and a 1.314 N peak pen force. The result is a continuation across two sessions. It cannot determine whether the original session would have recovered independently.

## Scope of the autonomy

- **Sensor input.** Two calibrated RGB views with pixel rulers, two wrist views, robot proprioception, jaw gap, pad loads and pen feedback were available. The exact worm prompt (`evidence/worm/prompt.txt`) includes the camera projection equations, the requested sketch dimensions, default hand orientation and approximate actuator response. The agent could infer the fruit's scale. It received no apple pose, radius, grip candidates, depth map, stand force, held flag or contact map.
- **Actions.** The model chose the gripper centre, opening, speed, pen path and order of actions. No pickup, release, placement, surface projection or tracking skill supplied these targets. A driver interpolated poses, solved inverse kinematics and held joint targets. Both arms kept their default orientations. The right arm held still while the left drew. The tool interlock requires the pen to be high and unloaded before moving the hand. The experiment tests sequential coordination and a stable hold. It leaves simultaneous bimanual motion, orientation selection and in-hand reorientation open.
- **Ink and force.** The spherical spring nib deposits ink from 0.15 N. The agent receives 0.20 s mean and peak force bins after a move. A 500 Hz guard interrupts above 1.60 N and commands a 12 mm upward retreat. No drawing in this set triggered the guard. A continuous line does not imply perfect normal alignment. The 95th percentile deviation was 28.6° on the worm and 34.9° on the infinity sign.
- **Limits.** The rigid YCB scan uses a convex contact proxy and a fitted support. Lighting, friction, hand orientation and the apple shape are shared. Location and target motif change together. These tests do not establish generalization, fruit damage limits or real-world reliability.

## Reading and checking the evidence

Open index.html (`index.html`) locally. Select a hand command or a numbered action to see the actual tool arguments, returned numbers and camera files. The videos use additional viewpoints rendered from the replay. The short stop plays in real time. The other films run at 2× for hand motion and 5× for pen motion, with a final one-second hold.

The local simulator reconstructed all four records from joint targets and executed durations. Fifteen recorded signals matched each replay, along with final joint states and collisions. The [score table](scores.json) separates the three trials from the continuation. The latter contains the shared prefix, which is counted once in totals. The files contain 72 distinct calls recorded by the station and 97,875 distinct physics steps.

The client summaries contain 73 MCP call events. The stopped smile session has four client events and three station entries. The station rejects any request after termination before logging a new action. The client saved event types only, so the additional request cannot be identified from this record. Each session also lists an initial error event without its message. All four processes exited with code zero. The numerical evaluation uses the station records.

Run `python apple_verify.py` with Python 3.10+ and NumPy in the extracted folder to check file integrity, prompt and trial identities, action interpolation, measured outcomes, force bins and the repeated prefix. This offline check uses recorded traces. Full dynamics replay requires the project environment and scan assets.
