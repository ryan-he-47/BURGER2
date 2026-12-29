# Picking up a rigid apple and drawing while holding it

## Frozen before the first model launch

Use three independent GPT-6.3 Astra sessions through the signed-in Codex CLI and Uni-Robot-Agent. Run in the order below using the first session reaching the tools. A failed approach, grasp, drawing or placement stays in the record. Keep pre-tool connection failures separate. Do not change the prompt or the rig between attempts at a task. The three locations are a deliberate check against a common fixed reach. Because the motif and location vary together, they do not isolate a location effect.

| Task | Target width × height, mm | Starting stand location, world X and Y in mm |
|---|---:|---:|
| Smiling face | 32 × 32 | 464, −14 |
| Cartoon worm moving right | 38 × 25 | 481, +9 |
| Horizontal infinity sign | 42 × 26 | 455, +14 |

The locations are private scene settings. Both arms start in the same configuration for all three sessions. The stand position and opening height of the jaws are not pre-aligned with the apple. The support hand starts with TCP [562, 31, 226] mm, jaws open and fingers extending toward −X. The pen starts at [383, −70, 355] mm. Two Panda arms share the same side of the workbench. The left tool is fixed to the wrist. The right hand has a parallel jaw gripper.

## Policy boundary

- The six available calls are `observe`, `hand`, `move`, `wait_still`, `force_log` and `done`. There is no pickup, closure, rotation or placement routine. Each `hand` command sets one world TCP position, jaw aperture setpoint and speed. The agent may change the three orientation angles. Holding the current pose between calls uses the same motor controller for both arms. The posture interpolation uses a cubic easing profile with angle and gap speed limits. The left pen must be at or above commanded Z = 330 mm and unloaded before the right hand moves.
- `move` supplies the entire free-space pen path in world millimetres, with optional tilt. The 20 Hz driver performs interpolation, inverse kinematics and joint control. No object state enters the requested hand or pen targets. A 500 Hz guard interrupts a pen move at the first sample above 1.60 N and commands a 12 mm retreat in +Z. A new action is required after an interruption. Every 200 ms of contact samples produces one mean/peak pair delivered at the end of the call. Only leading and trailing zero bins are omitted. Normal force of at least 0.15 N deposits permanent ink. The interlock and spherical spring nib match the direct XYZ bottle experiment.
- The agent sees two fixed 480 × 360 perspective RGB views with pixel rulers and known camera calibration, plus 320 × 240 wrist views. The prompt gives the robot and tool conventions, task size and force rules. Observations include pad loads and actual jaw gap. No object position, diameter, height, segmentation, depth map, candidate grasps, held flag, stand load, surface chart, ideal sketch or test trajectory is provided. Physical dimensions can be inferred from the cameras and blocked jaw opening. This camera setup differs from the bottle experiment.
- A trial allows 50 calls, 400 submitted pen waypoints and 145 seconds of robot time with a small safety reserve. Thinking does not advance physics. `done` only holds the last targets for 0.60 s. A rejected request causes no motion. Unexpected collisions or severe pen overload can end the trial.

## Measurement rules

Use the logged dynamics and contact forces without consulting the client's self-report.

1. A **lift** requires the apple's simulated centre of mass to rise at least 60 mm above its initial height while both pad loads exceed 0.5 N and stand load is below 0.05 N for at least 0.50 consecutive seconds. Record peak lift and the longest such interval. The gripper moving upward alone is insufficient.
2. **Drawing while suspended** requires ink after a qualifying lift with the apple held at the requested elevation and no earlier or unsupported ink. Report qualifying ink fraction by sample, contact time, and whether both pads maintain purchase throughout the ink interval. Evaluate motif and size separately. A single probe does not establish a completed drawing.
3. For **return**, require an explicit gap-opening command after lifting. Over the last 0.40 s, both pads must be unloaded below 0.05 N, actual gap above 77 mm, stand load above 0.4 N on average, and final centre displacement at most 8 mm. For hand withdrawal, require a further clearance check of at least 60 mm between final TCP and apple centre. Report the individual conditions and any collisions.
4. Score the ink span in the original upper tangent view using the measured contact coordinates in the moving body, with horizontal +Y and vertical −X. Report size within 4 mm on each span and centre within 4 mm of the reference origin. Give a qualitative reading of each unwrapped mark set with the prompt visible. There is no combined semantic pass metric. The projected widths are not geodesic distances.
5. Reconstruct the physical steps from the initial joint state, joint commands and actual ramp lengths. Check 15 signals, final positions, velocities and collisions. Separately audit the nominal hand trajectory, pen waypoints and timing, the jaw setpoints, contact history and feedback. The large replay layers and the model's original inputs remain distinct.

## Simulation limits

The YCB apple is a textured rigid scan. A convex collision hull represents both finger and pen contact, and ink is rendered on the corresponding scanned skin only after contact. The approach misses fine concavities. The stand is a fitted, shallow support. The object starts free and is never attached to the hand. The nominal mass (105 g), friction, solver settings and spring constants are engineering proxies. A calibrated camera and a known side-grasp orientation simplify the problem. These are single trials, with no model training, material deformation or hardware testing.
