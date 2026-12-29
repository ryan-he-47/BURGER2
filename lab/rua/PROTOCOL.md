# Large-band RUA protocol

One independent subscribed Codex session requesting gpt-6.3-astra per instruction. The starting state is identical. No example strokes, raster answer, demonstration, external files or reset. English prompts and tool schemas are saved. Use the first run that reaches the tools, retaining failed client attempts separately. Never resample a drawing because of its score.

The six primary trials in order are a horizontal eight, right-facing fish, left-facing train, mountain panorama, left-facing fish and right-facing train. The mirrored instructions change direction alone. Each paint request chooses an absolute holder roll and polylines in bottle coordinates. The controller may reject the whole call without motion. Pen lifts separate strokes. The gripper closes on a calibrated end grip. Only the model can initiate pickup, submit a path, change the requested roll or request the final return. The servo has state feedback, a surface map and inverse kinematics.

- Target the centre of the band with an ink bounding box of 112 by 34 mm. Score each extent within 4 mm and Euclidean centre error within 2.5 mm. Measure ink separately from the planned endpoints.
- Report execution against the submitted path under the existing teacher tests, including coverage, stray ink, grip, return, pressure, tilt, turn contamination and seams. Keep failures. Compare the best single roll under a nominal 42 degree limit. This bound is specific to this chart and controller.
- Inspect the prompt features and direction independently of path tracking. Describe uncertainty. No recognition benchmark or learned-policy claim.
- Replay from the initial state and joint commands without the model. Compare hashes to live physics. Separately re-plan the same accepted paths with automatic roll selection. Label these as controls. A fresh assisted session, if run, receives no manual geometry.
- Budget per trial is 145 simulated seconds, 20 total calls, 15 paint calls, 28 pen-down segments and 400 accepted input points. No editing of ink, rescaling, redrawing or post-hoc physical recovery.

The station is a simulation. The object and pen are rigid except for the spring nib. Marks record contact above threshold. The reported chart area is a bounding box on a nominal cylinder. It does not measure the area covered by ink or the 3D surface area of the scan.

## Additional visual pair

After the first two language tasks, add two conditional trials with one identical prompt, tool schema and initial state. These are distinct from the six primary trials. A simulated load indicator changes only the colour of the stand body when the measured bottle centre clears its initial height by over 50 mm. It is grey below that threshold. Green requires a right-facing fish and red a left-facing one. The order is green, then red. The renderer reads the condition. Neither the client's prompt, the tool names nor the scalar observations contain the realised colour. Each client starts independently.

Check the pre-pickup images, the change in RGB after pickup, the non-image feedback and the actual drawn direction. Separately compare the agent's colour report to the scene. A single matched pair cannot establish reliable vision or closed-loop error correction. The same physics gates and penalties apply. No tuning or extra attempts in response to a wrong direction.

## Post-hoc test of the simulator setting

The eight sessions above are frozen. After seeing grip drift even in the parked-pen controls, test the dependence of each verdict on one simulator setting. In the elliptic cone model, `impratio` sets the relative impedance of friction and normal constraints. The object friction coefficients stay fixed. See the [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#option-impratio).

Replay the accepted high-level actions from all eight sessions at `impratio` 100, 200 and 400. The research station uses 200. The two alternatives halve and double the value. Run all three cases for every drawing. Keep the entire task, grip, command order, path geometry, roll sequence, timings and thresholds fixed. Recompute the low-level pen motion from measured object state and force at each setting. Confirm that each 200 run reproduces the live joint actions, measured positions and forces. Check the altered runs separately by action-only replay. Record all outcomes, including early stops, and retain the original eight headline verdicts.

This is a sensitivity analysis of fixed high-level plans. It does not measure how the model might respond to different images or forces. The setting affects all contacts, including the nib and stand. No value is selected as more realistic.
