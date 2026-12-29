# Completed Simulation Experiments and Diagnostics

All results below come from completed MuJoCo simulation runs verified through offline deterministic replay. No VLA policy fine-tuning or physical robot trials have been performed yet.

## 1. Rigid Surface Screening & Cross-Layout Execution

Seven scanned rigid carriers (YCB apple, OmniObject3D apple at assumed 80 mm scale, three GSO mugs, a coffee jar, and a GSO bottle) passed geometric patch screening. Across 86 human motifs + 2 SVG sources, 616 carrier–motif pairs passed planar-chart placement checks only (not dynamic execution). Two carriers (GSO bottle and YCB apple) currently have calibrated two-arm grasps.

![Seven scanned rigid carriers showing ink visibility and texture screening](figures/surfaces.png)

## 2. Geometry, Force Feedback, Pose Tracking, and Reorientation

- **12 paired fixed-scan runs (36 mm patch):** Tangent-plane projection exceeded the 1.60 N screen in 10/12 trials and reached **70.2%** mean coverage within 0.30 mm. Tracking 3D tip paths improved coverage to **83.9%** (fixed pen axis) and **93.9%** (aligned to local surface normals).
- **1.8 mm height perturbation (pilot cylinder):** Fixed preload lost contact completely; enabling axial normal-force feedback recovered **99.87%** path coverage.
- **Stale vs. tracked object pose (8 opposed-arm pairs):** Freezing the writing arm's object pose kept normal force within band yet dropped coverage to **42.1%** (73.5% off-target ink, **0/8** passing), while tracking passed **8/8**.
- **108-trial layout speed sweep (9 positions × 3 sizes on 36 mm patch):** Slowing the speed multiplier from 0.70× to 0.36× raised strict 0.75 mm precision from **53/108** to **108/108** and lowered median span error from **0.774** to **0.295 mm**.
- **Wide-arc roll segmentation (120 mm cylindrical arc, 42° tilt cap):** Splitting the first stroke across four pen-up holder rolls reduced peak drawing tilt from **105.27°** to **40.07°** on the same-side station (zero turn marks, **0.064 mm** max restart gap).
- **Panel & export totals:** Primary same-side panel completed **30/32** (bimanual **12/12**, fixed-support **18/20**; two mug butterflies passed after slowdown). Earlier opposed-arm batch passed **125/128** checks and exported **125** replay-verified LeRobot v3 demonstrations (**55,924** 20 Hz steps).

| Geometry & force comparison | Segmented 120 mm bottle roll |
| --- | --- |
| ![Geometry ablation](figures/geometry.png) | ![Roll and force trace](figures/turn_trace.png) |

## 3. CoSE-9 Sketch Curation and Missed-Lift Detection

A frozen prior 21,828,166-parameter handwriting-conditioned stroke Transformer (`ckpt_270000.pt`, inspired by CoSE, NeurIPS 2020) was applied to nine Quick, Draw! categories:

- **Length-aware calibration (9,000 raw human sketches):** Normalizing residuals by class-and-stroke-count validation medians reduced rank correlation between anomaly score and stroke count from **−0.284** to **+0.033**.
- **Missed-lift detection (961 mergeable test sketches):** Combining jump magnitude with split-likelihood gain reached **0.956 AUC**, **89.2%** detection, and **87.4%** exact split localization (vs. **0.678 AUC / 12.6%** for whole-drawing score).
- **81 robot execution trials:** Human drawings (10th/50th/90th score percentiles per class) passed both physical and CNN-class checks in **26/27** trials; generated samples (first output per six decoding modes) passed physically in **50/54** trials but matched the requested class in only **30/54**—confirming that physical execution and semantic recognizability must be evaluated separately.

![Missed-lift localization example on Quick, Draw! test row 596](figures/lift_example.png)

*Caveat:* The existing checkpoint was trained with `p_shuffle_graphic=1.0`, so measuring the effect of natural human stroke order on VLA learning remains a planned experiment.

## 4. LIBERO-Object Mid-Transfer Insertion

An orthogonal fixed-pen arm interrupted cream-cheese pick-and-place demonstrations once lifted above 160 mm, drew a 14.4 mm motif while holding the pack via feedback, withdrew, and resumed the original OSC commands with no state reset. Eighteen positive episodes were exported from eight source motions (6,966 steps), plus cross-layout executions of the same 9-stroke generated cat on both bottle and package.

![Package height trace in LIBERO Demo 09 showing drop after pause](figures/resume_trace.png)

In **Demo 09**, the robot completed a heart (peak 0.317 N, zero stray marks, both pads in contact) and then dropped the pack **0.296 s** after resuming transport. Matched equal-duration *pen-parked pause* and *hovering* controls reproduced the drop at **0.332 s**, demonstrating that drawing evaluation embedded inside manipulation must track stability through final release and settling.

## 5. Three-Level Closed-Loop Reachability & Paradigm Boundary

Three progressive studies ran GPT-6.3 Astra through Uni-Robot-Agent to verify task reachability as privileged geometry was stripped away:

| Study | Privileged info removed | Verified outcome |
| --- | --- | --- |
| [`rua_wrap`](../output/rua_wrap/REPORT.md) (8 bottle runs) | Automated roll grouping | **8/8** layout & return (2 post-pickup colour-cue flips); grouped strokes cut turns **64 → 15**; `impratio` **100/200/400** flipped identical plans **0/8 → 2/8 → 6/8** |
| [`rua_xyz`](../output/rua_xyz/REPORT.md) (8 bottle runs) | Surface chart, radius, normals & force servo | **8/8** recognizable, layout & return (1,592 world XYZ waypoints); 1.600 N slope overload lifted by 500 Hz guard and resumed at **0.840 mm** (**0.028 mm** contact pass) |
| [`rua_apple`](../output/rua_apple/REPORT.md) (free apple, 3+1) | Object pose, radius, depth map & grasp/place skills | **2/3** first-attempt pickup, in-air drawing & return (74.8–79.8 mm lift, 0 stand load, <0.17 mm return); smile stopped on **0.118 N** palm graze, completed in separate continuation (84.8 mm lift, 0.30 mm return) |

| World-XYZ slope overload recovery | Autonomous free-apple camera strip |
| --- | --- |
| ![Mountains right slope recovery](figures/recovery.png) | ![Free-apple camera strip](figures/camera-strip.png) |

**Paradigm boundary:** Discrete tool-use sessions pause the physics clock between reasoning steps, enforce a sequential hold-still/draw interlock, and depend on a 500 Hz overload retreat guard (p95 normal error **28°–35°**). They confirm that the task is well-posed and reachable—not a substitute for **real-time 20 Hz+ on-device/specialized VLA policies**.
