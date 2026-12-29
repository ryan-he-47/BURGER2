# Research Overview and Experimental Plan

> **PDF Edition:** [`BURGER2_Research_Overview.pdf`](BURGER2_Research_Overview.pdf) (LaTeX source in `proposal_source/`).

## Core Distinction: Object-Agnostic Task vs. Surface-Adaptive Control

Unlike affordance-locked contact-rich tasks such as key insertion or cap unscrewing, surface drawing is **object-agnostic at the task level**—instantiable on virtually any rigid 3D object—while demanding **surface-adaptive** 3D geometry perception, compliant contact control, and bimanual coordination. Separating these two layers explains both why drawing enables cross-object generalization and mid-transfer task insertion, and why execution still requires curvature-aware normal alignment, force regulation, and slip stability.

## Incremental Inheritance from BURGER

BURGER (`arXiv:2610.40532v1`) turned planar drawing into a diagnostic VLA testbed with blank-canvas language grounding, intrinsic multimodality ($N_{\text{eff}} = 7.13$ vs. LIBERO $1.09$ at $k=24$), 28,200 simulated demonstrations across 132 single and 150 compositional tasks, a human-aligned DINOv3 similarity metric (Spearman $\rho = 0.834$ across 66 raters), and controlled circle diagnostics. BURGER2 keeps that diagnostic lens and extends it along **one core increment and two exploratory increments**:

### 1. Core Increment (55–60%): 2D Flat Canvas → 3D Held Object Surfaces

Generalization expands from `motif × 2D layout` to `motif × local layout × 3D carrier geometry`. To avoid duplicating planar BURGER, the main experimental progression starts directly on 3D curvature:

1. **Stage I — Fixed 3D curved surfaces:** Multiple scanned carriers (separating texture from geometry), visible-line tracing vs. language-only drawing, and surface-coordinate circle diagnostics (signed sweep, local loops, contact gaps, normal error, delayed withdrawal).
2. **Stage II — Pre-grasped bimanual holding and reorientation:** Comparing fixed hold, inter-stroke pen-up turns, tilt-bounded segmented reorientation, and continuous dual-arm co-motion over identical object-local stroke distributions.
3. **Stage III — Autonomous grasp, in-air drawing, and release:** Full-lifecycle scoring from pickup stability through usable exposed surface, ink quality, slip, withdrawal, transport, and settled release.

Candidate single-arm policies include X-VLA, SmolVLA, and $\pi_0$ under matched budgets and at least three random seeds; bimanual stages will first verify interface compatibility (e.g., HoloBrain-0 or Diffusion Policy) via action replay before gradient updates.

### 2. Exploratory Increment 1 (20%): Human Quick, Draw! Curation & Learned Synthesis vs. Heuristic SVGs

Directly addressing BURGER Section 5 (Limitation #2) and Figure 13, this sub-study uses a **fixed flat plane exclusively** as a zero-curvature control platform to compare four matched-budget stroke sources:

1. LLM-generated minimalist icons + heuristic skeleton ordering (BURGER recipe)
2. Unfiltered human Quick, Draw! strokes
3. CoSE-9 length-calibrated `typical` human sketches vs. a `typical → variation` curriculum
4. Temperature-sampled strokes from a handwriting-conditioned stroke model

Because the existing frozen checkpoint (`ckpt_270000.pt`) was trained with partial stroke shuffling (`p_shuffle_graphic=1.0`), isolating natural human stroke order from final raster geometry via non-shuffled training and reversed/heuristic order controls is part of the planned ablation.

### 3. Exploratory Increment 2 (20%): Embedded Mid-Transfer Drawing vs. Mixed-Task Replay

Because drawing is object-agnostic at the task level, it can be embedded mid-transfer inside standard LIBERO pick-and-place episodes without altering the object set. Under matched trainable layers, batch sizes, and gradient updates, four fine-tuning conditions will be compared from identical checkpoints:

- **Embedded mid-transfer** (drawing inserted during carrier transport)
- **Mixed standalone replay** (e.g., 75/25 or 50/50 standalone drawing + untouched LIBERO)
- **Drawing-only** (acquisition and baseline forgetting)
- **Ordinary-only** (control for extra updates on untouched demonstrations)

Evaluation measures in-domain full-lifecycle drawing (with pause/hover controls), retention on untouched LIBERO suites, and potential positive transfer to an independent contact-sensitive surface-following or wiping task.

## Seven-Axis Decoupled Evaluation Protocol

| Axis | Primary measurement | Targeted failure mode |
| --- | --- | --- |
| Semantic quality | DINOv3 projection score calibrated by blinded human ratings (with reject option) | Legible wrong motif or incomplete outline |
| Spatial grounding | Local bin accuracy, centre/extent error, patch spill | Correct motif at wrong location or scale |
| Path tracking | Bidirectional chamfer distance, coverage, off-path ink, seam gap | Stationary dots, repeated loops, overdraw |
| Contact & normals | Force distribution, limit-exceedance time, peak load, p95 normal error | Excessive load or oblique scraping |
| Bimanual stability | Pad slip, chart-origin vs. CoM drift, occlusion, collisions | Unstable grip masked by static pose |
| Full lifecycle | Sustained ink end, clean withdrawal, transport, settled release | Accurate mark followed by a drop (*Demo 09*) |
| Solution diversity | $N_{\text{eff}} = \exp(-\sum_j p_j \log p_j)$ over valid pen paths and holder rolls | Mode collapse or noise-inflated diversity |

## Pragmatic Three-Stage Sim-to-Real Roadmap

1. **Stage 1 — Single-arm fixed curved surface + Real-to-Sim system ID:** Passive spring-loaded whiteboard marker under Cartesian impedance control on fixed rigid carriers (e.g., cylindrical bottles) to calibrate contact force, ink onset, friction, and solver sensitivity (`impratio`).
2. **Stage 2 — Low-cost few-shot real-world co-training:** Open-loop trajectory replay on fixed curved objects paired with simulated demonstrations.
3. **Stage 3 — Bimanual held-object slip closed-loop (hardware permitting):** Wrist force-torque or gripper tactile sensing for incipient slip during drawing and reorientation.

## Four-Phase Roadmap

1. **Phase 1:** Expand calibrated 3D carriers, finalize seven-axis evaluator, complete Stage I curved-surface baselines and Exploratory Increment 1 planar stroke ablation.
2. **Phase 2:** Stage II bimanual reorientation study, Stage III autonomous grasp pilots, and Stage 1 Real-to-Sim marker calibration.
3. **Phase 3:** Exploratory Increment 2 LIBERO embedded-vs-replay study and Stage 2 real co-training (plus Stage 3 pilot as hardware allows).
4. **Phase 4:** Multi-seed statistical synthesis, license verification, and reproducible benchmark release.
