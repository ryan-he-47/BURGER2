# Architecture, Coordinate Frames, and Data Contracts

## 1. Object-Local Stroke Transformation

Every drawing task separates **source strokes** (2D pen-down polylines in normalized chart space) from **carrier geometry** and **robot actuation**. On a rigid object with measured world pose $(\mathbf{R}, \mathbf{t})$, an object-local surface point $\mathbf{p}$ and unit normal $\mathbf{n}$ transform as:

$$\mathbf{p}_W = \mathbf{R}\,\mathbf{p} + \mathbf{t}, \qquad \mathbf{n}_W = \mathbf{R}\,\mathbf{n}.$$

A finite-radius spring-compliant nib (1.5 mm tip radius, 0.65 N/mm stiffness on the main station) offsets along $\mathbf{n}_W$ and adjusts penetration depth online via measured normal contact force. Control commands run at **20 Hz** (50 ms intervals), while MuJoCo integrates dynamics at **500 Hz** (25 physics steps per command).

## 2. Two Active Embodiments & Action Contracts

| Layout | State dim | Action dim | Contract details |
| --- | ---: | ---: | --- |
| Fixed rigid carrier | 8 | 7 | 7 pen-arm joint angles + 1 passive axial slide; action = 7 joint targets |
| Same-side dual-Panda | 17 | 15 | 7 pen joints + 1 slide + 7 support joints + 2 fingers; action = 7 pen + 7 support + 1 finger target (m) |
| LIBERO + orthogonal pen arm | 17 | 14 | 7 original Panda joints + 2 fingers + 7 pen joints + 1 slide; action = 7 OSC_POSE/gripper + 7 pen joint targets |

Although both dual-arm setups have 17-dimensional state vectors, **their element ordering, units, and control spaces differ**. Always inspect metadata and action contracts before loading across embodiments.

## 3. Observation Hygiene & Layered Data Schema

Exported records separate policy-facing observations from privileged diagnostic layers:

- **`source`**: Original 2D strokes, category, provenance, and timestamps.
- **`target`** *(privileged)*: Projected `uv`, `xyz_O`, `normal_O`, offsets, requested centre, and scale.
- **`policy`**: Observed robot state immediately before command $k$, the 20 Hz `action`, next state, and `timestamp`.
- **`truth`** *(privileged)*: Command-aligned object pose, phase, nominal path, and 25 force samples per command.
- **`ink`**: Deposited contact coordinates, normals, and absolute `physics_step`. Only marks with `physics_step < 25 * k` are visible at step $k$.

Free object pose, teacher paths, future marks, and force diagnostics remain outside policy observations unless explicitly ablated.

## 4. Offline Numerical Verification

The standalone verifier [`../output/english/check_data.py`](../output/english/check_data.py) requires only **Python 3.10+ and NumPy** (no MuJoCo, GPU, or network):

```bash
python output/english/check_data.py
```

When run inside an extracted numerical archive, it validates file checksums, array shapes, timing alignment, source IDs, and selected command hashes. Full dynamic replay requires the MuJoCo environment and third-party assets described in [reproduction.md](reproduction.md).

## 5. Sketch Representation (`lab/cose9/`)

The frozen handwriting-conditioned model uses 21,828,166 parameters: a 6-layer Transformer stroke encoder (width 96, 16D joint shape-and-position latent), a 16-layer causal predictor (width 320, 32-component diagonal Gaussian mixture), and a continuous progress decoder. Lower-case English letters are rendered as handwritten strokes below the canvas to condition graphic generation; there is no learned stop flag (stroke count follows training class medians).
