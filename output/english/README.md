# BURGER2 | English research data

Snapshot of a local MuJoCo feasibility study, 27 December 2026. The files contain demonstrations from a feedback controller with access to object poses, paths and forces. The checkpoint labelled ST predicts 2D stroke vectors. It never commands a robot. The English text accompanies structured tasks. The controller reads the structure.

## Start with one example

Extract the complete archive and run `python check_data.py` from this directory with Python 3.10 or later and NumPy. No network, pickle, model, GPU or simulator is needed for the checks. A successful check establishes file integrity, shape and timing consistency, source links and selected command hashes. It does not rerun MuJoCo.

```python
from pathlib import Path
import json
import numpy as np

base = Path("surface")
rows = [json.loads(x) for x in (base / "index.jsonl").read_text("utf8").splitlines()]
r = next(x for x in rows if x["id"] == "cat__t035")
print(r["instruction"], r["accepted"], r["frames"])
with np.load(base / r["files"]["policy"], allow_pickle=False) as p:
    print(p["observation_state"].shape, p["action"].shape)
with np.load(base / r["files"]["ink"], allow_pickle=False) as ink:
    # Deposits visible before action k. Each command covers 25 physics steps.
    k = 300
    past = ink["xyz_O"][ink["physics_step"] < 25*k]
```

IDs are strings. All indices are zero-based except the explicit raw file line number, which starts at one. Times are seconds unless marked otherwise. Distances use metres unless a field states mm. Angles use radians unless marked deg. Forces use newtons. `T_world_object` maps a homogeneous object-coordinate column vector to world coordinates. Time increases down the first axis.

## Three families of data

| Location | Evidence | Inclusion |
|---|---|---|
| `surface/index.jsonl` | 119 command streams, 71,323 control steps | 32 original tasks, 6 paired changes, 81 sketch diagnostics. Contains 7 failures. Keep panel labels. |
| `cose9/manifest.jsonl` | 9,000 human sketches, review flags and scores | The earlier training distribution overlaps with this source slice. Use the separate test panel for diagnostics. |
| `cose9/samples.jsonl` | 1,728 vector predictions under 288 handwriting prompts | Every attempt, including unreadable ones. |
| `libero/index.jsonl` | 18 successful pick–draw–place episodes, 6,966 steps | Eight original demonstrations of one task. Four include three-view RGB. |
| `libero/additional/` | One extra 502-row Parquet file with three views | An upright case from demonstration 14. It is a separate experiment. |
| `libero/reuse/` | Paired air and draw runs for two generated sketches | A diagnostic follow-up on previously studied source motions. Do not pool with the 18. |

## Surface demonstrations

`surface/eligibility.jsonl` enumerates 616 geometric placements. `annotations.jsonl` contains the original English slot-conditioned paraphrases, canonical text and validity checks. `text_only.jsonl` holds 128 word-level changes without a rollout. `pairs.jsonl` links only six executed changes to their base examples. The poses, views and actuation of different layouts are not interchangeable.

Follow the paths in each row of `surface/index.jsonl` relative to `surface/`.

| Layer | Contents |
|---|---|
| `source` | An ordered 2D stroke list, origin, key, axis convention, provenance and timestamps where available. Use `category` as the motif and `spec.asset` as its carrier. |
| `target` | Placed curves `uv`, `xyz_O`, `normal_O` and stroke boundaries `offsets`, plus requested centre, span, local frame and patch size. These are teacher inputs. |
| `policy` | Observed robot coordinates immediately before each command, the 20 Hz target `action`, the next observed state and `timestamp`. A command is distinct from the interpolated 500 Hz actuator input. |
| `truth` | Command-aligned object pose, phase, nominal path, original stroke and segment, initial configuration and 25 force samples per command. Two-arm rows include the finger forces and stage. Fields may contain unused path placeholders outside drawing. |
| `ink` | Object-space deposited contact points, normals, chart coordinates and their absolute `physics_step`. Treat future deposits as privileged information. |

For a fixed carrier the state is seven pen-arm joint angles and one passive axial slide. Actions are seven joint targets. For the same-side robot the state appends seven support-arm angles and two individual finger positions. Actions are seven pen-arm targets, seven support-arm targets and one finger target in metres, with no pen-side gripper. The free object's pose is excluded from the policy vector. The original full dynamics and replay scene definitions remain in the workspace.

The upright marked patch supplies a local reference. The requested longer side is 0.28, 0.40 or 0.52 of patch width. The axis offsets are −0.19, 0 and +0.19 of patch width. `accepted` applies the controller's own tests on the corresponding station. `challenge` includes cases flagged for inspection, even after physical success. `coverage_075` measures target support within 0.75 mm. `excess_075` measures deposits beyond that tolerance. Both compare against a particular reference. Neither assesses what the sketch depicts.

## ST checkpoint and human vectors

Each row of `cose9/human.jsonl.gz` contains a Quick, Draw! identifier, an English category, the game recognition flag and the original ordered [x coordinates, y coordinates, millisecond timestamps] per stroke. Location and collection-time metadata were omitted. This file and `manifest.jsonl` have matching row order. The raw input already consists of game-recognised examples.

`raw.jsonl` records each preprocessing decision, matched legacy split and row, negative log density, stroke-level terms, handwriting-seed variation, validation-relative rank and review route. Scoring uses the historical resampling pipeline and a separate view of strokes longer than four points. `short_indices` identifies excluded strokes in the original. The original vectors are always retained. `review_lifts.jsonl` gives a proposed split inside a resampled stroke and its original stroke number. The suggested point is a resampled index. It cannot be applied directly to the raw timestamped trace. These are triage suggestions and never automatic repairs.

`valid.jsonl` and `test.jsonl` each contain 1,024 examples per class drawn from the historical cache, excluding the exact raw-slice matches. The corresponding `*_view.npz` files store the scoring geometry. `calibration.json` records the conditional reference distribution. A negative value of `nll` is possible for a continuous density. Lower values indicate greater typicality in this checkpoint's latent coordinates. The optional `order_mixture_nll` pools the two whole-stroke orders and leaves within-stroke direction unchanged.

For `samples.npz`, `prompts.npz` and the scoring views, diagram `i` spans the strokes `diagram_ptr[i]:diagram_ptr[i+1]`. Stroke `j` occupies `xy[stroke_ptr[j]:stroke_ptr[j+1]]`. Coordinates increase downward in y. Human scoring views precede the final fit to a unit box. Generated samples retain excursions outside the box. Handwritten prompts sit below the graphic and have separate indices. They are conditioning inputs only. For `latents.npz`, `stroke_ptr` instead indexes the rows of `values` for each generated diagram.

Use `prompt_index` to match the six decoding modes. `stroke_budget` comes from the corresponding training class median. There is no learned stop event. `probe_match` measures agreement of a separate nine-way raster classifier with the requested class on the input vectors. It says nothing about the finished ink on the robot. `valid` only checks finite geometry with nonzero extent and length. `distance` is the mean cosine distance to the other 31 pooled raster descriptors within class and mode. `nn_train` is the maximum cosine similarity to the sampled training panel in that class. See `generation.json`, `perturbations.json`, `lift.json` and the panel outcomes in `physics/` for diagnostics.

## Pick, draw and place

In `libero/index.jsonl`, `files` maps names to relative paths under `libero/`. The first arm is the original Panda. Its seven action values are the native OSC_POSE command and gripper. The added arm takes seven absolute joint targets. The 17 observed coordinates are the original seven angles and two fingers, then the pen arm's seven angles and its axial slide. Although this has the same state width as the same-side station, the order and meaning differ. The simulation uses a separate right-angle installation.

`source_index` preserves original command order and takes −1 during insertion. Verification after release is excluded from the policy data. `truth.npz` includes a phase trace, measured contact forces and ink, object motion and the reference curve. `art.json` is the original motif. The two historical fish episodes use the earlier point model. Only the separate `reuse/` subfolder uses the new nine-class sketches, linked through `source_id` to `surface/strokes/`. Air trials do not touch the package. Declines remain in the reuse summary.

Four RGB archives have shape [steps, 3, 128, 128, 3], unsigned bytes, in the order agent view, original wrist and pen. Images precede the corresponding action. Camera matrices and metadata accompany the arrays. The supplemental Parquet preserves its separate clock mapping, uses float32 actions and carries custom fields. It is a single Hugging Face Datasets table. Full robot assets, environments, checkpoints and a LeRobot repository are outside this archive.

## Use and attribution

Use these examples for technical review. Group splits by raw drawing, carrier instance and source motion. Keep variants of one source together. Do not feed truth, identifiers, rendered targets, reference paths or outcomes to a policy in a language-only condition. The samples are selected, mostly small, and share source motions. A pooled success rate would have no clear population.

[Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) is provided by Google, Inc. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptations include subsetting, field removal, geometric fitting, resampling, scoring, time scaling and mapping to object surfaces. The handwritten glyphs come from a local research asset. The ST weights are external. The pick-and-place source is the [pinned LIBERO-Object recording](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/blob/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_object/pick_up_the_cream_cheese_and_place_it_in_the_basket_demo.hdf5). The modified controller runs use [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [robosuite](https://github.com/ARISE-Initiative/robosuite), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), [Google Scanned Objects](https://research.google/resources/datasets/scanned-objects-google-research/), [YCB](https://www.ycbbenchmarks.com/) and [OmniObject3D](https://omniobject3d.github.io/). Source terms remain applicable. This internal snapshot grants no blanket redistribution rights. Review the rights to the glyphs, images, motion data and object assets before a public release.
