# Handwriting-conditioned stroke model

[Project record](../../docs/research_overview.md) · Interactive drawing gallery (`../../handoff/index.html`) · [Selection protocol](PROTOCOL.md) · [Data fields](../../docs/architecture_and_data.md)

The stored ST model predicts the next graphic stroke in a continuous latent space. It receives an English category as a sequence of handwritten letter strokes. The robot sees a separate drawing task. There is no VLA training in this experiment.

## Run a small request

Use PowerShell 7 from the project root. The launcher uses the local `cose2` Python environment. Set `BURGER_PYTHON` to another suitable interpreter or `COSE_ROOT` to the existing CoSE source tree. It defaults to the neighbouring `../cose` directory. Model inference reads that tree without updating it. The complete numerical package has a separate reader that only needs Python and NumPy.

```powershell
./lab/cose9/run.ps1 request9 export --category cat --mode t035 --rep 0 --name cat
./lab/cose9/run.ps1 request9 score --category cat --line 1 --name score_cat
./lab/cose9/run.ps1 request9 sample --category bird --mode t035 --seed 1473 --count 3 --name new_birds
./lab/cose9/run.ps1 verify9
```

The first command exports the exact source in both cat films. The second checks a raw NDJSON line. Pass `--input FILE` for another timed Quick, Draw! file. Each drawing must use one of the nine English categories. The third generates a fresh batch and can take an explicit `--strokes N`. Inference uses the training median when the count is omitted. To reproduce a stochastic sample preserve the batch size, item order and seeds. The named JSONL outputs go to `output/cose9/requests`. Extract the `source` object and call `lab/dual/tasks.py::curves` to place it. Scoring works on the resampled human view and retains its own indices.

## Recover the legacy model

The source revision inspected was `b37982d5a49d7495ac6aa0fe66f838ef44676859`. The adapter checks the weight digest before loading the model. The local source and check files below are relative to the neighbouring research tree.

| Evidence | Role |
|---|---|
| `tmp_outputs/st_uni_dc/ckpt_270000.pt` | Trained 270,000-step checkpoint, SHA-256 `17cc6a2f9f0c618a8a05b5a80f03fd6fce2ead16323b7dbe5bf1121090c6422e` |
| `docs/04_experiment_log.md` and `docs/history/25_stage_c_unified_summary.md` | Model lineage, nine classes and the 76-point cache |
| `docs/history/26_generation_eval_protocol.md` and `scripts/legacy/eval_text2sketch_st.py` | Original interactive generation settings and the handwriting layout |
| `src/st/pipeline_st.py`, `src/st/model.py`, `src/st/sampling.py` | Shared canvas, predictive head, likelihood and mode search |
| `datasets/handwritten_letters/letter_database.npz` | Actual letter shapes, packaged by the sibling project |
| `datasets/quick_draw/.cache_9cls_resampled/.cache` | Historical train, validation and test archives. Only these trusted local files contain Python object arrays. |
| `datasets/quickdraw_345_raw_1000` | The 1,000-recognised-drawings-per-class slice. `inventory.json` in the outputs records the hashes. |

The [original CoSE paper](https://papers.nips.cc/paper/2020/hash/723e8f97fde15f7a8d5ff8d558ea3f16-Abstract.html) motivates a latent vector for each stroke. This is the author's later research variant. Its encoder has six Transformer layers, a width of 96 and a 16-dimensional joint position-and-shape latent. The causal predictor has 16 layers of width 320 and a 32-component diagonal Gaussian mixture. The continuous decoder gives a 20-component point mixture. The position-inclusive DCT loss belongs to the old training recipe. All 21,828,166 parameters stayed frozen. The 472,745-parameter image probe is the only newly fitted model.

The stored `p_shuffle_graphic` is 1.0. In `src/st/pipeline_st.py` that setting invokes the training-time riffle procedure, which can leave some sequences unchanged. Consequently even a score measured in the observed drawing order reflects a model trained with order variation. It is unsuitable as a test of a uniquely correct human stroke order.

## Score a sketch

1. Rebuild the historical scoring view. Size-normalise and resample at 20 ms. Resample long strokes to 76 points by arc length. Exclude strokes of at most four points from this view. Preserve them in the raw file and list their indices. The game recognition flag and four-qualifying-stroke minimum define whether calibration applies.
2. Centre the graphic and fit it isotropically to the unit box without augmentation. Typeset the lower-case English word below the graphic, with scale 0.09, spacing 0.02, line height 0.12 and position jitter 0.01. The encoder receives absolute coordinates shifted by (0.5, 0.6) and divided by 0.6. The graphic's first stroke is predicted from the final letter token. Each later target sees only earlier graphic latents.
3. Average the negative log mixture density over graphic strokes, then over letter variants with seeds 173, 647 and 997. Preserve stroke-level scores. The optional two-order score averages full sequence densities for the human order and reversed stroke order before dividing the negative log by the stroke count. The main route uses the human order. Continuous density depends on the coordinate system, so these numbers have no direct scale in common with the old token model's perplexity.
4. For each class and count take the smallest count radius containing at least 64 validation examples, including ties. Clamp counts above the validation maximum to its last bin. Centre by the median and divide by max(0.05, 1.4826 MAD). Compute the percentile against validation residuals for this class. At most the 25th percentile goes to `typical`, at least the 90th to `review`. The remainder goes to `variation`. Uncalibrated examples keep their own route.
5. For an optional missed-lift check, examine the five largest within-stroke jumps that leave at least five samples on each side. Score each hypothetical split with handwriting seed 173. Rank both the normalised jump and the reduction in per-stroke negative log density against the clean validation candidates. Add the two standard-normal quantile scores. Flag the strongest candidate over the validation 95th percentile of per-drawing maxima. Splitting changes latent dimension and stroke count. The change in mean score is a heuristic, not a log Bayes factor. Never overwrite the input.

## Generate and check

For each of 32 prompts per class, take the rounded median training count. Greedy uses the largest-weight mixture component mean. Density mode starts a 64-step fixed-point search from every component mean and selects the highest numerical density. The four other settings draw a component with probability proportional to its weight raised to 1/T, then add Gaussian noise scaled by T. The next step consumes the sampled latent directly. Decode at 48 equally spaced parameter values per stroke, using the largest-weight point mean except in density mode. The model has no learned stop flag.

A nine-way CNN sees a 48 × 48 grayscale raster. Its only training material is the 36,864-example legacy training panel. The selected checkpoint minimised validation cross-entropy at epoch 13 of 20. Its 98.11% test agreement is a closed-set reference. The likelihood and the raster classifier share parts of the same human corpus. They have different objectives and failure modes.

The [nine-class protocol](PROTOCOL.md) assigns the 10th, 50th and 90th percentile historical test drawing and the first output of each method to every class. Each generated example had finite, nonzero geometry. All nine categories use a fixed medium centre placement. The planner is identical across methods. Historical diagrams in this test use the cached, short-stroke-filtered geometry. Their original times cannot be recovered from an action trace. See outcomes (`../../output/cose9/physics/outcomes.jsonl`) for every request and summary (`../../output/cose9/physics/summary.json`) for grouped results.

## Full reconstruction order

The current release is already built. Use a separate copy of the workspace for a variant. The generator is never retrained. The independent probe can be refitted with `probe9`. Its results may differ on other GPU or library versions. Use the saved checkpoint for direct replication. Existing simulation requests and source IDs are frozen on disk, and stationary reruns reuse completed episodes.

```powershell
./lab/cose9/run.ps1 c9data
./lab/cose9/run.ps1 c9model
# Run probe9 here only if fitting a fresh visual diagnostic.
./lab/cose9/run.ps1 generate9
./lab/cose9/run.ps1 curate9
./lab/cose9/run.ps1 stress9
./lab/cose9/run.ps1 review9
./lab/cose9/run.ps1 station9 freeze
./lab/cose9/run.ps1 station9 ant bird cat donut elephant fish giraffe hammer pizza
./lab/cose9/run.ps1 station9 summary
./lab/cose9/run.ps1 atlas9
./lab/cose9/run.ps1 movie9 cat__t035
./lab/cose9/run.ps1 movie9 bird__t035
./lab/cose9/run.ps1 verify9
```

The workstation used PyTorch 2.11.0+cu130, the existing Python 3.14 environment, NumPy, SciPy, Pillow, MuJoCo and FFmpeg. Movie generation uses Windows fonts. `verify9` checks sample, prompt, calibration and raw identities, recomputes archived action, state and force digests for all 81 episodes, and runs the two featured command streams from their saved initial states again. The LIBERO cross-layout study uses a separate Python 3.10 environment. See the release guide (`../release/README.md`).
