# `lab/labels/` — Structured Instructions and Slot Validation

Provides the task lexicon, English instruction formatting, and single-slot counterfactual consistency checks used by `lab/scale/` to ensure generated drawing instructions uniquely specify carrier, motif, position, and size.

- `scalelex/`: Carrier, motif, position, and scale vocabulary with rule-based slot validators.
- `counterpairs/`: Single-slot perturbation and consistency checks.
- `offline/`: Offline instruction generation helpers and unit tests.
