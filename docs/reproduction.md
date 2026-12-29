# Reproduction Guide

## 1. Core Dependencies

Core simulation and geometry modules require **Python 3.10+** with:

```bash
pip install numpy scipy mujoco>=3.12 pillow matplotlib
```

Optional components for specific pipelines:

- **Video encoding:** `ffmpeg` available on `PATH` (with H.264 encoder).
- **LeRobot v3 export:** `lerobot` and `pyav` (tested with PyAV 15.1.0).
- **CoSE-9 sketch adapter (`lab/cose9/`):** `torch` (CUDA optional) plus external CoSE checkout and trained checkpoint (`ckpt_270000.pt`, SHA-256 recorded in `lab/cose9/README.md`).
- **LIBERO insertion (`lab/insert/`):** Isolated Python 3.10 runtime with `libero`, `robosuite==1.4.0`, `bddl`, `mujoco==3.3.7`, `numpy==1.26.4`, and the pinned `LIBERO-Object` HDF5 file.
- **Closed-loop agent trials (`lab/rua/`, `lab/cartesian/`, `lab/apple/`):** `uni-robot-agent` and a signed-in model client (not required for verifying logged traces).

## 2. Fetching Third-Party 3D Scans

Mesh binaries are excluded from Git. Fetch them from their upstream public URLs (Google Scanned Objects, YCB, OmniObject3D) using the manifest with SHA-256 verification:

```bash
python pilot/fetch_scans.py          # Verify local scan status
python pilot/fetch_scans.py --fetch  # Download missing scans into assets/scans/
python pilot/check_scans.py          # Run topology, size, and patch checks
```

All source URLs, licenses, and checksums are listed in `assets/scans/manifest.json` and [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## 3. Environment Variable Conventions

PowerShell launchers (`lab/*/run.ps1`) respect the following environment variables rather than hardcoding machine paths:

```powershell
$env:BURGER_PYTHON = "python"     # Override with your conda/venv Python path if needed
$env:FFMPEG        = "ffmpeg"     # Override if ffmpeg is outside PATH
$env:COSE_ROOT     = "../cose"    # Required only for lab/cose9/ live inference
```

## 4. Module Entry Points

| Module | Directory | Entry point | Purpose |
| --- | --- | --- | --- |
| Core scans & pilot | `pilot/` | `python pilot/fetch_scans.py` | Scan downloads, checks, and LeRobot v3 export |
| Spatial layout | `lab/layout/` | `lab/layout/build.py` | 36 mm patch placement & 108-trial calibration |
| Dual-Panda teacher | `lab/dual/` | `lab/dual/run.ps1` | Kinematics, force servo, and physics replay |
| Same-side workbench | `lab/scale/` | `lab/scale/run.ps1` | Same-side station, roll segmentation, primary panel |
| Instruction checks | `lab/labels/` | `lab/labels/offline/` | Structured lexicon & slot-validity checks |
| CoSE-9 curation | `lab/cose9/` | `lab/cose9/run.ps1` | Frozen ST adapter, length calibration, missed-lift detection |
| LIBERO insertion | `lab/insert/` | `lab/insert/run.ps1` | Mid-transfer pick–draw–place synthesis |
| Bottle chart agent | `lab/rua/` | `lab/rua/run.ps1` | Surface-chart agent trials & `impratio` sweeps |
| World-XYZ agent | `lab/cartesian/` | `lab/cartesian/run.ps1` | Direct XYZ waypoints & 500 Hz overload guard |
| Free-apple agent | `lab/apple/` | `lab/apple/run.ps1` | Autonomous grasp, in-air drawing & return |

Note that full regeneration of historical panels or `impratio` replays requires raw local run caches (`tmp/`), external Quick, Draw! raw slices, and the pinned LIBERO HDF5 file. See individual module READMEs for exact flags.

## 5. Rebuilding the Research Overview PDF

```bash
cd docs/proposal_source
pdflatex burger2_research_overview.tex
bibtex burger2_research_overview
pdflatex burger2_research_overview.tex
pdflatex burger2_research_overview.tex
```
