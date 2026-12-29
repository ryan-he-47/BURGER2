# Third-Party Notices and Attribution

The original code and documentation written for **BURGER2** are released under
the [MIT License](LICENSE). This repository also references or bundles
third-party robot models, assets, and research components that remain subject
to their own licenses and terms.

## Bundled Third-Party Assets

| Path | Asset / Source | License | Notes |
| --- | --- | --- | --- |
| `pilot/third_party/panda/` | Franka Emika Panda MJCF & collision meshes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) | Apache License 2.0 | License text preserved in `pilot/third_party/panda/LICENSE`; checksums recorded in `sources.json`. |
| `assets/panda_visual/` | Franka Emika Panda visual meshes (from MuJoCo Menagerie / `franka_description`) | Apache License 2.0 | Visual OBJ meshes used for simulation rendering. |

## External Datasets & Tools (Not Bundled in This Repository)

Users reproducing simulation experiments must obtain these assets independently
and comply with their upstream licenses:

| Component | Upstream Source | License / Terms | How Used |
| --- | --- | --- | --- |
| **3D scanned household objects (5 items)** | [Google Scanned Objects](https://research.google/resources/datasets/scanned-objects-google-research/) via Kubric | CC BY-SA 4.0 (Kubric metadata) | Downloaded locally via `pilot/fetch_scans.py` into `assets/scans/` (gitignored). |
| **YCB Apple (`013_apple`)** | [YCB Benchmarks](https://www.ycbbenchmarks.com/) (Calli et al.) | CC BY 4.0 | Downloaded locally via `pilot/fetch_scans.py` into `assets/scans/`. |
| **OmniObject3D Apple (`apple_001`)** | [OmniObject3D](https://omniobject3d.github.io/) (Wu et al.) via `hugging-3d` | CC BY 4.0 | Downloaded locally via `pilot/fetch_scans.py` into `assets/scans/`; assumed 80 mm max dimension. |
| **Google Quick, Draw! sketches** | [googlecreativelab/quickdraw-dataset](https://github.com/googlecreativelab/quickdraw-dataset) | CC BY 4.0 | Source of timed human drawing strokes (resampled, fitted, and projected locally). |
| **LIBERO-Object & robosuite** | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [robosuite 1.4.0](https://github.com/ARISE-Initiative/robosuite), [LIBERO-datasets](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) | Upstream repository terms | Optional runtime and HDF5 demonstrations for mid-transfer insertion (`lab/insert/`). |
| **Uni-Robot-Agent** | [Open-RUA/uni-robot-agent](https://github.com/Open-RUA/uni-robot-agent) | Upstream repository terms | Optional tool-use agent harness used in `lab/rua/`, `lab/cartesian/`, and `lab/apple/`. |
| **CoSE** | [eth-ait/cose](https://github.com/eth-ait/cose) (Aksan et al., NeurIPS 2020) | Upstream repository terms | Inspiration for the frozen 21.8M handwriting-conditioned stroke adapter (`lab/cose9/`). |

## Non-Affiliation Notice (BURGER)

BURGER2 is an **independent research project** inspired by:

> Xiangyu Xu, Bangshuai Peng, Ziyi Liu, Mengjie Zhao, Chenhao Lu, Zhengyang Fan, Huazhe Xu, and Kaizhe Hu. *BURGER: Benchmarking and Understanding Robotic Generalization via Embodied dRawing.* arXiv:2610.40532v1, 2026.

BURGER2 has **no official affiliation** with the authors of BURGER. No binary
datasets, SVG corpora, or trajectories from the upstream BURGER Hugging Face
dataset are redistributed in this repository; users wishing to run upstream
BURGER comparisons should review its non-commercial terms directly.
