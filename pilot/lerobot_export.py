"""Local LeRobot v3 export. The archive never needs LeRobot to be read or replayed."""
import argparse
import hashlib
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from lerobot.datasets import CODEBASE_VERSION, LeRobotDataset
from PIL import Image

from bundle import BASE, FPS, load_run, write_json
from observations import CAMERAS, HEIGHT, WIDTH, replay_targets

REPO_ID = "local/burger2-pilot"
KEYS = {cam: "observation.images."+cam for cam in CAMERAS}


def digest(rgb):
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def policy_rows(index):
    if index.get("schema") == "rigid-scan-0.2":
        return [dict(e, pair=e["asset"], variant="a" if e["id"].endswith("_fish") else "b")
                for e in index["episodes"] if e["role"] == "demonstration"]
    return [e for e in index["episodes"] if e["role"] == "policy"]


@lru_cache(maxsize=1)
def scan_patch(root, key):
    from scan_rig import Patch
    return Patch(key, root)


def episode(root, entry):
    folder = root/"runs"/entry["id"]
    if entry["role"] == "demonstration":
        from scan_run import load_episode
        return load_episode(folder), scan_patch(root, entry["asset"])
    return load_run(folder), None


def export(root, destination):
    index = json.loads((root/"index.json").read_text("utf-8"))
    rows = policy_rows(index)
    if not rows or any(e["status"] != "replayed" for e in rows):
        raise ValueError("Resolve all unverified policy episodes before export.")
    if destination.exists():
        raise FileExistsError(f"Choose a fresh directory: {destination}")
    destination.mkdir(parents=True)
    features = {k: {"dtype": "image", "shape": (HEIGHT, WIDTH, 3),
                   "names": ["height", "width", "channel"]} for k in KEYS.values()}
    for key, label in [("observation.state", "position"), ("action", "target")]:
        features[key] = {"dtype": "float32", "shape": (7,),
                         "names": [f"joint{i}_{label}_rad" for i in range(1, 8)]}
    ds = LeRobotDataset.create(repo_id=REPO_ID, root=destination/"lerobot", fps=FPS,
                               robot_type="panda_spring_pen", features=features,
                               use_videos=False, image_writer_threads=2, video_backend="pyav")
    mapping = []
    try:
        for idx, e in enumerate(rows):
            r, patch = episode(root, e)
            hashes = {cam: [] for cam in CAMERAS}

            def add(j, rgb, state, action):
                frame = {"observation.state": state, "action": action, "task": e["instruction"]}
                for cam in CAMERAS:
                    hashes[cam].append(digest(rgb[cam]))
                    frame[KEYS[cam]] = rgb[cam]
                ds.add_frame(frame)

            cal = replay_targets(r, r["action"], on_frame=add, surface=patch)
            ds.save_episode()
            np.savez_compressed(destination / (e["id"]+".npz"), **cal,
                                **{cam+"_hash": values for cam, values in hashes.items()})
            mapping.append(dict(episode_index=idx, id=e["id"], frames=e["frames"]))
            print("Saved", mapping[-1], flush=True)
    finally:
        ds.finalize()
    write_json(destination/"mapping.json", mapping)


def check(root, destination):
    ds = LeRobotDataset(repo_id=REPO_ID, root=destination/"lerobot", return_uint8=True,
                        video_backend="pyav")
    index = json.loads((root/"index.json").read_text("utf-8"))
    mapping = json.loads((destination/"mapping.json").read_text("utf-8"))
    planned = policy_rows(index)
    if [e["id"] for e in planned] != [m["id"] for m in mapping] or ds.fps != FPS:
        raise ValueError("Index mismatch")
    first, offset, counts = {}, 0, []
    sheet = Image.new("RGB", (len(planned)*WIDTH, 2*HEIGHT))
    for k, e in enumerate(planned):
        r, patch = episode(root, e)
        with np.load(destination / (e["id"]+".npz"), allow_pickle=False) as z:
            cal = dict(z)
        actions = []
        for j in range(e["frames"]):
            sample = ds[offset+j]
            if (int(sample["episode_index"]) != k or int(sample["frame_index"]) != j
                    or sample["task"] != e["instruction"]
                    or abs(float(sample["timestamp"]) - j/FPS) > 2e-6):
                raise ValueError(f"Invalid index or instruction {offset+j}")
            state = sample["observation.state"].numpy()
            np.testing.assert_array_equal(state, r["qpos"][j*int(r["sub"]), :7].astype("float32"))
            actions.append(sample["action"].numpy())
            for v, cam in enumerate(CAMERAS):
                rgb = sample[KEYS[cam]].permute(1, 2, 0).contiguous().numpy()
                # The v3 PNG reader uses ToTensor (float in [0,1]). The uint8 flag
                # controls video streams only. Invert that normalization exactly.
                if np.issubdtype(rgb.dtype, np.floating):
                    raw = np.rint(rgb * 255).astype(np.uint8)
                    np.testing.assert_array_equal(rgb, raw.astype(rgb.dtype) / 255)
                    rgb = raw
                if rgb.shape != (HEIGHT, WIDTH, 3) or digest(rgb) != cal[cam+"_hash"][j]:
                    raise ValueError(f"Decoded pixels differ: {cam} {k} {j}")
                if j == 0:
                    pair = (e["pair"], cam)
                    if pair in first:
                        np.testing.assert_array_equal(first[pair][0], rgb)
                        np.testing.assert_array_equal(first[pair][1], state)
                    first[pair] = (rgb, state)
                if j == e["frames"]-1:
                    sheet.paste(Image.fromarray(rgb), (k*WIDTH, v*HEIGHT))
        actions = np.stack(actions)
        np.testing.assert_array_equal(actions, r["action"])
        replay_targets(r, actions, surface=patch)
        counts.append(dict(id=e["id"], frames=len(actions), physics_steps=len(r["fn"])))
        print("Round trip passed", e["id"], flush=True)
        offset += len(actions)
    if len(ds) != offset:
        raise ValueError("Unexpected extra samples")
    sheet.save(destination/"last_frames.png")
    pairs = sorted({e["pair"] for e in planned})
    if any({e["variant"] for e in planned if e["pair"] == p} != {"a", "b"} for p in pairs):
        raise ValueError("Every pair must include both instructions")
    summary = dict(version=CODEBASE_VERSION, frames=offset, rgb_frames=offset*len(CAMERAS),
                   checked=counts, cameras=list(CAMERAS), matched_initial_pairs=pairs,
                   first_rgb_and_state_identical_within_pair=True,
                   replay_from_decoded_actions=True, all_decoded_rgb_hashes_match=True)
    write_json(destination / "verified.json", summary)
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=BASE)
    ap.add_argument("--destination", type=Path)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    dest = (args.destination or args.root/"training").resolve()
    if not args.check_only:
        export(args.root, dest)
    check(args.root, dest)
