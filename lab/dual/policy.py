"""Causal policy view. No future stroke, planned pose, stage label or object oracle."""
import argparse
from pathlib import Path
import json
import hashlib

import numpy as np
from rig import OUT, DEFAULTS, SUB, DT_CMD, Setup, Patch, scene
from tasks import read_json, write_json
from view import find, load, ReplayView
from quality import sha_array
from physics import replay
from pickup import CommonPickup, pickup_key

CAMS = ("front", "wrist")
W, H = 320, 240
FPS = round(1/DT_CMD)
DATASET = "local/burger2-dual"
NAMES = [f"{arm}_q{j}_rad" for arm in ("pen", "support") for j in range(1, 8)]
ACTION = NAMES+["jaw_half_width_target_m"]
OBS = NAMES+["jaw_positive_m", "jaw_negative_m", "spring_compression_m"]
SAMPLE = ("fish_large_center", "fish_medium_lower-left", "smiley-face_small_upper-right", "worm_large_center")
KEYS = {k:"observation.images."+k for k in CAMS}


def state(a):
    return a["qpos"][::SUB, [*range(7), *range(8, 17), 7]].astype(np.float32)


def selected(full=False, root=OUT):
    if full:
        seen = set()
        for line in (root/"tasks.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["accepted"] and row["mode"]=="track":
                entry = find(row["id"], root)
                if any(entry[k] != v for k, v in row.items()) or entry["id"] in seen:
                    raise ValueError(f"Inconsistent index or duplicate: {row['id']}")
                seen.add(entry["id"])
                yield entry
        if not seen:
            raise ValueError("No accepted track episodes to export.")
        return
    for asset in DEFAULTS:
        for motif in SAMPLE:
            entry = find(f"{asset}_{motif}_track", root)
            if not entry["accepted"]:
                raise ValueError(f"Unusable sample {entry['id']}")
            yield entry


def views(entry, destination, root=OUT):
    folder = destination/"sensors"
    folder.mkdir(exist_ok=True, parents=True)
    name = entry["id"]
    path = folder/(name+".npz")
    digest = hashlib.sha256(Path(__file__).with_name("view.py").read_bytes()+
                            entry["fingerprint"].encode()+str((H,W,CAMS)).encode()).hexdigest()
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z["fingerprint"]) == digest:
                return path
    with ReplayView(entry, root, w=W, h=H) as v:
        q = state(v.a)
        u = v.plan["action"]
        n = len(u)
        # camera intrinsics follow the OpenCV pixel-centre convention
        rgb = {k:np.empty((n,H,W,3),np.uint8) for k in CAMS}
        calib = {}
        for k in CAMS:
            c = v.m.cam(k)
            f = .5*H/np.tan(np.deg2rad(c.fovy[0]/2))
            calib[k+"_K"] = np.array([[f,0,(W-1)/2],[0,f,(H-1)/2],[0,0,1.]])
            calib[k+"_T_WC"] = np.tile(np.eye(4),(n,1,1))
        for j in range(n):
            for k in CAMS:
                rgb[k][j] = np.asarray(v.render(j*SUB, k))
                c = v.d.cam(k)
                calib[k+"_T_WC"][j,:3,:3] = c.xmat.reshape(3,3)*[1.,-1.,-1.]
                calib[k+"_T_WC"][j,:3,3] = c.xpos
        # Calibration is archived alongside the pixels but is not a policy field.
        np.savez_compressed(path, **rgb, **calib, state=q, action=u, fingerprint=digest,
                            frame_step=np.arange(n)*SUB)
        print("Rendered", name, n, flush=True)
    return path


def cache(destination, full=False, root=OUT):
    for e in selected(full, root):
        views(e, destination, root)


def sensor_set(e, cache_root, pickup, a=None):
    path = views(e,cache_root,pickup.root)
    with np.load(path,allow_pickle=False) as z:
        arrays = {k:z[k] for k in (*CAMS,"state","action")}
        n = len(arrays["action"])
        np.testing.assert_array_equal(np.arange(n)*SUB, z["frame_step"])
        assert np.allclose(z["front_T_WC"],z["front_T_WC"][0])
        assert np.max(abs(z["wrist_T_WC"]-z["wrist_T_WC"][0])) > .01
        pickup.apply(e,arrays,z,a)
    return arrays


def inspect_prefixes(destination, cache_root, full, root=OUT):
    pickup = CommonPickup(root)
    for e in selected(full, root):
        sensor_set(e, cache_root, pickup)
        if len(pickup.log)%10 == 0:
            print("Prefix audit",len(pickup.log),flush=True)
    write_json(destination/"raw_prefixes.json",pickup.log)


def labels_for(entries, labels):
    choices = {}
    with labels.open(encoding="utf8") as f:
        for line in f:
            l = json.loads(line)
            if (l["lang"] == "en" and l["score_size"] and l["score_position"] and
                    l["family"] in ("en_direct","en_polite","en_position_lead","en_task_statement")):
                choices.setdefault(l["id"], []).append(l)
    result = []
    semantics = {}
    for e in entries:
        # Reuse each phrasing style across both objects. Bind the text after physics.
        key = tuple(e[k] for k in ("asset","category","size","position","frame"))
        i = semantics.setdefault(key, len(semantics))
        candidates = sorted(choices[e["id"]], key=lambda l:(l["family"], l["text"]))
        if not candidates:
            raise ValueError(f"No English caption for {e['id']}")
        item = candidates[(i%len(SAMPLE))%len(candidates)]
        if any(item[k] != e[k] for k in ("asset", "size", "position", "category","source_id","frame")):
            raise ValueError(e["id"])
        result.append(item)
    return result


def export(destination, labels, full=False, cache_root=None, root=OUT):
    from lerobot.datasets import LeRobotDataset
    entries = list(selected(full,root))
    captions = labels_for(entries, labels)
    target = destination/"lerobot"
    if target.exists():
        raise FileExistsError("Use a new output directory for a second export.")
    features = {KEYS[k]:dict(dtype="image",shape=(H,W,3),names=["height","width","channel"]) for k in CAMS}
    for k, names in [("observation.state", OBS), ("action", ACTION)]:
        features[k] = dict(dtype="float32", shape=(len(names),), names=names)
    destination.mkdir(parents=True, exist_ok=True)
    ds = LeRobotDataset.create(repo_id=DATASET, root=target, fps=FPS, robot_type="dual_panda_spring_pen",
                               features=features, use_videos=False, image_writer_threads=3, video_backend="pyav")
    mapping = []
    pickup = CommonPickup(root)
    try:
        for i,(e,l) in enumerate(zip(entries,captions)):
            arrays = sensor_set(e, cache_root or destination, pickup)
            for j, u in enumerate(arrays["action"]):
                ds.add_frame({"observation.state":arrays["state"][j],"action":u,"task":l["text"],
                              **{KEYS[k]:arrays[k][j] for k in CAMS}})
            ds.save_episode()
            mapping.append(dict(episode_index=i, id=e["id"], task=l["text"], family=l["family"],
                                n=len(arrays["action"]), sensor_hash=sha_array(arrays["state"])))
            print("Exported",i,e["id"], flush=True)
    finally:
        ds.finalize()
    write_json(destination/"mapping.json",mapping)
    write_json(destination/"emitted_prefixes.json",pickup.log)


def verify(destination, full=False, cache_root=None, root=OUT, labels=None):
    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset(repo_id=DATASET, root=destination/"lerobot", return_uint8=True, video_backend="pyav")
    mapping = read_json(destination/"mapping.json")
    entries = list(selected(full,root))
    captions = labels_for(entries, labels or root/"language"/"labels.jsonl")
    assert [e["id"] for e in entries] == [r["id"] for r in mapping] and ds.fps == FPS
    offset = 0
    stacks = {}
    pickup = CommonPickup(root)
    for idx,(e,r) in enumerate(zip(entries,mapping)):
        if (r["episode_index"], r["task"], r["family"]) != (idx, captions[idx]["text"], captions[idx]["family"]):
            raise ValueError(f"Caption mapping changed: {r['id']}")
        a = load(e, "dynamics",root)
        q = state(a)
        n = r["n"]
        assert n == len(q) and sha_array(q) == r["sensor_hash"]
        all_arrays = sensor_set(e, cache_root or destination, pickup, a)
        pix = {k:all_arrays[k] for k in CAMS}
        controls = []
        for j in range(n):
            d = ds[offset+j]
            assert (int(d["episode_index"]) == idx and int(d["frame_index"]) == j
                    and d["task"] == r["task"] and abs(float(d["timestamp"])-j/FPS)<3e-6)
            np.testing.assert_array_equal(q[j],d["observation.state"].numpy())
            controls.append(d["action"].numpy())
            for k in CAMS:
                img = d[KEYS[k]].permute(1,2,0).contiguous().numpy()
                if np.issubdtype(img.dtype,np.floating):
                    raw = np.rint(img*255).astype(np.uint8)
                    np.testing.assert_array_equal(img,raw.astype(img.dtype)/255)
                    img = raw
                np.testing.assert_array_equal(pix[k][j],img)
        cmd = np.array(controls)
        # Whole pickup prefix: no identifying first point, future ink, or task-dependent initialization.
        prefix = int(np.flatnonzero(load(e,"plan",root)["stage"] == "write")[0])-1
        hashes = {k:sha_array(x[:prefix]) for k,x in {**pix,"state":q,"action":cmd}.items()}
        assert hashes == stacks.setdefault(pickup_key(e),hashes)
        assert sha_array(cmd) == e["replay"]["action_sha256"]
        sim, other = replay(scene(Setup(**e["cfg"]), Patch(e["asset"])),a["qpos"][0],cmd)
        assert not other
        for k in ("qpos","qvel","fn","contact_O","mark","pad_N","final_qpos"):
            np.testing.assert_array_equal(a[k],sim[k])
        offset += n
        print("Verified",idx,n,flush=True)
    assert len(ds) == offset
    assert pickup.log == read_json(destination/"emitted_prefixes.json")
    write_json(destination/"verified.json",dict(episodes=len(mapping),frames=offset, fps=ds.fps,
               rgb_images=offset*len(CAMS), state_names=OBS, action_names=ACTION, shared_prefix_frames=prefix,
               action_only_physics_replays=len(mapping), prefix_hashes=stacks, matched_pixels=True,
               cameras=list(CAMS), oracle_fields=[]))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("mode",choices=("cache","check-prefix","export","verify","all"))
    args.add_argument("--source", type=Path, default=OUT, help="Batch directory containing tasks.jsonl. Implies --full for a custom directory.")
    args.add_argument("--labels", type=Path)
    args.add_argument("--out", type=Path)
    args.add_argument("--cache-root", type=Path)
    args.add_argument("--full", action="store_true", help="All accepted track episodes")
    a = args.parse_args()
    a.full = a.full or a.source.resolve() != OUT.resolve()
    a.out = a.out or a.source/("full" if a.full else "sample")
    a.labels = a.labels or a.source/"language/labels.jsonl"
    cache_root = a.cache_root or (a.source/("policy_full" if a.full else "policy"))
    if a.mode == "cache":
        cache(cache_root,a.full,a.source)
    if a.mode == "check-prefix":
        inspect_prefixes(a.out,cache_root,a.full,a.source)
    if a.mode in ("export","all"):
        export(a.out,a.labels,a.full,cache_root,a.source)
    if a.mode in ("verify","all"):
        verify(a.out,a.full,cache_root,a.source,a.labels)
