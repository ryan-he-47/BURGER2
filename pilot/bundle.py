"""Build the small BURGER2 reference archive independently of the training format."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from metrics import evaluate
from observations import replay_targets
from paths import DT, R, ROOT, SPAN, TIP_R, lift, pose, program
from record import DATA, source
from robot import F_MARK, F_STAR, ik, rollout

BASE = ROOT.parent / "output" / "v01"
FPS = 20
SUBSTEPS = round(1 / (DT * FPS))
SAMPLES = {"fish": "6591076297080832", "smiley face": "6700392291237888"}
LAYOUT = {"p01": "plane", "p02": "cylinder"}
PLAN = ("uv", "ref", "normal", "height", "phase", "stroke", "phase_names", "qref",
        "depth_correction", "action")
PHYSICS = ("qpos", "qvel", "ctrl", "torque", "tip_center_world", "axis", "fn",
           "contact_local", "contact_world", "other_contact", "final_qpos", "final_qvel",
           "dt", "sub", "shape", "case", "feedback", "metadata_json")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def quickdraw(folder, category):
    item, entry = source(folder, category, SAMPLES[category])
    return dict(origin="quickdraw", category=category, key_id=str(item["key_id"]),
                xy=[np.array([x, y]).T.tolist() for x, y, _ in item["drawing"]],
                time_ms=[t for _, _, t in item["drawing"]], y_down=True,
                order="human", provenance=dict(url=entry["source_url"],
                license=entry["license_url"], attribution="Google, Inc.",
                subset_sha256=entry["sha256"], recognized=bool(item["recognized"])))


def surface(sketch, shape, span=SPAN):
    """Source-neutral interface. Independent of hand, support pose, clock and forces."""
    strokes = [np.asarray(x, float) for x in sketch["xy"]]
    if not strokes or any(p.ndim != 2 or p.shape[1] != 2 or not len(p) for p in strokes):
        raise ValueError("Provide one or more nonempty (N, 2) polylines")
    if sketch.get("time_ms") is not None and list(map(len, sketch["time_ms"])) != list(map(len, strokes)):
        raise ValueError("Source clock does not match points")
    xy = np.concatenate(strokes)
    if not np.isfinite(xy).all() or np.ptp(xy, axis=0).max() <= 0 or not 0 < span <= .1:
        raise ValueError("Invalid coordinates or physical span")
    if sketch["y_down"]:
        xy[:, 1] *= -1
    uv = (xy - .5*(xy.max(0) + xy.min(0))) * span / np.ptp(xy, axis=0).max()
    xyz, normal = lift(uv, shape)
    return dict(uv=uv, offsets=np.cumsum([0, *map(len, strokes)]), xyz_O=xyz,
                normal_O=normal, shape=shape, span_m=span, radius_m=R if shape != "plane" else 0.)


def synthesize(target, case, feedback):
    shape = str(target["shape"])
    strokes = np.split(target["uv"], target["offsets"][1:-1])
    if shape != "plane" and not np.isclose(float(target["radius_m"]), R):
        raise ValueError("Cylinder radius does not match the analytic surface")
    for stored, computed in zip(("xyz_O", "normal_O"), lift(target["uv"], shape)):
        np.testing.assert_allclose(target[stored], computed, atol=1e-10)
    prog = program(strokes, shape, period=DT*SUBSTEPS, common_start=True)
    run = rollout(shape, case, prog, ik(shape, prog), feedback, sub=SUBSTEPS,
                  action_dtype=np.float32)
    run["metadata_json"] = json.dumps(dict(threshold_N=F_MARK, target_N=F_STAR,
                                           mujoco=mj.__version__, tip_radius_m=TIP_R))
    return run


def dump_run(folder, r):
    folder.mkdir(parents=True)
    for name, keys in [("control", PLAN), ("physics", PHYSICS)]:
        np.savez_compressed(folder / f"{name}.npz", **{k: r[k] for k in keys})
    T = np.eye(4)
    T[:3, 3], T[:3, :3] = pose(str(r["case"]))
    np.savez_compressed(folder / "object_pose.npz", T_world_object=T[None],
                        time_s=np.array([0.]), mode="constant")
    i = np.flatnonzero(r["mark"])
    local, _ = lift(r["ink_uv"][i], str(r["shape"]))
    np.savez_compressed(folder / "ink.npz", physics_step=i, uv=r["ink_uv"][i], xyz_O=local)
    scores = evaluate(r)
    scores["coverage_at_0.15mm"] = evaluate(r, tolerance_mm=.15)["target_coverage_ratio"]
    write_json(folder / "metrics.json", scores)
    return scores


def load_run(folder):
    r = {}
    for stem in ("physics", "control", "object_pose"):
        with np.load(folder / (stem+".npz"), allow_pickle=False) as z:
            r.update(z)
    r["mark"] = np.zeros(len(r["fn"]), dtype=bool)
    r["ink_uv"] = np.full((len(r["fn"]), 2), np.nan)
    with np.load(folder / "ink.npz", allow_pickle=False) as ink:
        i = ink["physics_step"]
        r["mark"][i] = True
        r["ink_uv"][i] = ink["uv"]
        np.testing.assert_allclose(lift(ink["uv"], str(r["shape"]))[0], ink["xyz_O"])
    return r


def build(out, data_root, sources=None):
    out.mkdir(parents=True, exist_ok=False)
    pairs = json.loads((ROOT / "task_pairs.json").read_text("utf-8"))
    write_json(out / "tasks.json", pairs)
    sketches = {}
    for label, key in SAMPLES.items():
        if sources is None:
            obj = quickdraw(data_root, label)
        else:
            obj = json.loads((sources / f"qd_{key}.json").read_text("utf-8"))
            if obj["category"] != label or obj["key_id"] != key:
                raise ValueError(f"Source mismatch: {label}")
        digest = hashlib.sha256(json.dumps(obj["xy"]).encode()).hexdigest()
        sid = "qd_" + obj["key_id"]
        write_json(out / "sources" / (sid+".json"), obj)
        sketches[label] = (sid, digest, obj)
    (out/"targets").mkdir()
    index = {"format": "burger2-0.1", "split": "pilot_only", "hz": FPS, "dt_s": DT,
             "mujoco": mj.__version__, "episodes": []}
    for p in pairs:
        if p["id"] not in LAYOUT:
            continue
        shape = LAYOUT[p["id"]]
        for variant in ("a", "b"):
            task = p[variant]
            label = task["target"]["pattern"]
            sid, digest, sketch = sketches[label]
            tid = f"{sid}_{shape}"
            path = out / "targets" / f"{tid}.npz"
            np.savez_compressed(path, **surface(sketch, shape))
            # One identical reference is also executed with a hidden height change.
            configs = [("nominal", True)]
            if shape == "cylinder" and label == "fish":
                configs.extend([("low", False), ("low", True)])
            for case, feedback in configs:
                eid = f"e{len(index['episodes']):03d}"
                entry = dict(id=eid, pair=p["id"], variant=variant, source=sid,
                             source_group=digest, surface=tid, shape=shape, case=case,
                             instruction=task["en"], instruction_zh=task["zh"],
                             feedback=feedback, role="policy" if case=="nominal" else "probe")
                index["episodes"].append(entry)
                entry["status"] = "started"
                write_json(out / "index.json", index)
                try:
                    with np.load(path, allow_pickle=False) as target:
                        run = synthesize(target, case, feedback)
                    folder = out / "runs" / eid
                    scores = dump_run(folder, run)
                    saved = load_run(folder)
                    replay_targets(saved, saved["action"])
                    entry.update(status="replayed", steps=len(run["fn"]), frames=len(run["action"]))
                    print(eid, tid, case, feedback, entry["frames"], scores["target_coverage_ratio"],
                          scores["peak_force_N"], flush=True)
                except Exception as exc:
                    entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    raise
                finally:
                    write_json(out / "index.json", index)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=BASE)
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--sources", type=Path, help="Rebuild directly from an archived sources/ directory")
    args = ap.parse_args()
    build(args.out, args.data_root, args.sources)
