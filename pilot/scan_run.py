"""Generate paired demonstrations, with a trace of failures and at most one slower retry."""
import argparse
import json
import numpy as np
import mujoco as mj

from bundle import BASE, SAMPLES, FPS, SUBSTEPS, PLAN, PHYSICS, write_json, surface
from observations import replay_targets
from paths import program, TOP, TIP_R, DT
from robot import F_MARK, F_STAR, F_MAX, ik, model, rollout
from scans import DEFAULT_OUT as OUT, NAMES
from scan_rig import Patch, RayProbe
from scan_metrics import measure, reasons

CARRIERS = {"yellow_mug": ("mug", "杯子"), "bead_mug": ("mug", "杯子"),
            "tall_mug": ("mug", "杯子"), "bottle": ("bottle", "瓶子"),
            "coffee_jar": ("coffee jar", "咖啡罐"), "ycb_apple": ("apple", "苹果"),
            "omni_apple": ("apple", "苹果")}


def load_episode(folder):
    r = {}
    for name in ("physics", "control", "object_pose"):
        with np.load(folder/(name+".npz"), allow_pickle=False) as data:
            r.update(data)
    r["mark"] = np.zeros(len(r["fn"]), dtype=bool)
    r["ink_uv"] = np.full((len(r["fn"]),2), np.nan)
    with np.load(folder/"ink.npz", allow_pickle=False) as ink:
        r["mark"][ink["physics_step"]] = True
        r["ink_uv"][ink["physics_step"]] = ink["uv"]
    return r


def record(folder, patch, run, points, summary):
    folder.mkdir(exist_ok=True, parents=True)
    for stem, keys in [("control", PLAN), ("physics", PHYSICS)]:
        np.savez_compressed(folder/(stem+".npz"), **{k:run[k] for k in keys})
    T = np.eye(4)
    T[:3,3] = TOP
    np.savez_compressed(folder/"object_pose.npz", T_world_object=T[None], time_s=[0.],
                        T_world_scan=patch.T[None], mode="constant")
    np.savez_compressed(folder/"ink.npz", **points)
    write_json(folder/"metrics.json", summary)
    saved = load_episode(folder)
    replay_targets(saved, saved["action"], surface=patch)
    return saved


def attempt(patch, strokes, speed):
    prog = program(strokes, patch, period=DT*SUBSTEPS*speed, common_start=True)
    r = rollout(patch, "nominal", prog, ik(patch, prog), True, sub=SUBSTEPS, action_dtype=np.float32)
    r["shape"] = patch.key
    r["metadata_json"] = json.dumps(dict(threshold_N=F_MARK, target_N=F_STAR, max_N=F_MAX,
        mujoco=mj.__version__, tip_radius_m=TIP_R, duration_multiplier=1/speed,
        legacy=patch.legacy, asset_sha256=patch.entry["sha256"]))
    return r


def build():
    catalog = json.loads((OUT/"catalog.json").read_text(encoding="utf8"))
    report = dict(schema="rigid-scan-0.2", fps=FPS, mujoco=mj.__version__, episodes=[], ray_checks={},
                  skipped=[k for k in NAMES if not catalog[k]["accepted_patch"]])
    (OUT/"targets").mkdir(exist_ok=True)
    for key in NAMES:
        if key in report["skipped"]:
            continue
        patch, legacy = Patch(key), Patch(key, legacy=True)
        probe = RayProbe(model(patch,"nominal"))
        check = report["ray_checks"][key] = probe.check(patch.span)
        first = None
        for label, uid in SAMPLES.items():
            short, zh = ("fish","一条鱼") if label=="fish" else ("smile","一个笑脸")
            eid = f"{key}_{short}"
            source = OUT/"sources"/f"qd_{uid}.json"
            if not source.is_file():
                source = BASE/"sources"/f"qd_{uid}.json"
            sketch = json.loads(source.read_text(encoding="utf8"))
            if sketch["category"]!=label or sketch["key_id"] != uid:
                raise ValueError("Unexpected sketch identity")
            write_json(OUT/"sources"/f"qd_{uid}.json", sketch)
            target = surface(sketch, patch, span=patch.span)
            strokes = np.split(target["uv"],target["offsets"][1:-1])
            obj, obj_zh = CARRIERS[key]
            entry = dict(id=eid, asset=key, source="qd_"+uid, span_mm=patch.entry["span_mm"],
                         instruction=f"Draw a {label} on the {obj}.",
                         instruction_zh=f"在{obj_zh}上画{zh}。", attempts=[])
            for mode, rig, speed in [("legacy",legacy,1.), ("scan",patch,1.), ("slow",patch,.70)]:
                r = attempt(rig, strokes, speed)
                stats, points, dense = measure(probe, rig, strokes, r)
                why = reasons(stats, check)
                stats.update(mode=mode, failed=why)
                entry["attempts"].append(stats)
                print(eid,mode, np.round([stats[k] for k in ("peak_force_N","draw_in_band",
                      "coverage_075","coverage_015","speed_ratio","contact_to_skin_p95_mm")],4),why,flush=True)
                if mode=="legacy" or (mode=="scan" and why):
                    continue
                break
            target.pop("radius_m")
            target.update(shape=key, **dense)
            np.savez_compressed(OUT/"targets"/(eid+".npz"), **target)
            saved = record(OUT/"runs"/eid, patch, r, points, stats)
            if first is None:
                first = saved["qpos"][0].copy()
            else:
                np.testing.assert_array_equal(first,saved["qpos"][0])
            entry.update(role="diagnostic" if why else "demonstration", status="replayed",
                         frames=len(saved["action"]), selected=mode)
            report["episodes"].append(entry)
        model.cache_clear()
    write_json(OUT/"index.json",report)


def verify():
    data = json.loads((OUT/"index.json").read_text(encoding="utf8"))
    for key in data["ray_checks"]:
        patch = Patch(key)
        probe = RayProbe(model(patch,"nominal"))
        check = probe.check(patch.span)
        pair = []
        for entry in data["episodes"]:
            if key != entry["asset"]:
                continue
            folder = OUT/"runs"/entry["id"]
            r = load_episode(folder)
            replay_targets(r, r["action"], surface=patch)
            pair.append(r["qpos"][0])
            np.testing.assert_allclose(r["T_world_scan"][0], patch.T)
            np.testing.assert_allclose(r["ink_uv"][r["mark"]], patch.unwrap(r["contact_local"][r["mark"]]))
            with np.load(OUT/"targets"/(entry["id"]+".npz"), allow_pickle=False) as target:
                strokes = np.split(target["uv"],target["offsets"][1:-1])
                stats, points, dense = measure(probe,patch,strokes,r)
                for name, x in dense.items():
                    np.testing.assert_allclose(target[name],x)
                for name, x in stats.items():
                    np.testing.assert_allclose(entry["attempts"][-1][name],x)
                assert reasons(stats,check)==entry["attempts"][-1]["failed"]
            with np.load(folder/"ink.npz",allow_pickle=False) as ink:
                for name, x in points.items():
                    np.testing.assert_allclose(ink[name],x)
        assert len(pair)==2
        np.testing.assert_array_equal(*pair)
        print(key,"OK",flush=True)
        model.cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    if parser.parse_args().verify:
        verify()
    else:
        build()
