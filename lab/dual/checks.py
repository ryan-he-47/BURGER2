"""Cross-check the delivered experiments, independent of in-memory controller state.

Run from lab/dual/run.ps1 checks --full. The main and diagnostic strata here
describe a fixed experiment. For a new manifest use batch --pack or policy verify.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from rig import ROOT, OUT, DT, SUB, DT_CMD, Setup
from robot import F_MARK, F_MAX
from paths import DRAW
from tasks import read_json, load_source, condition, scenarios, task_id
from synthesize import atomic, fingerprint
from quality import sha_array
from policy import OBS, ACTION, KEYS, state, FPS
from language import signature, audit, parse_records, LEX, FAMILY_NAMES
from report import records
from view import load


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_assets():
    files = {}
    for folder in (ROOT/"assets/panda_visual", ROOT/"pilot/third_party/panda"):
        for key,oid in read_json(folder/"sources.json").items():
            b=(folder/key).read_bytes()
            assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==oid, key
            files[(folder/key).relative_to(ROOT).as_posix()] = hashlib.sha256(b).hexdigest()
    folder=ROOT/"assets/scans"
    manifest=read_json(folder/"manifest.json")
    for key in ("bottle","ycb_apple"):
        file=folder/manifest[key]["file"]
        h=digest(file)
        assert file.stat().st_size == manifest[key]["size"] and h==manifest[key]["sha256"]
        files[file.relative_to(ROOT).as_posix()]=h
    return files


@lru_cache(None)
def original(category, source_id, kind):
    return load_source(category, source_id if kind == "quickdraw" else None)


def assert_source(root, e):
    if e["frame"] == "bottle_arc_v1":
        assert load_source("fish")["key_id"] == e["source_id"]
        return
    src = read_json(root/e["files"]["source"])
    assert e["category"] == src["category"] and e["source_id"] == src["key_id"]
    if e["source_origin"] == "manifest-svg":
        path = Path(__file__).parent/"motifs"/src["provenance"]["file"]
        assert digest(path) == src["key_id"]
    else:
        assert src == original(e["category"],e["source_id"],e["source_origin"])
    if root == OUT:
        r = read_json(OUT/"diagnostics/reproduction"/(e["id"]+".json"))
        spec = condition(e["asset"],e["category"],e["size"],e["position"])
        assert r["code"] == fingerprint(Setup(**e["cfg"]),src,spec,e["mode"],e["speed"])
        assert r["id"] == e["id"]
        assert r["original"] == e["fingerprint"] and r["metrics_match"] and r["all_arrays_equal"]
        assert r["actions"] == e["replay"]["action_sha256"] and r["state"] == e["replay"]["qpos_sha256"]


def inspect_episode(root, e):
    assert e["replay"]["verified"] and e["id"] == (root/e["files"]["plan"]).parent.name
    assert all((root/f).is_file() and (root/f).resolve().is_relative_to(root.resolve()) for f in e["files"].values())
    assert_source(root,e)
    p, a, t, g, ink, ref = (load(e,k,root) for k in ("plan","dynamics","target","poses","ink","reference"))
    proof, m = e["replay"], e["metrics"]
    assert e["failed"] == m["failed"] and e["accepted"] == (not m["failed"] and e["mode"] != "frozen_pen")
    assert sha_array(p["action"]) == proof["action_sha256"]
    assert sha_array(a["qpos"]) == proof["qpos_sha256"] and sha_array(a["fn"]) == proof["force_sha256"]
    assert sha_array(a["qpos"][0]) == m["init_sha256"]
    n = len(p["action"])
    assert n == m["frames"] and p["action"].shape == (n,15) and p["action"].dtype==np.float32
    assert len(a["qpos"]) == len(g["T_WO"]) == n*SUB and len(g["T_WO_nominal"]) == n
    assert a["dt"] == DT and a["sub"] == SUB
    np.testing.assert_allclose(g["command_time_s"],np.arange(n)*DT_CMD,atol=1e-12,rtol=0)
    np.testing.assert_allclose(g["physics_time_s"],np.arange(n*SUB)*DT,atol=1e-12,rtol=0)
    wo = g["T_WO"]
    np.testing.assert_allclose(wo[:,:3,3],a["qpos"][:,17:20],atol=1e-11,rtol=0)
    np.testing.assert_allclose(g["T_WH"]@g["T_HO"],wo,atol=1e-11,rtol=0)
    np.testing.assert_array_equal(a["mark"],a["fn"]>=F_MARK)
    j = np.flatnonzero(a["mark"])
    np.testing.assert_array_equal(ink["physics_step"],j)
    np.testing.assert_allclose(np.einsum("nij,nj->ni",wo[j,:3,:3],a["contact_O"][j])+wo[j,:3,3],
                               a["contact_W"][j],atol=1e-11,rtol=0)
    assert m["ink_steps"] == len(j) == len(ink["uv"]) == len(ink["xyz_O"])
    assert int(t["offsets"][-1]) == len(t["uv"]) and t["offsets"][0] == 0
    assert len(t["offsets"]) == len(ref["dense_offsets"])
    assert str(t["frame"]) == e["frame"]
    if e["frame"] != "bottle_arc_v1":
        from build import SIZES, POS
        np.testing.assert_allclose(t["center_m"],POS[e["position"]]*t["patch_span_m"],atol=1e-12)
        assert np.isclose(t["span_m"],SIZES[e["size"]]*t["patch_span_m"])
    draw = np.repeat(p["phase"]==DRAW,SUB)
    f = a["fn"][draw]
    assert a["fn"].max() == m["peak_force_N"] and ((f>=F_MARK)&(f<=F_MAX)).mean() == m["draw_in_band"]
    xyz, drawn = ref["dense_xyz_O"], ink["xyz_O"]
    distance = cKDTree(drawn).query(xyz)[0]
    cov = np.average(distance<=.00075,weights=ref["dense_weights_m"])
    assert abs(cov-m["coverage_075"]) < 1e-12
    if len(drawn):
        _, cells = np.unique(np.floor(drawn/.0002).astype(np.int64),axis=0,return_index=True)
        excess = (cKDTree(xyz).query(drawn[cells])[0]>.00075).mean()
        assert abs(excess-m["excess_075"]) < 1e-12
    if e["accepted"]:
        assert not a["forbidden"].any() and not a["clipped"].any() and m["release_ok"]
        assert m["minimum_com_lift_mm"] >= 85 and m["peak_shift_mm"]<=3 and m["peak_slip_deg"]<=4
        assert m["layout"]["clean_layout"] and cov >= .95 and m["excess_075"]<=.05
        assert m["draw_in_band"]>=.98 and m["peak_force_N"]<=F_MAX
    return dict(ticks=n, stamps=len(j), state_sha256=sha_array(state(a)))


def check_labels(root, entries):
    rows = lines(root/"tasks.jsonl")
    ids = [e["id"] for e in entries]
    index = read_json(root/"index.json")
    assert ids == index["episodes"] == [r["id"] for r in rows]
    for e,row in zip(entries,rows):
        assert all(e[k]==v for k,v in row.items())
    with (root/"metrics.csv").open(encoding="utf-8-sig",newline="") as f:
        flat = list(csv.DictReader(f))
    assert [d["id"] for d in flat]==ids
    for r, e in zip(flat,entries):
        assert float(r["coverage_075"]) == e["metrics"]["coverage_075"]
    tasks,bad = parse_records(rows,LEX)
    lookup = {r.id:r for r in tasks}
    meta = {e["id"]:e for e in entries}
    base = root/"language"
    stat = read_json(base/"stats.json")
    primary = lines(base/"labels.jsonl")
    controls = lines(base/"controls.jsonl")
    free = lines(base/"paraphrases.jsonl")
    assert len(primary) == stat["primary_labels"] and len(controls) == stat["control_labels"]
    for pool,track in [(primary,True),(controls,False),(free,True)]:
        for r in pool:
            target = meta[r["id"]]
            assert target["accepted"] and (target["mode"]=="track")==track
            assert r["source_id"] == target["source_id"] and signature(r)==signature(target)
            assert r["frame"] == target["frame"] and r["score_size"] and r["score_position"]
            assert not audit(r["text"],r["lang"],lookup[r["id"]])
    assert {r["id"] for r in bad_as_rows(base)} == {t.id for t in bad}
    all_ids,by_task,same = set(),defaultdict(dict),{}
    for r in primary + controls:
        assert r["label_id"] not in all_ids
        all_ids.add(r["label_id"])
        key = (r["lang"],r["family"])
        assert key not in by_task[r["id"]]
        by_task[r["id"]][key] = r["text"]
    want = {(k,x) for k,v in FAMILY_NAMES.items() for x in v}
    assert set(lookup) == set(by_task)
    for k,v in by_task.items():
        assert set(v) == want and same.setdefault(signature(meta[k]),v) == v
    assert len(same)==stat["distinct_meanings"]
    checks = lines(base/"action_checks.jsonl")
    assert len(checks)==stat["action_contrasts"]==stat["correct_contrasts"] and all(r["correct"] for r in checks)
    rewrites = lines(base/"paraphrase_checks.jsonl")
    assert len(rewrites)==stat["free_proposed"] and len(free)==stat["free_pass_rules"]
    assert Counter((r["id"],r["text"]) for r in rewrites if not r["problems"]) == Counter((r["id"],r["text"]) for r in free)
    assert {r["id"] for r in lines(base/"review.jsonl")}==set(lookup)
    return primary


def bad_as_rows(base):
    for r in lines(base/"rejected.jsonl"):
        assert r["use_as_positive"] is False
        yield r


def check_dataset(root, dest, entries, labels, measurements):
    folder = root/dest
    proof = read_json(folder/"verified.json")
    mapping = read_json(folder/"mapping.json")
    info = read_json(folder/"lerobot/meta/info.json")
    assert set(info["features"]) == {*KEYS.values(),"observation.state","action","timestamp",
                                     "frame_index","episode_index","index","task_index"}
    assert info["features"]["observation.state"]["names"] == OBS == proof["state_names"]
    assert info["features"]["action"]["names"] == ACTION == proof["action_names"]
    assert all(info["features"][k]["shape"] == [240,320,3] for k in KEYS.values())
    assert proof["matched_pixels"] and not proof["oracle_fields"] and proof["fps"] == info["fps"] == FPS
    assert proof["episodes"] == len(mapping) == proof["action_only_physics_replays"] == info["total_episodes"]
    assert proof["frames"] == sum(r["n"] for r in mapping) == info["total_frames"]
    assert proof["rgb_images"] == 2*proof["frames"]
    assert info["total_tasks"] == len({r["task"] for r in mapping})
    ids = [e["id"] for e in entries if e["accepted"] and e["mode"]=="track"]
    if dest=="full":
        assert ids == [r["id"] for r in mapping]
    valid = {(l["id"],l["text"],l["family"]) for l in labels if l["lang"]=="en"}
    prefixes = read_json(folder/"emitted_prefixes.json")
    assert len(prefixes)==len(mapping) and len({r["id"] for r in mapping})==len(mapping)
    if (folder/"raw_prefixes.json").is_file():
        assert prefixes == read_json(folder/"raw_prefixes.json")
    for i,(r,c) in enumerate(zip(mapping,prefixes)):
        assert r["episode_index"] == i and r["id"] in ids and r["id"] == c["id"]
        assert (r["id"],r["task"],r["family"]) in valid
        proof_row = measurements[r["id"]]
        assert r["sensor_hash"] == proof_row["state_sha256"] and r["n"] == proof_row["ticks"]
        assert c["prefix_frames"] == proof["shared_prefix_frames"]
        assert all(c[cam]["max_levels"]<=1 for cam in KEYS)
    return dict(episodes=len(mapping),tasks=info["total_tasks"],frames=proof["frames"],
                rgb_images=proof["rgb_images"],verified_sha256=digest(folder/"verified.json"),
                mapping_sha256=digest(folder/"mapping.json"))


def check_movies():
    import av
    result = {}
    for name in ("wrap_fish_120mm","ycb_apple_worm_track","bottle_fish_track"):
        root = OUT/"band/selected" if name.startswith("wrap") else OUT
        path = OUT/"demo"/(name+".mp4")
        meta = read_json(path.with_suffix(".json"))
        src = read_json(root/"episodes"/meta["id"]/"entry.json")
        assert src["accepted"] and src["replay"] == meta["source_sha256"]
        assert meta["physics_dt_s"]==DT and meta.get("first_physics_step",0)==0
        assert meta["frames"]==len(range(0,src["metrics"]["frames"]*SUB,meta["stride"]))
        with av.open(str(path)) as video:
            assert len(video.streams.video)==1 and len(video.streams.audio)==0
            stream = video.streams.video[0]
            assert (stream.width,stream.height)==(1600,900) and stream.average_rate==meta["fps"]==25
            count = 0
            for frame in video.decode(stream):
                assert frame.pts * frame.time_base * meta["fps"] == count and not frame.is_corrupt
                count += 1
            assert count == meta["frames"]
            result[name] = dict(frames=count,seconds=count/meta["fps"],sha256=digest(path),
                                source_id=src["id"],rate=meta["fps"]*DT*meta["stride"])
    return result


def check_retries(root,entries,full):
    folder=root/"retime"
    old={e["id"]:e for e in entries if e["mode"]=="track" and e["failed"]==["layout"]}
    paired=lines(folder/"paired.jsonl")
    assert len(paired)==len(old) and {r["id"] for r in paired}==set(old)
    measurements={}
    for r in paired:
        a=old[r["id"]]
        b=read_json(folder/"episodes"/r["id"]/"entry.json")
        measurements[b["id"]]=inspect_episode(folder,b)
        assert Setup(**a["cfg"])==Setup(**b["cfg"]) and b["speed"]<a["speed"]
        assert a["metrics"]["init_sha256"]==b["metrics"]["init_sha256"]
        new_target=load(b,"target",folder)
        for k,v in load(a,"target",root).items():
            np.testing.assert_array_equal(v, new_target[k])
        for entry, side in ((a,r["original"]),(b,r["slower"])):
            assert side["replayed"] and side["accepted"]==entry["accepted"] and side["speed"]==entry["speed"]
            assert side["span_error_mm"]==entry["metrics"]["layout"]["span_error_mm"]
    stats=read_json(folder/"result.json")
    assert stats["eligible"]==len(old) and stats["rescued"]==sum(r["slower"]["accepted"] for r in paired)
    if full and stats["rescued"]:
        retries=records(folder)
        labels=check_labels(folder,retries)
        stats["package"]=check_dataset(folder,"full",retries,labels,measurements)
    return stats


def main(full):
    if not __debug__:
        raise RuntimeError("Run checks without -O")
    sample = OUT/"manifest_demo"
    fixed = OUT/"band"
    chosen = fixed/"selected"
    folders = [OUT,sample,fixed,chosen,*sorted((OUT/"side").glob("roll_*"))]
    data = {k:records(k) for k in folders}
    assert len(data[OUT])==152 and len(data[sample])==4 and len(folders)==8
    assert all(len(data[x])==12 for x in folders[2:])
    expected = {task_id(spec,load_source(spec["category"]),mode)
                for suite in ("pilot","grid","variety","control") for spec,mode in scenarios(suite)}
    assert expected=={e["id"] for e in data[OUT]}
    result = {"verified":False,"groups":{},"datasets":{}}
    result["input_sha256"]=check_assets()
    for root,entries in data.items():
        stats = {}
        for e in entries:
            try:
                stats[e["id"]] = inspect_episode(root,e)
            except Exception as exc:
                raise RuntimeError(f"Check failed in {root}, {e['id']}") from exc
        key = root.relative_to(OUT).as_posix() if root!=OUT else "main"
        result["groups"][key] = dict(count=len(entries),passed=sum(e["accepted"] for e in entries),
                   action_frames=sum(row["ticks"] for row in stats.values()),
                   marked_steps=sum(row["stamps"] for row in stats.values()))
        print("Checked",key,len(entries),flush=True)
        if root in (OUT,sample):
            labels = check_labels(root,entries)
            for dest in (("sample","full") if root==OUT else ("full",)):
                if full or dest=="sample":
                    result["datasets"][key+"/"+dest] = check_dataset(root,dest,entries,labels,stats)
    from resample import pick
    replica=OUT/"resample"
    chosen_sources=pick()
    assert read_json(replica/"selection.json")["originals"]==chosen_sources
    entries=records(replica)
    assert len(entries)==len(chosen_sources)*2==40
    assert {(e["asset"],e["source_id"]) for e in entries}=={
        (a,s["source_id"]) for a in ("bottle","ycb_apple") for s in chosen_sources}
    for e in entries:
        inspect_episode(replica,e)
        assert e["size"]=="medium" and e["position"]=="center" and e["mode"]=="track"
    check_labels(replica,entries)
    r=read_json(replica/"result.json")
    assert r["accepted"]==sum(e["accepted"] for e in entries)
    result["resample"]={k:v for k,v in r.items() if k!="sources"}
    result["retime"]={k:check_retries(folder,group,full) for k,folder,group in (
        ("main",OUT,data[OUT]), ("resample",replica,entries))}
    # Paired runs really use the same fish, geometry, motion strategy and initial state.
    for a,b in zip(data[fixed],data[chosen]):
        assert a["id"]==b["id"] and a["metrics"]["init_sha256"]==b["metrics"]["init_sha256"]
        assert a["source_id"]==b["source_id"] and a["mode"]==b["mode"]
        expected_grasp = read_json(chosen/f"grasp_{a['width_mm']:g}.json")["selected"]
        assert expected_grasp["x_mm"]==b["cfg"]["grip_x"]*1000
        np.testing.assert_array_equal(load(a,"target",fixed)["uv"],load(b,"target",chosen)["uv"])
        if a["cfg"]==b["cfg"]:
            assert a["replay"]==b["replay"] and a["metrics"]==b["metrics"]
    paired = lines(OUT/"diagnostics/stress.jsonl")
    assert len(paired)==len({(r["asset"],r["test"]) for r in paired})==18
    for row in paired:
        if row["test"] in ("open_jaws","very_slippery"):
            assert row["draw_mark_ratio"]==0 and row["com_lift_min_mm"]<10
    result["stress_trials"] = len(paired)
    result["clips"] = check_movies()
    result["reproduced_main"] = len(data[OUT])
    result["labels"] = read_json(OUT/"language/stats.json")
    result["verified"] = True
    result["full"] = full
    atomic(OUT/("audit.json" if full else "audit_sample.json"),result)
    print("Passed", list(result["datasets"]),len(result["clips"]),"videos")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true")
    main(parser.parse_args().full)
