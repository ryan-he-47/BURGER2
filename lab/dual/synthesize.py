"""Resumable physics-first build. Each file set is committed with entry.json last."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import monotonic
import numpy as np
import mujoco as mj

from rig import OUT, DEFAULTS, Patch, scene, DT_CMD, SUB, ROOT
from motion import run
from tasks import scenarios, load_source, task_id, read_json, write_json, json_lines, curves
from quality import certify, metrics, poses
from robot import model
from scan_rig import RayProbe

SPEED = .52
FORMAT_VERSION = "dual-0.3.0"


def fingerprint(cfg, src, spec, mode, speed):
    h = hashlib.sha256()
    for f in ("rig", "motion", "physics", "quality", "tasks"):
        h.update(Path(__file__).with_name(f+".py").read_bytes())
    h.update(json.dumps([FORMAT_VERSION, asdict(cfg), src, spec, mode, speed, mj.__version__],
                        sort_keys=True).encode())
    return h.hexdigest()


def atomic(path, obj):
    tmp = path.with_suffix(".json.part")
    write_json(tmp, obj)
    tmp.replace(path)


def cache_matches(entry, out, stamp):
    """Accept refreshed code only if reproduce.py already proved this exact run identical."""
    if not all((out/q).is_file() for q in entry["files"].values()):
        return False
    if entry.get("fingerprint")==stamp:
        return True
    proof_file=out/"diagnostics/reproduction"/(entry["id"]+".json")
    if not proof_file.is_file():
        return False
    proof=read_json(proof_file)
    replay=entry.get("replay",{})
    return (proof["id"]==entry["id"] and proof["code"]==stamp
            and proof["original"]==entry.get("fingerprint") and proof["metrics_match"]
            and proof["all_arrays_equal"] and replay.get("verified",False)
            and proof["actions"]==replay["action_sha256"] and proof["state"]==replay["qpos_sha256"])


class Engine:
    def __init__(self, cfg, out=OUT):
        self.cfg = cfg
        self.p = Patch(cfg.asset)
        self.m = scene(cfg, self.p)
        self.probe = RayProbe(model(self.p, "nominal"))
        self.check = self.probe.check(self.p.span)
        self.out = out

    def execute(self, spec, src, mode, *, speed=SPEED, resume=True):
        cfg, p, m, out = self.cfg, self.p, self.m, self.out
        eid = task_id(spec, src, mode)
        folder = out/"episodes"/eid
        marker = folder/"entry.json"
        stamp = fingerprint(cfg, src, spec, mode, speed)
        if resume and marker.exists():
            entry = read_json(marker)
            if cache_matches(entry,out,stamp):
                return entry
        folder.mkdir(exist_ok=True, parents=True)
        key = src["key_id"]
        source = out/"sources"/f"{key}.json"
        target = out/"targets"/(task_id(spec, src, "surface")+".npz")
        target.parent.mkdir(exist_ok=True, parents=True)
        if source.exists() and read_json(source) != src:
            raise ValueError("source identifier collision")
        if not source.exists():
            atomic(source, src)
        files = dict(source=source.relative_to(out).as_posix())
        entry = dict(id=eid, **{k: spec[k] for k in ("asset", "category", "position", "size", "frame")},
                     source_id=key, mode=mode, accepted=False, files=files, fingerprint=stamp,
                     source_origin=src["origin"], format=FORMAT_VERSION, mujoco=mj.__version__,
                     cfg=asdict(cfg), speed=speed, field=self.check, dt_cmd=DT_CMD)
        try:
            tgt, strokes = curves(p, src, spec)
            np.savez_compressed(target, **tgt)
            files["target"] = target.relative_to(out).as_posix()
            plan, a, violations = run(cfg, p, m, strokes, speed=speed, mode=mode)
            proof = certify(m, plan, a, violations)
            entry["replay"] = proof
            s, ink, dense = metrics(m, cfg, p, self.probe, self.check, strokes, spec, plan, a, violations)
            entry.update(metrics=s, failed=s["failed"], accepted=not s["failed"] and mode!="frozen_pen",
                         negative_control=mode=="frozen_pen")
            layers = dict(plan=plan, poses=poses(cfg, p, plan, a), ink=ink, reference=dense,
                          dynamics={k:v for k,v in a.items() if k not in ("T_WO", "T_WH")})
            for name, arrays in layers.items():
                dest = folder/(name+".npz")
                np.savez_compressed(dest, **arrays)
                files[name] = dest.relative_to(out).as_posix()
        except ValueError as exc:
            entry.update(accepted=False, failed=["execution"], error=str(exc))
        atomic(marker, entry)
        return entry


def brief(entry):
    s = entry.get("metrics", {})
    nums = " ".join(f"{s[k]:.3f}" for k in ("coverage_075", "excess_075", "peak_shift_mm",
        "peak_slip_deg", "peak_force_N", "ink_roll_deg", "arm_speed_ratio") if s.get(k) is not None)
    return f"{entry['id'][:-11]} {nums} {','.join(entry['failed']) or 'PASS'} {entry.get('error','')}"


def collect(out=OUT):
    rows = [read_json(f) for f in sorted((out/"episodes").glob("*/entry.json"))]
    inits = {}
    for r in rows:
        if r.get("replay"):
            v = r["metrics"]["init_sha256"]
            key = r["asset"]
            assert inits.setdefault(key, v) == v
        assert not r["accepted"] or (r["replay"]["verified"] and not r["failed"] and r["mode"]!="frozen_pen")
    cols = "id asset category position size frame source_id source_origin mode accepted failed".split()
    json_lines(out/"tasks.jsonl", ({k:r[k] for k in cols} for r in rows))
    summary = dict(total=len(rows), accepted=sum(r["accepted"] for r in rows), common_init=inits,
                   replays=sum(bool(r.get("replay")) for r in rows))
    atomic(out/"index.json", {**summary, "episodes":[r["id"] for r in rows]})
    flat = []
    for r in rows:
        metrics_row = r.get("metrics", {})
        d = {**{k:r[k] for k in cols}, **metrics_row, **metrics_row.get("layout",{})}
        d.pop("layout", None)
        d["failed"] = ",".join(r["failed"])
        flat.append(d)
    with (out/"metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for d in flat for k in d)))
        w.writeheader()
        w.writerows(flat)
    print(f"Indexed {len(rows)} episodes | {summary['replays']} replayed | {summary['accepted']} passed")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("pilot", "grid", "control", "variety", "collect"))
    parser.add_argument("--asset", choices=DEFAULTS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    if args.group == "collect":
        collect(args.out)
        return
    eng = None
    time = monotonic()
    for i, (spec, mode) in enumerate(scenarios(args.group)):
        if args.asset and args.asset != spec["asset"]:
            continue
        if eng is None or eng.p.key != spec["asset"]:
            eng = Engine(DEFAULTS[spec["asset"]], args.out)
        result = eng.execute(spec, load_source(spec["category"]), mode, resume=not args.rerun)
        print(i+1, round(monotonic()-time, 1), brief(result), flush=True)
    if not args.asset:
        collect(args.out)


if __name__ == "__main__":
    main()
