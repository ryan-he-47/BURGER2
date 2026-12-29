"""Retry layout-only misses once at a lower speed, keeping the same task and thresholds.

A diagnostic control, never conflated with the default track distribution.
"""
import argparse
from pathlib import Path
import numpy as np
from rig import OUT, Setup
from tasks import read_json, write_json, condition, json_lines
from language import assemble
from view import load
from synthesize import Engine, brief, collect, SPEED

REDUCED = .34


def run(root, out):
    if out.resolve()==root.resolve():
        raise ValueError("Use a separate folder for retries")
    rows = []
    engines = {}
    for marker in sorted((root/"episodes").glob("*/entry.json")):
        old=read_json(marker)
        if old["mode"]!="track" or old["failed"]!=["layout"]:
            continue
        assert old["speed"]==SPEED and not old["accepted"] and old["replay"]["verified"]
        cfg = Setup(**old["cfg"])
        if cfg not in engines:
            engines[cfg]=Engine(cfg,out)
        spec=condition(old["asset"],old["category"],old["size"],old["position"])
        src=read_json(root/old["files"]["source"])
        e=engines[cfg].execute(spec,src,old["mode"],speed=REDUCED)
        assert e["id"]==old["id"] and Setup(**e["cfg"])==cfg
        target = load(old,"target",root)
        other = load(e,"target",out)
        for k in target:
            np.testing.assert_array_equal(target[k],other[k])
        if e.get("metrics"):
            assert e["metrics"]["init_sha256"]==old["metrics"]["init_sha256"]
        def stats(r):
            m=r.get("metrics",{})
            layout=m.get("layout",{})
            return dict(accepted=r["accepted"],failed=r["failed"],speed=r["speed"],
                        span_error_mm=layout.get("span_error_mm"),center_error_mm=layout.get("center_error_mm"),
                        seconds=m.get("duration_s"),peak_shift_mm=m.get("peak_shift_mm"),
                        replayed=r.get("replay",{}).get("verified",False))
        rows.append(dict(id=e["id"],original=stats(old),slower=stats(e)))
        json_lines(out/"paired.jsonl",rows)
        print(brief(e),flush=True)
    if rows:
        saved=collect(out)
        assert {e["id"] for e in saved}=={r["id"] for r in rows}
        assemble(out,free=out/"rewrites.jsonl")
    summary = dict(eligible=len(rows),rescued=sum(r["slower"]["accepted"] for r in rows),
                   first_pass_speed=SPEED,second_pass_speed=REDUCED,layout_only=True)
    write_json(out/"result.json",summary)
    print(summary)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=OUT)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    run(args.source,args.out or args.source/"retime")
