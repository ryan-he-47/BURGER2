"""Recreate each main episode from a raw source, without reading its actions until comparison."""
import argparse
from pathlib import Path
import numpy as np

from rig import OUT, DEFAULTS, Setup
from motion import run
from tasks import condition, curves, load_source, read_json, write_json
from synthesize import Engine, fingerprint, atomic, cache_matches
from quality import metrics, sha_array, poses


def compare(path, arrays):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files) != set(arrays):
            raise ValueError((path,set(z.files)^set(arrays)))
        for name,value in arrays.items():
            np.testing.assert_array_equal(z[name],value,err_msg=f"{path.name}/{name}")


def reproduce(asset, force=False):
    folder=OUT/"diagnostics"/"reproduction"
    engine = Engine(DEFAULTS[asset])
    p,m = engine.p,engine.m
    rows = []
    for episode in sorted((OUT/"episodes").glob(asset+"_*/entry.json")):
        r=read_json(episode)
        cfg=Setup(**r["cfg"])
        if cfg != engine.cfg:
            raise ValueError("scene mismatch")
        cat = r["category"]
        src = load_source(cat, r["source_id"] if r["source_origin"]=="quickdraw" else None)
        if src != read_json(OUT/r["files"]["source"]):
            raise ValueError("source changed")
        spec=condition(asset,cat,r["size"],r["position"])
        tgt,strokes=curves(p,src,spec)
        verify_at=folder/(r["id"]+".json")
        key=fingerprint(cfg,src,spec,r["mode"],r["speed"])
        if not force and verify_at.exists() and cache_matches(r,OUT,key):
            prior=read_json(verify_at)
            if (prior.get("code")==key and prior["original"]==r["fingerprint"]
                    and prior["actions"]==r["replay"]["action_sha256"] and
                    prior["state"]==r["replay"]["qpos_sha256"] and prior["metrics_match"]
                    and prior["all_arrays_equal"] and prior["id"]==r["id"]):
                rows.append(prior)
                continue
        plan,a,other=run(cfg,p,m,strokes,speed=r["speed"],mode=r["mode"])
        stat,ink,reference=metrics(m,cfg,p,engine.probe,engine.check,strokes,spec,plan,a,other)
        if stat!=r["metrics"]:
            raise ValueError({k:(v,r["metrics"].get(k)) for k,v in stat.items() if v!=r["metrics"].get(k)})
        for name,data in dict(plan=plan,poses=poses(cfg,p,plan,a),ink=ink,target=tgt,reference=reference,
                             dynamics={k:v for k,v in a.items() if k not in ("T_WO","T_WH")}).items():
            compare(OUT/r["files"][name],data)
        row = dict(id=r["id"],code=key,original=r["fingerprint"],actions=sha_array(plan["action"]),
                   state=sha_array(a["qpos"]),metrics_match=True,all_arrays_equal=True)
        atomic(verify_at,row)
        rows.append(row)
        if len(rows)%10==0:
            print(asset,len(rows),flush=True)
    write_json(folder.parent/f"reproduced_{asset}.json",dict(count=len(rows),verified=rows))
    print(asset,len(rows),"reproduced",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("asset",choices=DEFAULTS)
    cli.add_argument("--force",action="store_true",help="Ignore previous reconstruction receipts")
    args=cli.parse_args()
    reproduce(args.asset,args.force)
