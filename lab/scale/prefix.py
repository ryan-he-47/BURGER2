"""Controlled tests. All four wrap widths use a common, frozen grasp."""
import hashlib
import numpy as np
from band import Band,trajectory
from rig import DEFAULTS, SUB, DT_CMD
from station import Layout,OUT
from tasks import read_json,write_json
from teacher import trial,replace

def wrap(w,fork=False):
    p=Band()
    cfg=replace(DEFAULTS["bottle"],grip_x=.04)
    src,tgt,strokes=trajectory(p,"fish",w)
    name="wrap_"+str(w)+("_fork" if fork else "")
    if fork:
        # Reverse subsequent paths, leave the first stroke and the global box exactly intact.
        src=dict(src,origin="counterfactual",order="later-strokes-reversed",
                 key_id=hashlib.sha256((src["key_id"]+"+reverse").encode()).hexdigest(),
                 provenance=dict(parent_id=src["key_id"],transform="reverse XY after stroke 0; discard timestamps"),
                 xy=[src["xy"][0]]+[s[::-1] for s in src["xy"][1:]],time_ms=None)
        strokes=[strokes[0]]+[s[::-1] for s in strokes[1:]]
        for key in ("uv","normal_O","xyz_O"):
            paths=np.split(tgt[key],tgt["offsets"][1:-1])
            tgt[key]=np.concatenate([paths[0]]+[s[::-1] for s in paths[1:]])
    return trial(OUT/"frozen",name,cfg,p,Layout(),src,tgt,strokes,dict(arc_mm=w))

def confirm():
    home=OUT/"frozen"/"episodes"
    dirs=[home/name for name in ("wrap_120","wrap_120_fork")]
    e,f=[read_json(p/"entry.json") for p in dirs]
    assert e["cfg"]==f["cfg"] and e["layout"]==f["layout"]
    paths=lambda row:[x for x in row["parts"] if not x["source_stroke"]]
    assert paths(e)==paths(f)
    cutoff=paths(e)[-1]["end_tick"]-1 # Last tick before the teacher requests a goal of the transfer to stroke 1.
    summary=dict(identical={},control_ticks=cutoff,duration_s=cutoff*DT_CMD,
                 end_exclusive=cutoff,period_s=DT_CMD,both_accepted=e["accepted"] and f["accepted"])
    for stem,keys,size in [("plan",("action","wrist","ref","normal","pen_goal_W","phase"),cutoff),
                          ("dynamics",("qpos","qvel","fn","contact_O","mark","ctrl"),cutoff*SUB)]:
        with np.load(dirs[0]/(stem+".npz")) as a, np.load(dirs[1]/(stem+".npz")) as b:
            for key in keys:
                np.testing.assert_array_equal(a[key][:size],b[key][:size])
                summary["identical"][key]=size
            if stem=="plan":
                assert not np.array_equal(a["action"][size:],b["action"][size:])
                summary.update(different_suffix=True)
    print(summary)
    write_json(OUT/"frozen"/"prefix.json",summary)

if __name__=="__main__":
    for w in (120,72,90,105):
        wrap(w)
        if w==120:
            wrap(w,True)
            confirm()
