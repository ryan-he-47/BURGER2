"""Descriptive checks after observing initial results. No changes to the live controller or scores."""
import json
from pathlib import Path
import numpy as np
from verify import arrays,read

BASE=Path(__file__).resolve().parents[2]/"output"/"rua_xyz"

def summary(root,name):
    folder=root/"evidence"/name
    calls=read(folder/"calls.json")
    moves=[c for c in calls if c["name"]=="move" and c["end_step"]>c["begin_step"]]
    state=read(folder/"state.json")
    f=arrays(folder/"sensors.npz")["normal_N"]
    ink=arrays(folder/"ink.npz")
    ix=ink["physics_step"]
    trace=arrays(folder/"trace.npz")
    tags=np.repeat(trace["call"],trace["executed_steps"])
    phases=np.repeat(trace["stage"],trace["executed_steps"])
    wet_phase=phases[ix]
    out={}
    if len(ix):
        bands=np.percentile(f[ix],[5,25,50,75,95])
        out["ink_force_q05_25_50_75_95_N"]=bands.tolist()
        out["step_count_by_phase"]={str(k):int((wet_phase==k).sum()) for k in np.unique(wet_phase)}
    out["nonzero_tilt_targets"]=sum(len(p)==5 and bool(np.linalg.norm(p[3:])>0) for c in moves for p in c["arguments"]["points"])
    out["admitted_moves"]=len(moves)
    out["rolls_deg"]=[c["arguments"]["roll_deg"] for c in calls if c["name"]=="turn" and not c["error"]]
    out["turns_after_last_ink"]=[c["call"] for c in calls if c["name"]=="turn" and not c["error"] and len(ix) and c["begin_step"]>ix[-1]]
    out["submitted_bins"]=sum(c["obs"]["F5"]["bins"] for c in calls if c["name"]!="force_log")
    out["transmitted_pairs"]=sum(len(c["obs"]["F5"]["N"]) for c in calls if c["name"]!="force_log")
    out["force_samples"]=len(f)
    out["recalled_pairs"]=sum(len(c["obs"]["F5"]["N"]) for c in calls if c["name"]=="force_log")
    out["trip_with_later_unreached_targets"]=[dict(call=t["call"],waypoint=t["waypoint"],fraction=t["fraction"],
        subsequent_vertices=len(calls[t["call"]-1]["arguments"]["points"])-t["waypoint"])
        for t in state["trips"] if calls[t["call"]-1]["name"]=="move"]
    # Keep only information visible at the end of a call. Assume the gripper centre
    # lies on an X-aligned axis. This is an observer's estimate, not an agent belief.
    out["first_static_radius_proxy"]=None
    for c in moves:
        o=c["obs"]
        if o.get("now_N",0)<.15 or o.get("interrupted"):continue
        r=np.linalg.norm(np.subtract(o["tip"][1:],o["hand_tcp"][1:]))-1.5
        out["first_static_radius_proxy"]=dict(call=c["call"],tip_mm=o["tip"],hand_tcp_mm=o["hand_tcp"],radial_proxy_mm=float(r),normal_N=o["now_N"])
        break
    out["first_ink_move"]=next((c["call"] for c in moves if c["obs"]["ink_ms"]),None)
    out["longest_move_s"]=max([.002*(c["end_step"]-c["begin_step"]) for c in moves],default=0.)
    out["max_uninterrupted_ink_within_one_move_s"]=0.
    for c in moves:
        wet=f[c["begin_step"]:c["end_step"]]>=.15
        edge=np.diff(np.r_[False,wet,False].astype(int))
        spans=np.flatnonzero(edge<0)-np.flatnonzero(edge>0)
        out["max_uninterrupted_ink_within_one_move_s"]=max(out["max_uninterrupted_ink_within_one_move_s"],float(spans.max(initial=0)*.002))
    if name=="eight" and len(ix):
        # Five ink bursts in this run. Pair the ten endpoints only when each is
        # the other's nearest endpoint and they belong to different bursts.
        split=np.split(np.arange(len(ix)),np.flatnonzero(np.diff(ix)>1)+1)
        ends=np.array([k for ids in split for k in (ids[0],ids[-1])])
        if len(ends)>2:
            p=ink["contact_O"][ends]*1000
            d=np.linalg.norm(p[:,None]-p[None],axis=2)
            np.fill_diagonal(d,np.inf)
            nearest=np.argmin(d,axis=1)
            out["infinity_bursts"]=len(split)
            out["mutual_endpoint_neighbors"]=[dict(endpoint_indices=[i,int(j)],steps=ix[ends[[i,j]]].tolist(),
                calls=tags[ix[ends[[i,j]]]].tolist(),distance_mm=float(d[i,j]))
                for i,j in enumerate(nearest) if j>i and nearest[j]==i and j//2!=i//2]
    return out

def build(root=BASE):
    result={r["id"]:summary(root,r["id"]) for r in read(root/"scores.json")}
    detail=dict(note="Exploratory descriptors after the first run. The proxy uses the first accepted move ending in ink contact. It assumes that the gripper centre lies on the axis of a circular cylinder parallel to world X. No agent estimate is observed. The endpoint diagnostic is specific to the infinity drawing. Distances use 3D contact centres on the moving object.",
                cases=result)
    (root/"audit/observations.json").write_text(json.dumps(detail,allow_nan=False,indent=2)+"\n",encoding="utf8")
    for n,x in result.items():
        proxy=x["first_static_radius_proxy"]
        print(n,x["rolls_deg"],x["nonzero_tilt_targets"],"tilted",x["transmitted_pairs"],"pairs",
            round(proxy["radial_proxy_mm"],2) if proxy else None,"mm from telemetry")
if __name__=="__main__":build()
