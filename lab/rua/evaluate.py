"""Action-only replay, matched controller comparisons and evaluation. No model or network access."""
import argparse, math
from pathlib import Path
from dataclasses import asdict
import numpy as np
from experiment import (DEST,CACHE,CASES,WIDTH,HEIGHT,TILT_TEST,RADIUS_MM,ROLL_LIMIT,MODEL,SPEED,
                        prompt,digest,read,dump,goal)
from station_live import Station,Invalid,box
from quality import sha_array
from band import Band,assess
from station import build,Layout
from teacher import seam_diagnostics,check_extra,save_layers
from rig import Setup,SUB,DT,DT_CMD
from physics import replay
from between import Limits
from paths import DRAW
from robot import F_MARK

def load_np(path):
    with np.load(path,allow_pickle=False) as f: return dict(f)

def raw_for(name,mode):
    # Empty client launches without a dispatched call do not count as physics attempts.
    valid=[]
    for f in CACHE.glob(f"{mode}_{name}_*"):
        if (f/"calls.json").is_file() and read(f/"calls.json"):
            valid.append(f)
    if len(valid)!=1:
        raise RuntimeError(f"Expected one started session for {mode} {name}, got {valid}")
    return valid[0]

def fixed_roll(paths):
    """Exact chart-arclength optimum over a continuous interval for piecewise linear strokes.
    For a moving window a linear segment contributes a piecewise-linear overlap.
    Vertical segments give point masses. A maximum occurs at an endpoint event.
    """
    mm=RADIUS_MM*np.pi/180
    radius=TILT_TEST*mm
    a=np.vstack([x[:-1] for x in paths])*1000
    b=np.vstack([x[1:] for x in paths])*1000
    length=np.linalg.norm(a-b,axis=1)
    lo,hi=np.sort(np.c_[a[:,0],b[:,0]],axis=1).T
    w=hi-lo
    cap=ROLL_LIMIT*mm
    grid=np.unique(np.clip(np.r_[lo-radius,lo+radius,hi-radius,hi+radius,-cap,cap],-cap,cap))
    def coverage(c):
        overlap=np.maximum(0.,np.minimum(hi,c+radius)-np.maximum(lo,c-radius))
        return (length*np.where(w<1e-10,np.abs(lo-c)<=radius+1.e-10,overlap/np.maximum(w,1.e-10))).sum()
    values=np.array(list(map(coverage,grid)))
    best=values.argmax()
    return dict(best_static_roll_deg=grid[best]/mm,best_static_length_fraction=values[best]/length.sum(),
                total_chart_length_mm=length.sum(),static_width_limit_mm=2*radius,
                centered_fraction=coverage(0.)/length.sum())

def inspect_junctions(state,plan,data):
    rows=state["segments"]
    seg=np.repeat(plan["stroke"],SUB)
    pts=data["contact_O"]
    endpoints=[]
    for i,path in enumerate(state["segments_m"]):
        k=np.flatnonzero(data["mark"] & (seg==i))
        for label,uv,t in [("start",path[0],0),("end",path[-1],-1)]:
            endpoints.append((i,label,np.array(uv),int(k[t]) if len(k) else None))
    pairs=[]
    for j,(p,side,u,i) in enumerate(endpoints):
        for q,other,v,k in endpoints[j+1:]:
            if np.linalg.norm(u-v)>1e-9: continue
            gap=1000*np.linalg.norm(pts[i]-pts[k]) if i is not None and k is not None else None
            pairs.append(dict(a=[p,side],b=[q,other],uv_mm=1000*u,gap_mm=gap,
                         roll_change_deg=abs(np.degrees(rows[q]["roll_rad"]-rows[p]["roll_rad"]))))
    return pairs

def verify(folder,state,plan,actions,data,other):
    assert len(actions["action"])==state["commands"]==len(plan["action"])
    assert state["physics_steps"]==len(data["fn"])==len(plan["action"])*SUB
    assert sha_array(plan["action"])==sha_array(actions["action"])==state["action_sha256"]
    assert other==state["violations"]
    assert all(np.array_equal(data[k],actions[k]) for k in ("final_qpos","final_qvel"))
    for k,sha in state["live_sha256"].items():
        assert sha_array(data[k])==sha,("replay differs",folder.name,k)
    return dict(verified=True,arrays=len(state["live_sha256"]),action_sha256=sha_array(plan["action"]),
                qpos_sha256=sha_array(data["qpos"]),force_sha256=sha_array(data["fn"]))

def episode(folder,save=True):
    params=read(folder/"params.json")
    name,mode=params["name"],params["mode"]
    control=mode=="replan"
    tag=mode+"_"+name
    state=read(folder/"state.json")
    plan=load_np(folder/"plan.npz")
    for old,new in [("depth_correction","correction"),("pen_axis","pen_axis_W"),("pen_goal","pen_goal_W")]:
        if old in plan:plan[new]=plan.pop(old)
    act=load_np(folder/"trace.npz")
    cfg,p,layout=Setup(**state["cfg"]),Band(),Layout(**state["layout"])
    m=build(cfg,p,layout)
    data,other=replay(m,act["initial"],act["action"])
    proof=verify(folder,state,plan,act,data,other)
    paths=[np.array(q) for q in state["original_m"]]
    parts=state["segments"]
    calls=read(folder/"calls.json")
    if not control:
        assert params["model"]==MODEL and params["prompt_sha256"]==digest(folder/"prompt.txt")
        assert (folder/"prompt.txt").read_text(encoding="utf8")==prompt(name,mode)
        assert all(a["end_step"]==b["begin_step"] for a,b in zip(calls,calls[1:]))
        assert calls[0]["begin_step"]==0 and calls[-1]["end_step"]==state["physics_steps"]
        assert all(c["begin_step"]==c["end_step"] for c in calls if c["error"])
        raw=[q for c in calls if not c["error"] and c["name"]=="paint" for q in c["arguments"]["strokes"]]
        assert len(raw)==len(paths) and all(np.array_equal(np.array(q)/1000,r) for q,r in zip(raw,paths))
        if mode=="manual":
            assert len(parts)==len(paths)
            assert all(abs(np.degrees(row["roll_rad"])-calls[row["paint_call"]-1]["arguments"]["roll_deg"])<1e-8
                       for row in parts)
        for c in calls:
            begin,end=c["begin_step"],c["end_step"]
            assert len(c["images"])==3 and all((folder/f).is_file() for f in c["images"])
            assert c["obs"]["segment_peak_N"]==round(float(data["fn"][begin:end].max(initial=0)),3)
            assert c["obs"]["segment_ink_ms"]==int(data["mark"][begin:end].sum()*2)
    if paths and state["finished"] and (plan["phase"]==DRAW).any():
        stats,ink,ref=assess(cfg,m,p,plan,data,other,paths)
        check_extra(stats,seam_diagnostics(plan,data,parts),Limits())
    else:
        uv=p.unwrap(data["contact_O"][data["mark"]])
        xyz,n,_=p.points(uv)
        ink=dict(uv=uv,xyz_O=xyz,normal_O=n,physics_step=np.flatnonzero(data["mark"]))
        ref={}
        stats=dict(failed=[state["stopped"] or ("no_path" if not paths else "no_return")],
                   peak_force_N=data["fn"].max(initial=0),duration_s=len(data["fn"])*DT,ink_steps=len(uv))
    planbox=box(1000*np.vstack(paths)) if paths else None
    inkbox=box(1000*ink["uv"])
    size_pass=bool(inkbox and inkbox["center_ok"] and inkbox["size_ok"])
    rolls=np.degrees([r["roll_rad"] for r in parts])
    junctions=inspect_junctions(state,plan,data) if paths else []
    stats.update(pen_segments=len(parts),distinct_rolls=len(set(rolls.round(4))),
           turns_between_segments=int((np.abs(np.diff(rolls))>1.e-6).sum()),
           requested_travel_deg=np.abs(np.diff(np.r_[0,rolls,0])).sum(),
           input_points=sum(map(len,paths)),rolls_deg=rolls,
           endpoint_pairs=junctions,chart_bound=fixed_roll(paths) if paths else None,
           commanded_box=planbox,ink_box=inkbox,finished=state["finished"],stopped=state["stopped"])
    stats.update(tool_calls=len(calls),paint_calls=sum(c["name"]=="paint" for c in calls),
                 rejected_calls=[dict(call=c["call"],reason=c["error"]) for c in calls if c["error"]])
    e=dict(id=tag,asset="bottle",category=name,mode=mode,raw=folder.name,instruction=goal(name),
           controller="per-stroke automatic" if mode!="manual" else "model-selected holder roll",
           source="matched controller" if control else MODEL,width_mm=WIDTH,layout=state["layout"],
           cfg=state["cfg"],parts=parts,spec=dict(arc_mm=WIDTH,height_mm=HEIGHT),
           metrics=stats,files={},limits=asdict(Limits()),speed=SPEED,
           failed=stats["failed"],physical_pass=not stats["failed"],layout_pass=size_pass,replay=proof)
    if not control:
        info=read(folder/"client.json")
        e["agent"]={k:info.get(k) for k in ["model_requested","auth","cli","exit_code","wall_seconds","usage","final"]}
        e["agent"]["prompt_sha256"]=params["prompt_sha256"]
    if save:
        directory=DEST/"episodes"/tag
        dest=directory/"entry.json"
        if dest.exists() and read(dest)["replay"]["action_sha256"]!=proof["action_sha256"]:
            raise RuntimeError("Will not overwrite a different run")
        target=dict(uv=np.vstack(paths) if paths else np.empty((0,2)),
                    offsets=np.cumsum([0]+list(map(len,paths))))
        save_layers(DEST,e,cfg,p,plan,data,ink,target,ref)
        dump(dest,e)
    print(tag, "physical",e["physical_pass"],e["failed"],"layout",size_pass,
          "duration",state["seconds"],"segments",len(parts),"turns",stats["turns_between_segments"],
          "rejected",len(stats["rejected_calls"]),"width/height/angle",
          [round(inkbox[k],2) for k in ("width_mm","height_mm","angle_deg")] if inkbox else None,
          "peak N",round(stats["peak_force_N"],3),flush=True)
    return e

def replan(name):
    """Preserve every accepted point, call group, pen lift and order. Replace the roll policy only."""
    from runagent import save_trace
    source=raw_for(name,"manual")
    assert (source/"state.json").exists()
    folder=CACHE/f"replan_{name}_1"
    if (folder/"state.json").exists():
        assert read(folder/"params.json")["source_trace"]==digest(source/"trace.npz")
        return folder
    folder.mkdir(parents=True,exist_ok=False)
    dump(folder/"params.json",dict(mode="replan",name=name,source=source.name,source_trace=digest(source/"trace.npz")))
    s=Station("assisted")
    calls=[]
    for row in read(source/"calls.json"):
        if row["error"] or row["name"]=="observe": continue
        s.call_no=row["call"]
        op=row["name"]
        args={k:v for k,v in row["arguments"].items() if k!="roll_deg"}
        begin=s.sim.i
        err=None
        try:
            if op=="pick_up":s.pick()
            elif op=="paint":s.paint(**args)
            elif op=="finish":s.finish()
        except Invalid as exc:
            err=str(exc)
        calls.append(dict(call=row["call"],name=op,arguments=args,begin_step=begin,
                          end_step=s.sim.i,obs=s.feedback(begin),error=err))
        if err or s.halt:break
    save_trace(s,folder)
    dump(folder/"calls.json",calls)
    if not s.halt and not any(r["error"] for r in calls):
        assert read(folder/"state.json")["original_m"]==read(source/"state.json")["original_m"]
    return folder

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("names",choices=CASES,nargs="+")
    p.add_argument("--mode",choices=["manual","assisted","replan","paired"],default="paired")
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    for name in args.names:
        for mode in (["manual","replan"] if args.mode=="paired" else [args.mode]):
            folder=replan(name) if mode=="replan" else raw_for(name,mode)
            episode(folder,save=not args.verify_only)
