"""Action-only replay including short ramps. The bottle chart enters only post-hoc scoring."""
import argparse
from dataclasses import asdict
import numpy as np
from rig import Setup,DT,SUB,ARM
from station import Layout,build
from physics import Physics,slip
from quality import hom,sha_array
from robot import F_MARK,SPEED_LIMIT
from band import Band
from station_live import box
from xyz_station import force_log
from xyz_spec import CASES,CACHE,OUT,MODEL,MAX_POINTS,MAX_CALLS,TRIP_N,HARD_N,LIFT_MM,read,dump,digest,prompt,task
from xyz_images import ink_layer

def load(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)

def raw_folder(name):
    started=[f for f in CACHE.glob("xyz_"+name+"_*") if (f/"calls.json").is_file() and read(f/"calls.json")]
    if len(started)!=1:raise ValueError(f"Expected exactly one started trial for {name}: {started}")
    return started[0]

def replay_action(m,tr,state):
    act=tr["action"]
    lengths=tr["executed_steps"]
    assert sha_array(act)==state["action_sha256"] and sha_array(lengths)==state["step_sha256"]
    assert len(lengths)==len(act)==state["commands"]
    assert lengths.sum()==state["steps"] and np.all((lengths>0)&(lengths<=SUB))
    sim=Physics(m,tr["initial"],len(act))
    for q,n in zip(act,lengths):
        # Timings and joint targets are the only inputs. No controller, contact feedback or model.
        sim.tick(q.astype(float),max_steps=int(n))
    sim.a={k:v[:sim.i] for k,v in sim.a.items()}
    data=sim.finish()
    for k,v in state["live_sha256"].items():assert sha_array(data[k])==v,k
    assert all(np.array_equal(data[k],tr[k]) for k in ("final_qpos","final_qvel"))
    assert sim.violations==state["collisions"]
    proof=dict(verified=True,live_arrays=len(state["live_sha256"]),action_sha256=sha_array(act),
               qpos_sha256=sha_array(data["qpos"]),force_sha256=sha_array(data["fn"]),
               step_sha256=sha_array(lengths))
    return data,proof

def validate_calls(tr,state,data,calls):
    assert len(calls)<=MAX_CALLS and calls[0]["begin_step"]==0
    assert calls[-1]["end_step"]==state["steps"]
    assert all(a["end_step"]==b["begin_step"] for a,b in zip(calls,calls[1:]))
    stage=np.repeat(tr["stage"],tr["executed_steps"])
    cmd=np.repeat(np.arange(len(tr["stage"])),tr["executed_steps"])
    tags=tr["call"][cmd]
    f=data["fn"]
    for i,c in enumerate(calls,1):
        a,b=c["begin_step"],c["end_step"]
        o=c["obs"]
        assert c["call"]==i and (tags[a:b]==i).all()
        if c["error"] or c["name"] in ("observe","force_log"):assert a==b
        if c["name"]=="force_log" and not c["error"]:
            history=calls[c["arguments"]["call"]-1]
            assert o["F5"]==history["obs"]["F5"]
            assert o["interrupted"]==history["obs"].get("interrupted")
            continue
        assert o["F5"]==force_log(f[a:b])
        assert o["peak_N"]==round(float(f[a:b].max(initial=0)),3)
        assert o["ink_ms"]==int(2*data["mark"][a:b].sum())
        assert not set(o).intersection(("radius","surface","uv","ink_min_uv_mm","ink_max_uv_mm","last_ink_uv_mm","mesh","object_pose"))
    trips=[]
    trigger_steps={event["step"] for event in state["trips"]}
    assert set((np.cumsum(tr["executed_steps"])[tr["executed_steps"]<SUB]-1).tolist())<=trigger_steps
    assert set(np.flatnonzero(np.isin(stage,["move","withdraw"]) & (f>TRIP_N)))==trigger_steps
    for event in state["trips"]:
        i=event["step"]
        c=calls[event["call"]-1]
        j=c["end_step"]
        a=c["begin_step"]
        assert f[i]>TRIP_N and np.all(f[a:i]<=TRIP_N)
        assert c["obs"]["interrupted"]==event and event["discarded"]
        assert stage[i] in ("move","withdraw") and int(tr["waypoint"][cmd[i]])==event["waypoint"]
        if not state["stop"] or event["free"]:
            assert i+1<j and stage[i+1]=="safety_lift"
            assert np.isin(stage[i+1:j],["safety_lift","safety_settle"]).all()
            assert j==event["end_step"] and (event["free"]==(f[j-1]<.01))
            h=np.subtract(event["after_lift"],event["interrupted_goal"])
            assert np.allclose(h,[0,0,LIFT_MM,0,0],atol=.002)
        later=np.flatnonzero((np.arange(len(f))>=j)&(stage=="move")&data["mark"])
        next_move=next((v["call"] for v in calls[event["call"]:] if v["name"]=="move" and not v["error"]),None)
        k=int(later[0]) if len(later) else None
        trips.append(dict(**event,trigger_sample=int(cmd[i]),next_physics_step_stage=stage[i+1] if i+1<j else None,
            first_ink_later_move_call=int(tags[k]) if k is not None else None,next_move_call=next_move,
            first_ink_later_step=k,first_ink_gap_mm=float(1000*np.linalg.norm(data["contact_O"][k]-data["contact_O"][i])) if k is not None else None,
            post_trip_peak_N=float(f[i:j].max()),duration_above_ms=int((f[i:j]>TRIP_N).sum()*2)))
    return stage,trips

def score(cfg,m,tr,state,d,ink,stage,trips,calls):
    uv=ink["uv"]*1000
    b=box(uv)
    f=d["fn"]
    mark=d["mark"]
    cut=np.diff(np.r_[False,mark,False].astype(int))
    bursts=np.flatnonzero(cut<0)-np.flatnonzero(cut>0)
    motion=np.isin(stage,["move","withdraw"])
    connected=np.diff(ink["physics_step"])==1
    path_len=float(np.linalg.norm(np.diff(ink["contact_O"],axis=0),axis=1)[connected].sum()*1000)
    free=(d["tip_W"]+d["qpos"][:,7:8]*d["axis_W"])
    ctrls=np.flatnonzero((tr["stage"]=="move")&(tr["executed_steps"]==SUB))
    last_step=np.cumsum(tr["executed_steps"])[ctrls]-1
    tracking=np.linalg.norm(free[last_step]*1000-tr["target_mm_deg"][ctrls,:3],axis=1)
    axis=(d["T_WO"][mark,:,:3].transpose(0,2,1)@d["axis_W"][mark,:,None])[:,:,0]
    normals=np.degrees(np.arccos(np.clip((-axis*ink["normal_O"]).sum(1),-1,1)))
    breaks=[c["call"] for c in calls if c["name"]=="move" and c["obs"].get("ink_ms",0)>0]
    s=dict(finished=state["finished"],stop=state["stop"],duration_s=state["seconds"],commands=len(tr["action"]),
        tool_calls=len(calls),moves=sum(c["name"]=="move" for c in calls),turns=sum(c["name"]=="turn" and not c["error"] for c in calls),
        force_reads=sum(c["name"]=="force_log" for c in calls),rejections=sum(bool(c["error"]) for c in calls),
        points=state["used_points"],ink_calls=breaks,ink_steps=int(mark.sum()),ink_time_s=float(mark.sum()*DT),
        contact_bursts=len(bursts),longest_ink_s=float(bursts.max(initial=0)*DT),
        # This is a sampled contact trace length. Never score it as target coverage.
        contact_travel_mm=path_len,ink_box=b,
        layout_pass=bool(b and b["size_ok"] and b["center_ok"]),peak_force_N=float(f.max(initial=0)),
        above_limit_ms=int((f>TRIP_N).sum()*2),force_mean_on_ink_N=float(f[mark].mean()) if mark.any() else None,
        severe=bool((f>HARD_N).any()),trip_count=len(trips),auto_lift_ink_ms=int(2*mark[np.isin(stage,["safety_lift","safety_settle"])].sum()),
        marks_during_turn=int(mark[stage=="turn"].sum()),ink_on_return_ms=int(2*mark[stage=="withdraw"].sum()),
        subsequent_contacts=sum(t["first_ink_gap_mm"] is not None for t in trips),
        nearby_contacts=sum(t["first_ink_gap_mm"] is not None and t["first_ink_gap_mm"]<=2. for t in trips),
        mesh_angle_p95_deg=float(np.percentile(normals,95)) if len(normals) else None,
        free_tracking_p95_mm=float(np.percentile(tracking,95)) if len(tracking) else None,
        arm_speed_ratio=float((abs(d["qvel"][:,ARM])/np.tile(SPEED_LIMIT,2)).max(initial=0)),
        clipped_steps=int(d["clipped"].sum()),collisions=state["collisions"],release_ok=False,
        peak_shift_mm=None,peak_slip_deg=None,first_drift_stage=None)
    if "clamp" in stage:
        pivot=np.flatnonzero(stage=="clamp")[-1]
        stop=np.flatnonzero(stage=="open")[0] if "open" in stage else len(stage)
        dx,ang=slip(d,pivot);dx=dx[pivot:stop];ang=ang[pivot:stop]
        bad=np.flatnonzero((dx>3.)|(ang>4.))
        s.update(peak_shift_mm=float(dx.max()),peak_slip_deg=float(ang.max()),
                 first_drift_stage=stage[pivot+bad[0]] if len(bad) else None,
                 minimum_pad_N=float(d["pad_N"][pivot:stop].min()))
    if "restored" in stage:
        sel=stage=="restored"
        t=d["T_WO"];com=t[:,:,3]-t[:,:,2]*cfg.radius_m
        s.update(return_error_mm=float(1000*np.linalg.norm(com[-1]-com[0])),
            release_ok=bool((d["pad_N"][sel]<.01).all() and (d["qpos"][sel,15:17]>.039).all()
                            and d["base_N"][sel].mean()>.4*9.81*cfg.mass_kg))
    return s

def evaluate(folder,save=True,out=OUT):
    prm=read(folder/"params.json")
    name=prm["name"]
    state=read(folder/"state.json")
    calls=read(folder/"calls.json")
    if not state["steps"]:raise ValueError("No movement. Preserve this outcome for the no-motion report.")
    tr=load(folder/"trace.npz")
    cfg=Setup(**state["cfg"])
    p=Band()
    m=build(cfg,p,Layout(**state["layout"]))
    d,proof=replay_action(m,tr,state)
    stage,trips=validate_calls(tr,state,d,calls)
    ink=ink_layer(p,d,len(stage))
    s=score(cfg,m,tr,state,d,ink,stage,trips,calls)
    result=dict(id=name,asset="bottle",category=name,mode="world_xyz",source=prm["source"],
           cfg=state["cfg"],layout=state["layout"],raw=folder.name,instruction=task(name),
           spec=dict(arc_mm=112.,height_mm=34.),metrics=s,trips=trips,replay=proof,files={})
    if prm["source"]=="codex_chatgpt":
        client=read(folder/"client.json")
        assert prm["model"]==MODEL==client["model_requested"] and client["auth"]=="ChatGPT"
        assert prm["prompt_sha256"]==digest(folder/"prompt.txt")
        assert (folder/"prompt.txt").read_text("utf8")==prompt(name)
        result["client"]=client
    if save:
        if prm["source"]!="codex_chatgpt" and out==OUT:
            raise ValueError("A fixture cannot be saved in the experiment directory.")
        dest=out/"episodes"/name
        dest.mkdir(parents=True,exist_ok=True)
        pose=dict(T_WO=hom(d.pop("T_WO")),T_WH=hom(d.pop("T_WH")))
        for key,values in dict(dynamics=d,poses=pose,plan=tr,ink=ink).items():
            f=dest/(key+".npz")
            np.savez_compressed(f,**values)
            result["files"][key]=f.relative_to(out).as_posix()
        dump(dest/"entry.json",result)
    b=s["ink_box"]
    print(name,"verified",s["duration_s"],"s",s["moves"],"moves",s["turns"],"turns",s["trip_count"],"trips",s["subsequent_contacts"],"recontacts",
          "peak",round(s["peak_force_N"],3),"ink sec",s["ink_time_s"],"ink bounds", [round(b[k],2) for k in ("width_mm","height_mm")] if b else None,
          "stop",s["stop"],"released",s["release_ok"],flush=True)
    return result

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names",nargs="+",choices=CASES)
    cli.add_argument("--verify-only",action="store_true")
    a=cli.parse_args()
    for name in a.names:evaluate(raw_folder(name),not a.verify_only)
