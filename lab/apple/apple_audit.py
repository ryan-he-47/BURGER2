"""Replay actual joints with no controller. Evaluate direct commands, suspension and placement."""
import argparse
import numpy as np
import mujoco as mj
from rig import Setup,Rot
from station import build,Layout
from apple_station import Apple,hand_state,GRIP_TCP
from xyz_station import pose_from_joints
from xyz_audit import replay_action
from apple_spec import CACHE,OUT,MODEL,CASES,SIZES,task,prompt,dump,read,digest
from apple_verify import arrays,outcome,check_actions
from apple_view import InkMapper

def folder_for(name):
    if name.endswith("_resume"):
        sessions=[p for p in CACHE.glob("resume_"+name[:-7]+"_*") if (p/"resume.json").is_file()
                  and len(read(p/"calls.json"))>read(p/"resume.json")["prefix_calls"]]
        if len(sessions)!=1:raise ValueError("Expected one started continuation.")
        return sessions[0]
    sessions=[p for p in CACHE.glob("live_"+name+"_*") if (p/"calls.json").is_file() and read(p/"calls.json")]
    if len(sessions)!=1:raise ValueError(f"Expected one started session for {name}")
    return sessions[0]

def check_ik(m,t):
    d=mj.MjData(m)
    idx=np.flatnonzero(t["stage"]=="hand")
    pen=np.flatnonzero(t["stage"]=="move")
    h=[]
    for j in idx:
        d.qpos[8:15]=t["action"][j,7:14];mj.mj_kinematics(m,d)
        h.append(hand_state(d,m))
    result=dict(hand_ramps=len(idx),pen_ramps=len(pen),max_hand_mm=None,max_hand_deg=None,max_pen_mm=None,max_tilt_deg=None)
    if h:
        err=np.array(h)-t["hand_target"][idx]
        result.update(max_hand_mm=float(np.max(np.linalg.norm(err[:,:3],axis=1))),max_hand_deg=float(np.max(np.abs(err[:,4:]))))
    if len(pen):
        err=np.array([pose_from_joints(m,d,t["action"][j,:7]) for j in pen])-t["target_mm_deg"][pen]
        result.update(max_pen_mm=float(np.max(np.linalg.norm(err[:,:3],axis=1))),max_tilt_deg=float(np.max(abs(err[:,3:]))))
    for k in ("max_hand_mm","max_hand_deg","max_pen_mm","max_tilt_deg"):
        if result[k] is not None:assert result[k]<.01,(k,result[k])
    return result

def pos(m,q):
    d=mj.MjData(m);d.qpos[:]=q;mj.mj_kinematics(m,d)
    r=d.xmat[m.body("work").id].reshape(3,3)
    return (q[17:20]+r@m.body("work").ipos)*1e3,hand_state(d,m)[:3]

def analyze(folder,save=True):
    params=read(folder/"params.json");name=params["name"]
    state=read(folder/"state.json");tr=arrays(folder/"trace.npz");calls=read(folder/"calls.json")
    assert digest(folder/"prompt.txt")==params["prompt_sha256"]
    resumed=(folder/"resume.json").exists()
    uid=name+"_resume" if resumed else name
    expected=prompt(name)
    if resumed:
        from apple_resume import continuation_text
        reason=read(folder/"resume.json")
        expected=continuation_text(name,reason["prefix_calls"],reason["peak_at_pause_N"])
        original=folder_for(name)
        assert digest(original/"calls.json")==reason["source_call_digest"]
        assert calls[:reason["prefix_calls"]]==read(original/"calls.json")
        assert calls[reason["prefix_calls"]]["name"]=="observe"
        old=arrays(original/"trace.npz")
        for key in ("action","executed_steps","hand_target","stage","call"):
            assert np.array_equal(old[key],tr[key][:reason["prefix_commands"]])
    assert (folder/"prompt.txt").read_text("utf8")==expected
    cfg=Setup(**state["cfg"]);m=build(cfg,Apple(),Layout(**state["layout"]))
    d,proof=replay_action(m,tr,state)
    q=check_ik(m,tr)
    ink=InkMapper(m).layer(d,len(d["fn"]))
    assert np.array_equal(d["mark"],d["fn"]>=.15)
    init,_=pos(m,tr["initial"]);end,hand=pos(m,tr["final_qpos"])
    com=1e3*(d["T_WO"][:,:,3]-cfg.radius_m*d["T_WO"][:,:,2])
    tcp=1e3*(d["T_WH"][:,:,3]+GRIP_TCP*d["T_WH"][:,:,2])
    sensors=dict(normal_N=d["fn"],gap_mm=d["qpos"][:,15:17].sum(1)*1000,com_mm=com,hand_mm=tcp,
                 initial_com_mm=init,final_com_mm=end,final_hand_mm=hand,dt_s=.002,
                 compression_mm=d["qpos"][:,7]*1000,**{k:d[k] for k in ("T_WO","T_WH","pad_N","base_N","tip_W","axis_W")})
    hh,pp=check_actions(calls,tr,sensors,state)
    q.update(hand_with_settling=hh,checked_pen=pp)
    metrics=outcome(sensors,tr,calls,ink,SIZES[name])
    extra={}
    if metrics["ink_samples"]:
        ids=ink["physics_step"];r=d["T_WO"][ids,:,:3]
        axis=(r.transpose(0,2,1)@d["axis_W"][ids,:,None])[:,:,0]
        angle=np.degrees(np.arccos(np.clip((-axis*ink["normal_O"]).sum(axis=1),-1,1)))
        gap=1e3*np.linalg.norm(ink["xyz_O"]-ink["contact_O"],axis=1)
        extra.update(normal_p95_deg=float(np.percentile(angle,95)),render_gap_p95_mm=float(np.percentile(gap,95)),
              render_gap_max_mm=float(gap.max()),force_mean_on_ink_N=float(d["fn"][ids].mean()))
        a,b=ids[0],ids[-1]+1
        hand_R=d["T_WH"][a:b,:,:3].transpose(0,2,1)
        relative=hand_R@d["T_WO"][a:b,:,:3]
        slip=np.degrees(np.arccos(np.clip(.5*(np.einsum("nij,ij->n",relative,relative[0])-1.),-1,1)))
        centre=(hand_R@(com[a:b]-tcp[a:b])[:,:,None])[:,:,0]
        extra.update(peak_com_slip_during_ink_mm=float(np.linalg.norm(centre-centre[0],axis=1).max()),
                     peak_rotation_during_ink_deg=float(slip.max()))
    events=[]
    stage=np.repeat(tr["stage"],tr["executed_steps"])
    tags=np.repeat(tr["call"],tr["executed_steps"])
    for e in state["trips"]:
        i=e["step"];j=e["end_step"]
        later=np.flatnonzero((stage[j:]=="move") & d["mark"][j:])
        b=int(later[0]+j) if len(later) else None
        events.append(dict(**e,prior_ink_ms=2*int(d["mark"][:i+1].sum()),
                     first_later_ink_call=int(tags[b]) if b is not None else None,
                     gap_mm=float(1000*np.linalg.norm(d["contact_O"][i]-d["contact_O"][b])) if b is not None else None))
    assert metrics["load_trips"]==len(events)
    metrics.update(finished=state["finished"],stop=state["stop"],collisions=state["collisions"],clipped_steps=int(d["clipped"].sum()))
    result=dict(id=name,source=params["source"],instruction=task(name),size_mm=SIZES[name],raw=folder.name,
       metrics=metrics,additional=extra,events=events,replay=proof,ik=q,cfg=state["cfg"],layout=state["layout"])
    result.update(id=uid,task=name,continuation=resumed)
    if resumed:
        result.update(resume=reason)
        begin=reason["prefix_steps"]
        extra.update(post_pause_flagged_ms=int(d["forbidden"][begin:].sum()*2),
                     flagged_samples_at_or_above_60mm=int((d["forbidden"]&(com[:,2]-init[2]>=60)).sum()))
    if params["source"]=="codex_chatgpt":
        client=read(folder/"client.json")
        assert params["model"]==MODEL==client["model_requested"] and client["auth"]=="ChatGPT"
        assert read(folder/"schema.json")==read(CACHE/"fixture/schema.json")
        result["client"]=client
    if save:
        assert params["source"]=="codex_chatgpt"
        out=OUT/"episodes"/uid;out.mkdir(parents=True,exist_ok=True)
        for key,arrays0 in dict(sensors=sensors,ink=ink,dynamics=d).items():np.savez_compressed(out/(key+".npz"),**arrays0)
        dump(out/"entry.json",result)
    print(name,"exact",proof["live_arrays"],"signals",flush=True)
    print({k:metrics[k] for k in ["lift","peak_lift_mm","longest_qualified_s","all_ink_held","ink_samples","ink_span_x_mm","ink_span_y_mm","centre_error_mm","max_force_N","load_trips","return_ok","withdrawn","final_error_mm","stop"]})
    print(extra)
    return result

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("names",nargs="+",choices=[*CASES,*[n+"_resume" for n in CASES],"fixture"])
    cli.add_argument("--verify-only",action="store_true");args=cli.parse_args()
    for name in args.names:
        if name=="fixture":analyze(CACHE/"fixture",False)
        else:analyze(folder_for(name),not args.verify_only)
