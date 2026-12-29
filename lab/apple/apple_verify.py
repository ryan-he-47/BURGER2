"""Portable apple evidence checks. Python 3.10+ with NumPy. No robot, account or model required."""
from pathlib import Path
import hashlib,json,math,csv
import numpy as np

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text("utf8"))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def spans(x):
    change=np.diff(np.r_[False,x,False].astype(int))
    return np.flatnonzero(change>0),np.flatnonzero(change<0)
def grip_trace(a):
    # All thresholds apply to actual motion, never to hand target coordinates.
    rise=a["com_mm"][:,2]-a["initial_com_mm"][2]
    pads=a["pad_N"];stand=a["base_N"]
    both=(pads>.5).all(1)
    off=stand<.05
    eligible=(rise>=60.)&both&off
    starts,ends=spans(eligible)
    good=starts[(ends-starts)>=250]
    confirm=int(good[0]+249) if len(good) else None
    return rise,both,off,eligible,starts,ends,confirm

def outcome(a,tr,calls,ink,size):
    rise,both,off,ok,starts,ends,confirm=grip_trace(a)
    f=a["normal_N"]
    gap=a["gap_mm"];pad=a["pad_N"]
    wet=f>=.15
    mark=np.flatnonzero(wet)
    assert np.array_equal(mark,ink["physics_step"])
    n=len(f)
    ready=ok & (np.arange(n)>=confirm) if confirm is not None else np.zeros(n,bool)
    count=int(wet.sum())
    a0,a1=spans(wet)
    final_delta=float(np.linalg.norm(a["final_com_mm"]-a["initial_com_mm"]))
    hand_clearance=float(np.linalg.norm(a["final_hand_mm"]-a["final_com_mm"]))
    idx=np.repeat(tr["call"],tr["executed_steps"])
    stage=np.repeat(tr["stage"],tr["executed_steps"])
    opened=False;last_gap=79.8;open_call=None
    hands=[c for c in calls if c["name"]=="hand" and not c["error"]]
    for c in hands:
        new=c["arguments"]["gap"]
        if confirm is not None and c["begin_step"]>confirm and new>last_gap and new>=77.:
            if not opened:open_call=c["call"]
            opened=True
        last_gap=new
    unloaded=bool(n>=200 and (pad[-200:]<.05).all() and (gap[-200:]>77.).all())
    supported=bool(n>=200 and a["base_N"][-200:].mean()>.4)
    put_back=bool(opened and unloaded and supported and final_delta<=8.)
    width=height=err=None
    layout=level=False
    if count:
        pts=ink["uv"]*1000.
        width,height=np.ptp(pts,axis=0).tolist()
        err=float(np.linalg.norm((pts.min(0)+pts.max(0))*.5))
        layout=bool(abs(width-size[0])<=4 and abs(height-size[1])<=4 and err<=4.)
        level=bool(both[mark[0]:mark[-1]+1].all())
    airborne_ink=int((wet&ready).sum())
    first=int(mark[0]) if count else None
    last=int(mark[-1]) if count else None
    result=dict(
        tools=len(calls),hand_commands=len(hands),pen_commands=sum(c["name"]=="move" and not c["error"] for c in calls),
        waypoints=sum(len(c["arguments"]["points"]) for c in calls if c["name"]=="move" and not c["error"]),
        rejections=sum(bool(c["error"]) for c in calls),duration_s=round(n*.002,4),
        peak_lift_mm=float(max(0.,rise.max(initial=0.))),lift=confirm is not None,confirmed_step=confirm,
        confirmation_call=int(idx[confirm]) if confirm is not None else None,
        longest_qualified_s=round(float((ends-starts).max(initial=0)*.002),4),
        first_ink_step=first,last_ink_step=last,ink_time_s=round(count*.002,4),ink_samples=count,
        qualified_ink_samples=airborne_ink,early_or_unsupported_ink_ms=(count-airborne_ink)*2,
        qualified_fraction=airborne_ink/count if count else None,
        all_ink_held=bool(count and count==airborne_ink),pads_throughout_ink=level,
        uninterrupted_hold_through_ink=bool(count and ready[mark[0]:mark[-1]+1].all()),
        ink_span_x_mm=width,ink_span_y_mm=height,centre_error_mm=err,layout_pass=layout,
        bursts=len(a0),longest_burst_s=float((a1-a0).max(initial=0)*.002),
        max_pad_N=float(pad.max(initial=0.)),max_force_N=float(f.max(initial=0.)),
        load_trips=int(((stage=="move")&(f>1.60)).sum()),
        over_limit_ms=int((f>1.6).sum()*2),residual_ink_ms=2*int((wet&np.isin(stage,["safety_lift","safety_settle"])).sum()),
        released=unloaded,release_command=open_call,final_support=supported,return_ok=put_back,
        final_error_mm=final_delta,hand_clearance_mm=hand_clearance,withdrawn=bool(put_back and hand_clearance>=60),
        mean_final_support_N=float(a["base_N"][-200:].mean()) if n else None,
        minimum_lift_on_ink_mm=float(rise[wet].min()) if count else None,
        minimum_pad_on_ink_N=float(pad[wet].min()) if count else None,
        max_stand_load_on_ink_N=float(a["base_N"][wet].max()) if count else None)
    return result

def check_bins(force,returned):
    q=[force[i:i+100] for i in range(0,len(force),100)]
    wanted=[[round(float(v.mean()),3),round(float(v.max()),3)] for v in q]
    assert len(wanted)==returned["bins"]
    at=returned["offset"]
    got=[[0.,0.]]*len(wanted)
    got[at:at+len(returned["N"])]=returned["N"]
    assert wanted==got

def check_actions(calls,t,s,state):
    assert len(calls)<=50
    n=t["executed_steps"];tags=np.repeat(t["call"],n)
    f=s["normal_N"];stage=np.repeat(t["stage"],n)
    action=t["action"]
    assert ((n>0)&(n<=25)).all() and n.sum()==len(f)==state["steps"]
    assert len(action)==len(n)==state["commands"]
    assert sha(action)==state["action_sha256"] and sha(n)==state["step_sha256"]
    assert sha(f)==state["live_sha256"]["fn"]
    for k in ("tip_W","pad_N","base_N","axis_W","T_WO","T_WH"):assert sha(s[k])==state["live_sha256"][k]
    assert np.allclose(action[:,14]*2000,t["hand_target"][:,3],atol=.00002)
    assert np.allclose(s["com_mm"],1000*(s["T_WO"][:,:,3]-state["cfg"]["radius_m"]*s["T_WO"][:,:,2]))
    assert np.allclose(s["hand_mm"],1000*(s["T_WH"][:,:,3]+.1029*s["T_WH"][:,:,2]))
    assert np.allclose(s["initial_com_mm"],1000*t["initial"][17:20]-[0,0,1000*state["cfg"]["radius_m"]])
    assert np.allclose(s["com_mm"][0],s["initial_com_mm"]) if len(f) else True
    hand=np.array([562.,31.,226.,79.8,0.,0.,0.]);pen=[383.,-70.,355.,0.,0.]
    last=np.r_[t["initial"][:7],t["initial"][8:15],t["initial"][15:17].mean()].astype(np.float32)
    instant=0;checked_hand=checked_pen=0
    for i,c in enumerate(calls,1):
        a,b=c["begin_step"],c["end_step"]
        args=c["arguments"];o=c["obs"];name=c["name"]
        assert i==c["call"]==o["call"] and a==instant<=b and (tags[a:b]==i).all()
        assert name in ("hand","observe","move","wait_still","force_log","done")
        assert not set(o)&{"held","lift","grasped","object_pose","T_WO","apple_center","diameter","radius","base_N","uv"}
        if c["error"] or name in ("observe","force_log"):assert a==b
        if name=="force_log" and not c["error"]:
            earlier=calls[args["call"]-1]["obs"]
            assert o["F5"]==earlier["F5"] and o["interrupted"]==earlier.get("interrupted")
        else:
            check_bins(f[a:b],o["F5"])
            assert int((f[a:b]>=.15).sum()*2)==o["ink_ms"]
            assert o["peak_N"]==round(float(f[a:b].max(initial=0)),3)
            if b:assert np.allclose(o["finger_N"],s["pad_N"][b-1],atol=.00501)
        ix=np.flatnonzero(t["call"]==i)
        if len(ix):
            assert name in ("hand","move","done","wait_still")
            if name=="hand":
                checked_hand+=len(ix)
                assert np.all(action[ix,:7]==last[:7]) and np.isin(t["stage"][ix],["hand","hand_settle"]).all()
                target=np.array([args[k] for k in ["x","y","z","gap"]]+list(args.get("angles",hand[4:])),float)
                delta=target-hand
                duration=max(.15,1.5*np.linalg.norm(delta[:3])/args["speed_mm_s"],1.5*abs(delta[3])/90.,1.5*np.linalg.norm(delta[4:])/60.)
                count=int(np.ceil(duration/.05-1.e-10));u=np.minimum(1.,np.arange(1,len(ix)+1)/count)
                ideal=hand+(3*u**2-2*u**3)[:,None]*delta
                assert np.allclose(t["hand_target"][ix],ideal,rtol=0,atol=1e-8)
                assert len(ix)==count+4 or o["stop"]
                hand=ideal[-1]
            else:
                assert np.all(action[ix,7:]==last[7:]) and np.allclose(t["hand_target"][ix],hand)
                if name=="move":
                    z=ix[t["stage"][ix]=="move"];checked_pen+=len(z)
                    pts=np.array([pen]+[p if len(p)==5 else p+[0.,0.] for p in args["points"]],float)
                    k=t["waypoint"][z];frac=t["target_fraction"][z,None]
                    assert k[0]==1 and np.all((frac>0)&(frac<=1+1e-8))
                    assert np.max(abs(pts[k-1]+frac*(pts[k]-pts[k-1])-t["target_mm_deg"][z]))<.00051
                    if not o.get("interrupted") and not o["stop"]:assert k[-1]==len(pts)-1 and abs(frac[-1,0]-1)<1e-8
                else:assert np.all(action[ix]==last)
            last=action[ix[-1]]
        if "goal" in o:
            assert np.allclose(o["hand_goal"],hand,atol=.00051)
            pen=o["goal"]
        instant=b
    assert instant==len(f) and len(calls) and len(state["live_sha256"])==15
    assert checked_hand==np.isin(t["stage"],["hand","hand_settle"]).sum() and checked_pen==(t["stage"]=="move").sum()
    assert set(np.flatnonzero((stage=="move")&(f>1.6)))=={t0["step"] for t0 in state["trips"]}
    for e in state["trips"]:
        at=e["step"];c=calls[e["call"]-1];end=c["end_step"]
        assert c["obs"]["interrupted"]==e and e["discarded"] and f[at]>1.6
        assert np.all(f[c["begin_step"]:at]<=1.60)
        if e["free"] and not c["obs"]["stop"]:
            assert stage[at+1]=="safety_lift" and np.isin(stage[at+1:end],["safety_lift","safety_settle"]).all()
            assert f[end-1]<.01
            assert np.allclose(np.subtract(e["after_lift"],e["interrupted_goal"]),[0,0,12,0,0],atol=.002)
    return int(checked_hand),int(checked_pen)

def verify(base=HERE):
    if not __debug__:raise SystemExit("Checks require Python without -O.")
    sums=base/"SHA256SUMS.txt"
    if sums.exists():
        for s in sums.read_text("utf8").splitlines():
            expected,rel=s.split("  ",1);path=(base/rel).resolve()
            assert base.resolve() in path.parents and digest(path)==expected,rel
    table=read(base/"scores.json")
    with (base/"scores.csv").open(encoding="utf8",newline="") as h:
        assert list(csv.DictReader(h))==[{k:"" if v is None else str(v) for k,v in row.items()} for row in table]
    contract=read(base/"checks/contract.json")["contract"]
    assert digest(base/"PROTOCOL.md")==contract["source_sha256"]["lab/apple/PROTOCOL.md"]
    assert [x["id"] for x in table if not x["continuation"]]==contract["cases"]==["smile","worm","eight"]
    assert len({x["id"] for x in table})==len(table)
    all_images=all_calls=total_steps=0
    sessions=json.loads((base/"data.js").read_text("utf8").split("=",1)[1].strip().removesuffix(";"))
    assert [x["row"] for x in sessions]==table
    for case in sessions:
        row=case["row"];key=row["id"];root=base/"evidence"/key
        e,state,calls,client,params,schema=[read(root/(k+".json")) for k in ["entry","state","calls","client","params","schema"]]
        assert e["id"]==key and e["source"]==params["source"]=="codex_chatgpt"
        assert e["replay"]["verified"] and e["replay"]["live_arrays"]==15
        assert params["prompt_sha256"]==digest(root/"prompt.txt")
        assert client==e["client"] and client["model_requested"]==contract["model_requested"] and client["auth"]=="ChatGPT"
        assert {z["name"] for z in schema}=={"hand","move","wait_still","force_log","done","observe"}
        assert case["calls"]==calls and case["statement"]==client.get("final","")
        t,s,ink=[arrays(root/(k+".npz")) for k in ("trace","sensors","ink")]
        assert e["replay"]["force_sha256"]==sha(s["normal_N"]) and e["replay"]["action_sha256"]==sha(t["action"])
        assert np.array_equal(ink["uv"],np.c_[ink["contact_O"][:,1],-ink["contact_O"][:,0]])
        hh,pp=check_actions(calls,t,s,state)
        assert (hh,pp)==(e["ik"]["hand_with_settling"],e["ik"]["checked_pen"])
        proof=outcome(s,t,calls,ink,e["size_mm"])
        for k,v in proof.items():
            if isinstance(v,float):assert np.isclose(e["metrics"][k],v,atol=1e-8),k
            else:assert e["metrics"][k]==v,k
            if k in row:assert e["metrics"][k]==row[k],k
        for col,key0 in [("rise","com_mm"),("gap","gap_mm"),("weak","pad_N"),("force","normal_N"),("stand","base_N")]:
            a=s[key0]
            if col=="rise":a=a[:,2]-s["initial_com_mm"][2]
            if col=="weak":a=a.min(1)
            indices=np.asarray(case["steps"],int)
            assert np.allclose(case[col],a[indices],atol=.00051,rtol=0)
        for c in calls:
            assert len(c["images"])==(0 if c["name"]=="force_log" else 4)
            for j,image in enumerate(c["images"]):
                assert Path(image).name==image
                b=(root/image).read_bytes()
                assert b.startswith(b"\x89PNG\r\n\x1a\n")
                size=tuple(int.from_bytes(b[i:i+4],"big") for i in (16,20))
                assert size==((480,360) if j<2 else (320,240))
                all_images+=1
        clip=base/"films"/(key+".mp4");meta=read(clip.with_suffix(".json"))
        assert digest(clip)==meta["sha256"] and meta["proof"]==e["replay"]
        assert meta["physics_step"]==case["frames"] and meta["frames"]==len(case["frames"])
        assert (np.diff(case["frames"])>=0).all() and case["frames"][-1]==state["steps"]-1
        skip=0
        if not row["continuation"]:
            assert hashlib.sha256((root/"prompt.txt").read_text("utf8").encode()).hexdigest()==contract["prompts"][key]
        else:
            resume=read(root/"resume.json")
            previous=base/"evidence"/e["task"]
            skip=resume["prefix_calls"]
            assert digest(base/"RESUME.md")==resume["note_sha256"]
            for field,path in [("source_call_digest","calls.json"),("source_trace_digest","trace.npz"),("source_state_digest","state.json")]:
                assert digest(previous/path)==resume[field]
            assert read(previous/"calls.json")==calls[:skip]
            assert calls[skip]["name"]=="observe" and calls[skip]["begin_step"]==calls[skip]["end_step"]==resume["prefix_steps"]
            for c in calls[:skip]:
                for v in c["images"]:assert digest(root/v)==digest(previous/v)
            tr0=arrays(previous/"trace.npz")
            for k in ["action","stage","executed_steps","hand_target","call","waypoint","target_mm_deg"]:
                assert np.array_equal(tr0[k],t[k][:resume["prefix_commands"]])
            earlier=arrays(previous/"sensors.npz")
            for k in ("normal_N","base_N","pad_N","T_WH","T_WO","gap_mm","tip_W","axis_W"):
                assert np.array_equal(earlier[k],s[k][:resume["prefix_steps"]])
        all_calls+=len(calls)-skip
        total_steps+=state["steps"]-(e["resume"]["prefix_steps"] if skip else 0)
        print(key,"verified",len(calls)-skip,"new calls",proof["ink_samples"],"ink samples")
    print("Checked",all_calls,"distinct calls,",all_images,"camera files and",total_steps,"distinct physics steps.")
if __name__=="__main__":verify()
