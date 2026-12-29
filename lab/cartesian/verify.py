"""Offline evidence checks for the world-coordinate study. Run with Python and NumPy.

This utility checks the exported observations against the sampled forces, timing,
joint command hashes and measured marks. It does not run MuJoCo. The separate
physics replay was performed at export in the research workspace.
"""
from pathlib import Path
import hashlib,json,csv
import numpy as np

CASES={"eight","peaks","fish_right","fish_left","train_left","train_right","cue_01","cue_02"}
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read(p):return json.loads(p.read_text("utf8"))
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)

def bins_match(f,b):
    blocks=[f[i:i+100] for i in range(0,len(f),100)]
    assert b["bins"]==len(blocks) and 0<=b["offset"]<=len(blocks)
    want=[[0.,0.]]*len(blocks)
    want[b["offset"]:b["offset"]+len(b["N"])]=b["N"]
    assert want==[[round(float(x.mean()),3),round(float(x.max()),3)] for x in blocks]
    if b["N"]:assert b["N"][0][1]>0 and b["N"][-1][1]>0

def commanded_path(calls,tr):
    """Recreate all nominal world-space targets from client requests and the ramp fractions."""
    last=None
    errors=[]
    for c in calls:
        if c["name"]=="move" and not c["error"]:
            pos=np.flatnonzero((tr["call"]==c["call"]) & (tr["stage"]=="move"))
            pts=np.array([last]+[p if len(p)==5 else p+[0.,0.] for p in c["arguments"]["points"]],float)
            k=tr["waypoint"][pos]
            frac=tr["target_fraction"][pos,None]
            assert k[0]==1 and (np.diff(k)>=0).all() and (np.diff(k)<=1).all()
            assert (frac>0).all() and (frac<=1+1e-9).all()
            w=pts[k-1]+frac*(pts[k]-pts[k-1])
            err=np.abs(w-tr["target_mm_deg"][pos])
            # Initial telemetry and the post-lift start are rounded to 0.001.
            assert np.max(err)<.00051,(c["call"],np.max(err))
            errors.extend(err.max(axis=1).tolist())
            trip=c["obs"].get("interrupted")
            if trip:
                assert k[-1]==trip["waypoint"]
            elif not c["obs"]["stop"]:
                assert k[-1]==len(pts)-1 and abs(frac[-1,0]-1)<1.e-9
        if "goal" in c["obs"]:last=c["obs"]["goal"]
    assert len(errors)==(tr["stage"]=="move").sum()
    return max(errors,default=0.)

def check_session(root,item):
    name=item["id"]
    path=root/"evidence"/name
    params,client,state,entry,calls,schema=[read(path/(x+".json")) for x in ("params","client","state","entry","calls","schema")]
    assert client==entry["client"] and client["auth"]=="ChatGPT"
    assert client["model_requested"]==params["model"]=="gpt-6.3-astra"
    assert params["prompt_sha256"]==digest(path/"prompt.txt")
    canonical=(path/"prompt.txt").read_text("utf8").encode("utf8")
    assert hashlib.sha256(canonical).hexdigest()==read(root/"checks/contract.json")["contract"]["text_sha256"][name]
    assert params["source"]==entry["source"]==item["source"]=="codex_chatgpt"
    assert params["name"]==entry["id"]==name and params["log_hz"]==5
    assert entry["mode"]=="world_xyz" and entry["replay"]["verified"]
    assert len(state["live_sha256"])==entry["replay"]["live_arrays"]==15
    allowed={s["name"] for s in schema}
    assert allowed=={"observe","pick_up","finish","move","turn","force_log"}
    assert "strokes_uv" not in str(schema) and "33 mm" not in (path/"prompt.txt").read_text("utf8")
    tr,sen,ink=[arrays(path/(x+".npz")) for x in ("trace","sensors","ink")]
    commanded_path(calls,tr)
    f=sen["normal_N"]
    assert len(f)==state["steps"] and sen["dt_s"]==.002 and np.all(np.isfinite(f))
    for key,live in [("normal_N","fn"),("tip_W","tip_W"),("axis_W","axis_W"),("pad_N","pad_N")]:
        assert sha(sen[key])==state["live_sha256"][live]
    assert entry["replay"]["force_sha256"]==sha(f)
    assert sha(tr["action"])==state["action_sha256"]==entry["replay"]["action_sha256"]
    n=tr["executed_steps"]
    assert sha(n)==state["step_sha256"]==entry["replay"]["step_sha256"]
    assert len(n)==len(tr["action"])==state["commands"] and n.sum()==len(f)
    assert ((n>=1)&(n<=25)).all()
    stage=np.repeat(tr["stage"],n)
    tag=np.repeat(tr["call"],n)
    marked=f>=.15
    ix=ink["physics_step"]
    assert np.array_equal(np.flatnonzero(marked),ix)
    assert len(ix)==len(ink["uv"])==len(ink["contact_O"])
    assert item["tools"]==len(calls)<=40 and (not calls or calls[0]["name"]=="observe")
    start=points=0
    for j,c in enumerate(calls,1):
        o=c["obs"]
        end=c["end_step"]
        assert j==c["call"] and c["begin_step"]==start<=end and (tag[start:end]==j).all()
        assert c["name"] in allowed
        assert not {"object_pose","diameter","radius","mesh","surface","uv","normal_O","T_WO","ink_min_uv_mm","ink_max_uv_mm","last_ink_uv_mm"}.intersection(o)
        if c["error"] or c["name"] in ("observe","force_log"):assert start==end
        if c["name"]=="force_log" and not c["error"]:
            src=calls[c["arguments"]["call"]-1]
            assert o["F5"]==src["obs"]["F5"] and o["interrupted"]==src["obs"].get("interrupted")
        else:
            bins_match(f[start:end],o["F5"])
            assert o["peak_N"]==round(float(f[start:end].max(initial=0)),3)
            assert o["ink_ms"]==int(2*marked[start:end].sum())
        if c["name"]=="move" and not c["error"]:
            pts=c["arguments"]["points"]
            assert 1<=len(pts)<=96 and all(len(p) in (3,5) for p in pts)
            points+=len(pts)
        assert len(c["images"])==(0 if c["name"]=="force_log" else 3)
        for image in c["images"]:
            assert Path(image).name==image
            data=(path/image).read_bytes()
            assert data.startswith(b"\x89PNG\r\n\x1a\n")
        start=end
    assert start==len(f) and points==state["used_points"]==item["points"]<=400
    assert item["finished"]==state["finished"] and item["duration_s"]==state["seconds"]
    assert item["above_limit_ms"]==int((f>1.6).sum()*2)
    assert item["peak_force_N"]==float(f.max(initial=0))
    assert item["ink_time_s"]==len(ix)*.002
    if len(ix):
        p=ink["uv"]*1000
        wh=np.ptp(p,axis=0)
        e=float(np.linalg.norm((p.min(0)+p.max(0))/2))
        assert np.allclose(wh,[item["width_mm"],item["height_mm"]])
        assert abs(e-item["center_error_mm"])<1.e-6
        assert item["layout_pass"]==bool((abs(wh-[112,34])<=4).all() and e<=2.5)
    else:assert item["width_mm"] is None and not item["layout_pass"]
    trips=entry["trips"]
    assert len(trips)==len(state["trips"])==item["trip_count"]
    assert set(np.flatnonzero((f>1.6)&np.isin(stage,["move","withdraw"])))=={t["step"] for t in trips}
    assert set((np.cumsum(n)[n<25]-1).tolist())<={t["step"] for t in trips}
    near=retouch=0
    for event,t in zip(state["trips"],trips):
        i=t["step"]
        c=calls[t["call"]-1]
        end=c["end_step"]
        assert event==c["obs"]["interrupted"] and all(t[k]==v for k,v in event.items())
        assert f[i]>1.60 and (f[c["begin_step"]:i]<=1.60).all()
        assert t["discarded"] and abs(t["post_trip_peak_N"]-f[i:end].max())<1.e-6
        if t["free"] or not state["stop"]:
            assert stage[i+1]=="safety_lift" and np.isin(stage[i+1:end],["safety_lift","safety_settle"]).all()
            assert (f[end-1]<.01)==t["free"]
            assert np.allclose(np.subtract(t["after_lift"],t["interrupted_goal"]),[0,0,12,0,0],atol=.002)
        later=np.flatnonzero((ix>=end)&(stage[ix]=="move"))
        gap=t["first_ink_gap_mm"]
        if not len(later):assert gap is None
        else:
            k=later[0]
            assert ix[k]==t["first_ink_later_step"] and tag[ix[k]]==t["first_ink_later_move_call"]
            assert abs(gap-1000*np.linalg.norm(ink["contact_O"][k]-ink["contact_O"][np.searchsorted(ix,i)]))<1.e-6
            retouch+=1
            near+=int(gap<=2)
    assert retouch==item["subsequent_contacts"] and near==item["nearby_contacts"]
    meta=read(root/"films"/(name+".json"))
    assert meta["episode"]==name and meta["replay"]==entry["replay"]
    assert meta["sha256"]==digest(root/"films"/(name+".mp4"))
    assert meta["speed"]==5 and meta["fps"]==25
    return [dict(id=name,**t) for t in trips]

def check(root=ROOT):
    assert __debug__,"Run without -O"
    sums=root/"SHA256SUMS.txt"
    if sums.exists():
        for line in sums.read_text("utf8").splitlines():
            h,t=line.split("  ",1)
            p=(root/t).resolve()
            assert root.resolve() in p.parents and digest(p)==h,t
    rows=read(root/"scores.json")
    assert digest(root/"PROTOCOL.md")==read(root/"checks/contract.json")["contract"]["source_sha256"]["lab/cartesian/PROTOCOL.md"]
    with (root/"scores.csv").open(encoding="utf8",newline="") as f:
        assert list(csv.DictReader(f))==[{k:"" if v is None else str(v) for k,v in a.items()} for a in rows]
    assert {r["id"] for r in rows}==CASES and len(rows)==8
    assert len({digest(root/"evidence"/n/"schema.json") for n in CASES})==1
    assert len({digest(root/"evidence"/n/"prompt.txt") for n in CASES})==7
    assert digest(root/"evidence/cue_01/prompt.txt")==digest(root/"evidence/cue_02/prompt.txt")
    events=[x for r in rows for x in check_session(root,r)]
    assert read(root/"interruptions.json")==events
    # Independently check the numerical values used by the interactive plots.
    data=(root/"assets/data.js").read_text("utf8")
    sessions=json.loads(data.split(";\nwindow.inspection=")[0].removeprefix("window.xyzRuns="))
    assert [v["row"] for v in sessions]==rows
    for v in sessions:
        folder=root/"evidence"/v["id"]
        assert v["calls"]==read(folder/"calls.json") and v["trips"]==read(folder/"entry.json")["trips"]
        s=arrays(folder/"sensors.npz")
        f=s["normal_N"]
        assert np.array_equal(v["force_mN"],np.round(f*1000).astype(int))
        last=None
        for c in v["calls"]:
            k=str(c["call"])
            if c["name"]=="move" and not c["error"] and c["begin_step"]<c["end_step"]:
                rec=v["motion"][k]
                steps=np.array(rec["sample_step"],int)
                assert rec["start"]==last[:3]
                assert (np.diff(steps)>0).all() and steps[0]==c["begin_step"] and steps[-1]==c["end_step"]-1
                assert np.max(np.diff(steps),initial=0)<=10
                assert np.array_equal(np.round(s["tip_W"][steps]*1000,3),rec["tip_mm"])
                assert np.array_equal(f[steps]>=.15,rec["wet"])
                if c["obs"].get("interrupted"):assert c["obs"]["interrupted"]["step"] in steps
            else:assert k not in v["motion"]
            if "goal" in c["obs"]:last=c["obs"]["goal"]
    print(f"Checked {len(rows)} sessions, {sum(r['tools'] for r in rows)} calls and {len(events)} interruptions.")
if __name__=="__main__":
    if not __debug__:raise SystemExit("Run without -O")
    check()
