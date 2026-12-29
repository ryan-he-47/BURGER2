"""Offline checks for the portable release. Only Python and NumPy are required.
The physics replay itself requires the original BURGER2 simulator and object assets.
"""
from pathlib import Path
import sys,json,hashlib,csv
import numpy as np
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):h.update(chunk)
    return h.hexdigest()
def data(path):return json.loads(path.read_text(encoding="utf8"))
def arr_hash(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def main(root):
    root=Path(root)
    if (root/"SHA256SUMS.txt").exists():
        paths=[]
        for line in (root/"SHA256SUMS.txt").read_text("utf8").splitlines():
            digest,rel=line.split("  ",1)
            assert not Path(rel).is_absolute() and ".." not in Path(rel).parts
            assert sha(root/rel)==digest,rel
            paths.append(rel)
        assert len(paths)==len(set(paths))
        print(len(paths),"file hashes verified")
    rows=data(root/"runs.json")
    with (root/"runs.csv").open(encoding="utf8",newline="") as fp:
        public=list(csv.DictReader(fp))
    assert len(rows)==16==len(public)
    seen=set()
    for r,fields in zip(rows,public):
        tag=r["id"];assert tag not in seen and all(fields[k]==("" if v is None else str(v)) for k,v in r.items())
        seen.add(tag)
        f=root/"evidence"/tag
        e=data(f/"entry.json");s=data(f/"state.json");c=data(f/"calls.json")
        assert e["id"]==tag and e["replay"]["verified"]==r["verified"]==True
        assert e["failed"]==e["metrics"]["failed"] and (not e["failed"])==r["physical_pass"]
        assert r["finished"]==s["finished"] and s["commands"]*25==s["physics_steps"]
        with np.load(f/"trace.npz",allow_pickle=False) as log:
            action=log["action"];init=log["initial"]
            assert action.shape==(s["commands"],15) and action.dtype==np.float32
            assert arr_hash(action)==s["action_sha256"]==r["action_sha256"]==e["replay"]["action_sha256"]
            assert s["live_sha256"]["qpos"]==e["replay"]["qpos_sha256"]
            assert s["live_sha256"]["fn"]==e["replay"]["force_sha256"]
        with np.load(f/"plan.npz",allow_pickle=False) as log:
            assert np.array_equal(log["action"],action)
            phase,stroke,angle=log["phase"],log["stroke"],log["wrist"][:,2]
        assert np.isclose(len(action)/20,r["duration_s"])
        rolls=np.degrees([z["roll_rad"] for z in s["segments"]])
        assert r["segments"]==len(rolls)
        assert r["turns"]==int((abs(np.diff(rolls))>1.e-6).sum())
        with np.load(f/"target.npz",allow_pickle=False) as z:
            assert np.array_equal(z["uv"],np.vstack(s["original_m"]))
            assert np.array_equal(z["offsets"],np.cumsum([0]+list(map(len,s["original_m"]))))
        with np.load(f/"ink.npz",allow_pickle=False) as ink:
            q=ink["uv"]*1000;k=ink["physics_step"]
            assert k.min()>=0 and k.max()<s["physics_steps"] and np.all(np.diff(k)>0)
            assert len(k)==e["metrics"]["ink_steps"] and np.isclose(.002*len(k),r["ink_contact_s"])
            wh=np.ptp(q,axis=0)
            centre=np.linalg.norm(.5*(q.max(0)+q.min(0)))
            assert np.allclose(wh,[r["ink_width_mm"],r["ink_height_mm"]]) and np.isclose(centre,r["centre_error_mm"])
            assert bool((abs(wh-[112.,34.])<=4).all() and centre<=2.5)==r["layout_pass"]
            assert np.isclose(np.degrees(wh[0]/33),r["ink_arc_deg"])
            marks=(abs(np.diff(angle,append=angle[-1]))>1.e-8)[k//25]
            assert int(marks.sum())==r["mark_during_roll_steps"]
        assert ((r["peak_shift_mm"]>3 or r["peak_slip_deg"]>4)==("slip" in e["failed"]))
        assert (r["peak_force_N"]>1.6)==("force" in e["failed"])
        assert (r["peak_contact_tilt_deg"]>42)==("contact_tilt" in e["failed"])
        with np.load(f/"grip.npz",allow_pickle=False) as z:
            left,right=int(z["first_step"]),int(z["stop_step"])
            assert right>left and z["dt_s"]==.002
            assert len(z["shift_mm"])==right-left and int(z["write_stop_step"])<right
            for metric,field in [("peak_shift_mm","shift_mm"),("peak_slip_deg","angle_deg"),
                                 ("com_peak_mm","com_mm"),("grip_centre_peak_mm","grip_mm"),("peak_force_N","tip_N")]:
                assert np.isclose(z[field].max(),r[metric])
            assert np.array_equal(np.flatnonzero(z["tip_N"]>=.15)+left,k)
            assert int((z["tip_N"]>1.6).sum()*2)==r["force_above_ms"]
            slip=np.flatnonzero((z["shift_mm"]>3)|(z["angle_deg"]>4))
            assert len(slip)*2==r["drift_above_ms"]
            assert ((left+slip[0])*.002 if len(slip) else None)==r["first_drift_s"]
            if e["mode"]=="manual":
                assert np.isclose(z["parked_shift_mm"].max(),r["parked_peak_mm"])
                assert np.isclose(z["parked_angle_deg"].max(),r["parked_peak_deg"])
                assert not z["parked_tip_N"].any()
        if e["mode"]=="manual":
            assert c[0]["name"]=="observe" and c[-1]["name"]=="finish"
            assert all(a["end_step"]==b["begin_step"] for a,b in zip(c,c[1:]))
            assert all(t["begin_step"]==t["end_step"] for t in c if t["error"])
            assert len(c)==r["tools"]<=20 and r["paint_calls"]<=15 and r["points"]<=400 and r["segments"]<=28
            assert sum(t["obs"]["segment_ink_ms"] for t in c)==len(k)*2
            assert round(r["peak_force_N"],3)==max(t["obs"]["segment_peak_N"] for t in c)
            assert all(len(t["images"])==3 and all((f/i).is_file() for i in t["images"]) for t in c)
            assert sha(f/"prompt.txt")==e["agent"]["prompt_sha256"]
            model=data(f/"client.json")
            assert model["auth"]=="ChatGPT" and model["model_requested"]=="gpt-6.3-astra" and model["exit_code"]==0
            assert model["items"].count("mcp_tool_call")==len(c)
            for segment,pts,deg in zip(s["segments"],s["original_m"],rolls):
                requested=c[segment["paint_call"]-1]["arguments"]["roll_deg"]
                assert np.isclose(deg,requested) and abs(requested)<=87
                assert abs(np.degrees(np.array(pts)[:,0]/.033)-requested).max()<=39+1.e-7
            other=root/"evidence"/("replan_"+e["category"])
            assert data(other/"state.json")["original_m"]==s["original_m"]
            parked=action.copy();parked[:,:7]=init[:7]
            assert arr_hash(parked)==data(f/"drift.json")["parked_action_sha256"]
            assert (root/"films"/(e["category"]+".mp4")).is_file()
            proof=data(root/"films"/(e["category"]+".json"))
            assert proof["source"]==e["replay"] and proof["sha256"]==sha(root/"films"/(e["category"]+".mp4"))
    assert len([i for i in seen if i.startswith("manual_")])==8
    simulation=data(root/"audit/solver.json")
    assert len(simulation)==24
    with (root/"audit/solver.csv").open(encoding="utf8",newline="") as fp:
        solver_csv=list(csv.DictReader(fp))
    assert len(solver_csv)==len(simulation)
    for v,line in zip(simulation,solver_csv):
        assert all(line[k]==("" if val is None else str(val)) for k,val in v.items())
    for tag in sorted(i for i in seen if i.startswith("manual_")):
        f=root/"evidence"/tag
        e=data(f/"entry.json")
        cells=[v for v in simulation if v["task"]==e["category"]]
        assert sorted(v["impratio"] for v in cells)==[100,200,400]
        with np.load(f/"trace.npz",allow_pickle=False) as orig:
            holder=orig["action"][:,7:]
            for v in cells:
                assert v["verified"] and v["original_calls_sha256"]==sha(f/"calls.json")
                assert v["source_action_sha256"]==e["replay"]["action_sha256"]
                assert v["holder_sha256"]==arr_hash(holder[:v["commands"]])
                if v["impratio"]==200:
                    assert all(v[k]==e["replay"][k] for k in ("action_sha256","qpos_sha256","force_sha256"))
                    assert v["physical_pass"]==e["physical_pass"]
                    continue
                with np.load(f/("solver_%s.npz"%v["impratio"]),allow_pickle=False) as z:
                    assert np.array_equal(orig["initial"],z["initial"])
                    assert np.array_equal(holder[:v["commands"]],z["action"][:,7:])
                    assert arr_hash(z["action"])==v["action_sha256"] and arr_hash(z["fn"])==v["force_sha256"]
                    if v["finished"]:
                        assert z["fn"].max()==v["peak_force_N"]
                        assert v["force_above_ms"]==int((z["fn"]>1.6).sum()*2)
                        assert ("force" in v["failed"])==(v["peak_force_N"]>1.60)
                        assert ("slip" in v["failed"])==(v["peak_shift_mm"]>3 or v["peak_slip_deg"]>4)
                        assert v["physical_pass"]==(not v["failed"])
    print("24 solver runs linked to the eight original action plans.")
    for tag1,tag2,cue in [("train_left","train_right",False),("fish_left","fish_right",False),("cue_01","cue_02",True)]:
        a,b=[root/"evidence"/("manual_"+t) for t in (tag1,tag2)]
        assert (sha(a/"prompt.txt")==sha(b/"prompt.txt"))==cue
        assert sha(a/"schema.json")==sha(b/"schema.json")
        for i in range(2):
            x,y=[data(d/"calls.json")[i] for d in (a,b)]
            assert x==y
            assert (sha(a/x["images"][0])==sha(b/y["images"][0]))==(not cue or i==0)
            if i==0:assert all(sha(a/img)==sha(b/img) for img in x["images"])
    print("8 independent sessions, 8 roll controls and 8 parked command hashes verified.")
    print("Checked trace consistency, requested rolls, ink, drift gates, camera pairs and film provenance.")
if __name__=="__main__":
    if not __debug__:raise SystemExit("Run without -O so checks remain active.")
    main(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parent)
