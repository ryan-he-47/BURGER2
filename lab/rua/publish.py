"""Assemble the English offline explorer and portable audit data from verified trials."""
import argparse,csv,json,shutil,hashlib
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image
from experiment import DEST,CACHE,CASES,CORE,CUES,read,dump,digest,goal,convert
from sheet import NAMES,ORDER,sheet,signals
from stability import display_curves,load_curves,draw_summary
from evaluate import load_np
from rig import SUB,DT
from quality import sha_array

SOURCE=Path(__file__).resolve().parent
EVIDENCE=DEST/"evidence"
def miniature(folder):
    """Decimate visual marks by travel distance. Never join distinct bursts of contact."""
    with np.load(folder/"ink.npz") as f:
        xy=f["uv"]*1000
        t=f["physics_step"]
    if not len(t):return []
    with np.load(folder/"plan.npz") as f:ids=f["stroke"][t//SUB]
    cut=1+np.flatnonzero((np.diff(t)!=1)|(np.diff(ids)!=0))
    out=[]
    for group in np.split(np.arange(len(t)),cut):
        points=xy[group]
        dd=np.r_[0.,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
        keep=group[np.unique(np.r_[np.searchsorted(dd,np.arange(0.,dd[-1],.10)),len(group)-1])]
        out.append(dict(segment=int(ids[group[0]]),p=np.c_[xy[keep].round(3),t[keep]*2].tolist()))
    return out

def pack_run(mode,name):
    tag=mode+"_"+name
    f=DEST/"episodes"/tag
    e=read(f/"entry.json")
    assert e["replay"]["verified"] and e["id"]==tag
    raw=CACHE/e["raw"]
    d=EVIDENCE/tag
    d.mkdir(parents=True,exist_ok=True)
    for v in ["calls.json","params.json","state.json","trace.npz"]:
        shutil.copyfile(raw/v,d/v)
    if mode=="manual":
        for v in ["client.json","prompt.txt","schema.json"]:shutil.copyfile(raw/v,d/v)
    calls=read(raw/"calls.json")
    for c in calls:
        for image in c.get("images",[]):
            assert Path(image).name==image
            shutil.copyfile(raw/image,d/image)
    state=read(raw/"state.json")
    act=load_np(raw/"trace.npz")
    assert sha_array(act["action"])==e["replay"]["action_sha256"]
    drift=read(f/"drift.json")
    for v in ["drift.json","ink.npz","target.npz","plan.npz","grip.npz"]:shutil.copyfile(f/v,d/v)
    public={k:v for k,v in e.items() if k not in ("raw","files")}
    public["files"]={k:k+".npz" for k in ["ink","target","plan","trace","grip"]}
    if mode=="manual" and (DEST/"audit/solver.json").is_file():
        for ratio in (100,400):
            file=f"solver_{ratio}.npz"
            shutil.copyfile(DEST/"solver"/name/str(ratio)/"trace.npz",d/file)
            public["files"][f"solver_{ratio}"]=file
    dump(d/"entry.json",public)
    s=e["metrics"]
    b=s["ink_box"] or {}
    a=s["commanded_box"] or {}
    md=drift["measured"]
    parked=drift.get("parked")
    row=dict(id=tag,group="visual" if name in CUES else "language",source=e["source"],mode=mode,
             signal=CUES.get(name,""),finished=s["finished"],verified=e["replay"]["verified"],
             physical_pass=e["physical_pass"],failed="|".join(e["failed"]),layout_pass=e["layout_pass"],
             tools=s["tool_calls"] if mode=="manual" else "",paint_calls=s["paint_calls"],
             rejected=len(s["rejected_calls"]),points=s["input_points"],segments=s["pen_segments"],
             turns=s["turns_between_segments"],total_roll_deg=s["requested_travel_deg"],
             plan_width_mm=a.get("width_mm"),plan_height_mm=a.get("height_mm"),
             ink_width_mm=b.get("width_mm"),ink_height_mm=b.get("height_mm"),
             ink_arc_deg=b.get("angle_deg"),centre_error_mm=b.get("center_error_mm"),
             static_upper_fraction=s["chart_bound"]["best_static_length_fraction"],
             ink_contact_s=s["ink_steps"]*DT,mark_during_roll_steps=s.get("marks_during_roll"))
    for k in ["duration_s","target_length_mm","coverage_075","excess_075","draw_in_band","longest_gap_ms",
              "peak_force_N","draw_mae_N","peak_contact_tilt_deg","normal_error_p95_deg","peak_shift_mm",
              "peak_slip_deg","minimum_pad_N","peak_pad_N","arm_speed_ratio","release_ok","return_com_error_mm"]:
        row[k]=s.get(k)
    gaps=[r["gap_mm"] for r in s["endpoint_pairs"] if r["gap_mm"] is not None]
    row.update(shared_endpoint_pairs=len(s["endpoint_pairs"]),worst_endpoint_gap_mm=max(gaps,default=None),
        shift_peak_stage=md["shift_peak"]["stage"],first_drift_failure_stage=(md["onset"] or {}).get("stage"),
        writing_peak_mm=md["writing_peak_mm"],writing_peak_deg=md["writing_peak_deg"],
        grip_centre_peak_mm=md["grip_peak"]["grip_point_mm"],com_peak_mm=md["centre_peak"]["centre_mm"],
        parked_peak_mm=parked["shift_peak"]["shift_mm"] if parked else "",
        parked_peak_deg=parked["rotation_peak"]["rotation_deg"] if parked else "",
        parked_drift_pass=drift.get("parked_drift_gate",""),action_sha256=e["replay"]["action_sha256"])
    curves=load_curves(tag)
    row.update(force_above_ms=int((curves["tip_N"]>1.6).sum()*2),
               drift_above_ms=int(((curves["shift_mm"]>3)|(curves["angle_deg"]>4)).sum()*2),
               first_drift_s=(md["onset"] or {}).get("time_s"))
    display=dict(row=row,rolls=np.round(s["rolls_deg"],3),ink=miniature(f),
                 paths=[np.round(1000*np.array(q),4).tolist() for q in state["original_m"]],
                 segments=[dict(roll=round(float(np.degrees(r["roll_rad"])),3),call=r["paint_call"]) for r in e["parts"]],
                 drift=dict(onset=md["onset"],peak=md["shift_peak"]))
    if mode=="manual":
        display.update(calls=calls,final=e["agent"]["final"],prompt=(d/"prompt.txt").read_text(encoding="utf8"),
                       curves=display_curves(curves))
        if (DEST/"audit/solver.json").is_file():
            display["sensitivity"]=sorted([v for v in read(DEST/"audit/solver.json") if v["task"]==name],key=lambda v:v["impratio"])
    return row,display

def compare(tag1,tag2):
    a,b=[EVIDENCE/("manual_"+n) for n in (tag1,tag2)]
    logs=[read(d/"calls.json") for d in [a,b]]
    report=dict(names=[tag1,tag2],same_prompt=digest(a/"prompt.txt")==digest(b/"prompt.txt"),
                same_tool_schema=digest(a/"schema.json")==digest(b/"schema.json"),
                pre_pick=[],post_pick=[])
    for i,key,func in [(0,"pre_pick","observe"),(1,"post_pick","pick_up")]:
        x,y=[q[i] for q in logs]
        assert x["name"]==y["name"]==func
        report[key+"_non_image_equal"]={k:v for k,v in x.items() if k!="images"}=={k:v for k,v in y.items() if k!="images"}
        for img in x["images"]:
            p,q=[np.asarray(Image.open(d/img)) for d in (a,b)]
            changed=np.any(p!=q,axis=2)
            r,c=np.where(changed)
            report[key].append(dict(file=img,changed_pixels=int(changed.sum()),
                bounds_xyxy=[int(c.min()),int(r.min()),int(c.max()),int(r.max())] if len(r) else None,
                same_bytes=digest(a/img)==digest(b/img)))
    return report

def make(partial=False):
    rows=[]
    views=[]
    for n in ORDER:
        if partial and not (DEST/"episodes"/("replan_"+n)/"drift.json").exists():continue
        manual,m=pack_run("manual",n)
        control,c=pack_run("replan",n)
        rows.extend([manual,control])
        assert m["paths"]==c["paths"]
        assert read(EVIDENCE/("manual_"+n)/"state.json")["original_m"]==read(EVIDENCE/("replan_"+n)/"state.json")["original_m"]
        views.append(dict(id=n,title=NAMES[n],goal=goal(n),manual=m,auto=c))
    assert views
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/"runs.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    dump(DEST/"runs.json",rows)
    bundle=DEST/"assets"
    bundle.mkdir(exist_ok=True,parents=True)
    (bundle/"data.js").write_text("window.BOTTLE_RUNS="+json.dumps(views,default=convert,
          ensure_ascii=False,allow_nan=False,separators=(",",":"))+";\n",encoding="utf8")
    for v in ["index.html","viewer.js","charts.js","style.css","PROTOCOL.md"]:
        if (SOURCE/v).exists():shutil.copyfile(SOURCE/v,DEST/v)
    if (SOURCE/"annotations.json").exists():
        notes=read(SOURCE/"annotations.json")
        dump(DEST/"annotations.json",notes)
        with (bundle/"data.js").open("a",encoding="utf8") as f:
            f.write("window.NOTES="+json.dumps(notes,ensure_ascii=False)+";\n")
    sheet()
    if not partial:
        assert {v["id"] for v in views}==set(CASES)
        draw_summary()
        contrasts=[compare(*pair) for pair in [("fish_right","fish_left"),("train_left","train_right"),tuple(CUES)]]
        assert all(not p["same_prompt"] for p in contrasts[:-1])
        assert all(p["pre_pick_non_image_equal"] and p["post_pick_non_image_equal"] and p["same_tool_schema"]
                   and all(g["same_bytes"] for g in p["pre_pick"]) for p in contrasts)
        assert contrasts[-1]["same_prompt"] and contrasts[-1]["post_pick"][0]["changed_pixels"]>0
        for p in contrasts[:-1]:assert all(g["same_bytes"] for g in p["post_pick"])
        dump(DEST/"audit/comparisons.json",contrasts)
        signals()
        failed=CACHE/"manual_eight_1"
        assert not (failed/"calls.json").exists()
        dump(DEST/"audit/launch.json",dict(started_trials=len(views),excluded_before_observe=[
              dict(task="eight",client=read(failed/"client.json"),tool_calls=0,
                   reason="Client failed to initialise in the local sandbox. No robot commands were issued.")]))
    print(len(views),"agent sessions and",len(views),"matched controls exported.")

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--partial",action="store_true")
    make(cli.parse_args().partial)
