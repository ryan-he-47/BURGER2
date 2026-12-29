"""An opt-in paired layout experiment on v0.2 rigid scans. Zero training required."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
from bundle import SAMPLES,surface,write_json
from scan_rig import Patch,RayProbe
from robot import model
from scan_run import OUT as SCANS,attempt,record
from scan_metrics import measure,reasons

OUT=Path(__file__).resolve().parents[2]/"output"/"layout"
OBJECTS={"bottle":"bottle","ycb_apple":"apple"}
SIZES={"small":.28,"medium":.40,"large":.52}
AXIS=np.array([-.19,0,.19])
# All positions use +u to the right and +v up in a registered patch view.
NAMES=(("lower left","bottom center","lower right"),("middle left","center","middle right"),("upper left","top center","upper right"))
POS={name:np.array([AXIS[x],AXIS[y]]) for y,row in enumerate(NAMES) for x,name in enumerate(row)}
DEFAULT_SIZE="medium"
DEFAULT_POS="center"
GUARD_M=.0012
SPEEDS=(.70,.48)

def condition(asset,content,size=None,position=None):
    # Missing labels have one canonical demonstration. Keep scoring masks separate.
    name=OBJECTS[asset]
    if size is not None and size not in SIZES: raise ValueError(size)
    if position is not None and position not in POS: raise ValueError(position)
    words="a "+(size+" " if size else "")+content
    phrase=(" in the "+position+" of the square" if position else " in the square")
    return dict(instruction=f"Draw {words}{phrase} on the {name}.",
        size=size or DEFAULT_SIZE,position=position or DEFAULT_POS,score_size=size is not None,
        score_position=position is not None,category=content,asset=asset,frame="upright_patch_v1")

def place(p,source,spec):
    unit=p.span
    side=unit*SIZES[spec["size"]]
    center=unit*POS[spec["position"]]
    if np.max(abs(center))+side/2+GUARD_M>unit/2+1e-12:
        raise ValueError("Requested anchor and size are infeasible. Do not recenter or shrink.")
    target=surface(source,p,span=side)
    uv=target["uv"]+center
    assert np.max(np.abs(uv))+GUARD_M<=unit/2+1e-12
    xyz,n=p.lift(uv)
    return dict(uv=uv,offsets=target["offsets"],xyz_O=xyz,normal_O=n,span_m=side,
                center_m=center,patch_span_m=unit,frame="upright_patch_v1")

def score(uv,p,spec):
    if not len(uv): return dict(center_error_mm=None,span_error_mm=None,actual_pos=None,actual_size=None,
                           correct_pos=False,correct_size=False,ink_inside=False,clean_layout=False)
    lo,hi=uv.min(0),uv.max(0)
    middle=(lo+hi)/2
    edge=(hi-lo).max()
    a=min(POS,key=lambda k:np.linalg.norm(middle/p.span-POS[k]))
    b=min(SIZES,key=lambda k:abs(edge/p.span-SIZES[k]))
    dc=np.linalg.norm(middle-p.span*POS[spec["position"]])*1000
    ds=abs(edge-p.span*SIZES[spec["size"]])*1000
    inside=bool(abs(uv).max()+.00052<=p.span/2)
    return dict(center_error_mm=float(dc),span_error_mm=float(ds),cx_mm=float(middle[0]*1e3),
                cy_mm=float(middle[1]*1e3),long_side_mm=float(edge*1000),
                actual_pos=a,actual_size=b,correct_pos=a==spec["position"],correct_size=b==spec["size"],
                ink_inside=inside,clean_layout=bool(inside and dc<=.75 and ds<=.75))

def scenarios(a):
    for cat,uid in SAMPLES.items():
        for size in SIZES:
            for j,loc in enumerate(POS):
                k=f"{a}_{cat.split()[0]}_{size}_{j}"
                yield k,uid,condition(a,cat,size,loc)

def build(asset):
    p=Patch(asset)
    probe=RayProbe(model(p,"nominal"))
    check=probe.check(p.span)
    rows=[]
    for idx,(eid,uid,spec) in enumerate(scenarios(asset)):
        folder=OUT/"episodes"/eid
        if (folder/"entry.json").exists():
            rows.append(json.loads((folder/"entry.json").read_text(encoding="utf8")))
            continue
        folder.mkdir(exist_ok=True,parents=True)
        source=json.loads((SCANS/"sources"/f"qd_{uid}.json").read_text(encoding="utf8"))
        assert source["category"]==spec["category"]
        tgt=place(p,source,spec)
        strokes=np.split(tgt["uv"],tgt["offsets"][1:-1])
        np.savez_compressed(folder/"target.npz",**tgt)
        trials=[]
        for speed in SPEEDS:
            r=attempt(p,strokes,speed)
            stats,points,dense=measure(probe,p,strokes,r)
            failures=reasons(stats,check)
            stats.update(speed=speed,failed=failures)
            trials.append(stats)
            if not failures: break
        verified=record(folder,p,r,points,stats)
        note=score(verified["ink_uv"][verified["mark"]],p,spec)
        canonical=condition(asset,spec["category"])
        aliases=[spec]
        if spec["position"]==DEFAULT_POS: aliases.append(condition(asset,spec["category"],spec["size"]))
        if spec["size"]==DEFAULT_SIZE: aliases.append(condition(asset,spec["category"],position=spec["position"]))
        if spec["position"]==DEFAULT_POS and spec["size"]==DEFAULT_SIZE: aliases.append(canonical)
        fingerprint=hashlib.sha256(r["qpos"][0].tobytes()+r["qvel"][0].tobytes()).hexdigest()
        entry=dict(id=eid,**spec,uid=uid,layout=note,aliases=aliases,checks=trials,init=fingerprint,
                   measured_ok=not failures and note["clean_layout"],commands=len(r["action"]),
                   contact_samples=int(r["mark"].sum()),joint_replay=True)
        write_json(folder/"entry.json",entry)
        rows.append(entry)
        if idx%9==8 or not entry["measured_ok"]:
            print(eid,idx+1,"of 54",failures,round(note.get("center_error_mm") or 0,3),flush=True)
    assert len({r["init"] for r in rows})==1
    write_json(OUT/f"{asset}.json",dict(episodes=rows,verified=len(rows),mesh=check))
    model.cache_clear()

def collect():
    allrows=[]
    for asset in OBJECTS:
        rows=json.loads((OUT/f"{asset}.json").read_text(encoding="utf8"))["episodes"]
        assert len(rows)==54 and len({r["init"] for r in rows})==1
        allrows.extend(rows)
    seen={}
    labels=[]
    for r in allrows:
        for v in r["aliases"]:
            k=v["instruction"]
            assert k not in seen and v["size"]==r["size"] and v["position"]==r["position"]
            seen[k]=r["id"]
            labels.append(dict(episode=r["id"],source_id=r["uid"],**v))
    assert len(labels)==160
    condensed=[]
    for r in allrows:
        q=r["checks"][-1]
        condensed.append(dict(id=r["id"],instruction=r["instruction"],asset=r["asset"],uid=r["uid"],size=r["size"],
           position=r["position"],**r["layout"],pass_all=r["measured_ok"],attempts=len(r["checks"]),
           coverage_075=q["coverage_075"],coverage_015=q["coverage_015"],force_peak_N=q["peak_force_N"],failed=",".join(q["failed"])))
    for file,rows in (("measured.csv",condensed),("prompts.csv",labels)):
        with (OUT/file).open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    def quant(k):
        return dict(zip(("min","median","p95","max"),np.percentile([r[k] for r in condensed if r[k]!=None],[0,50,95,100]).tolist()))
    report=dict(n=len(condensed),aliases=len(labels),sources=len(SAMPLES),layout_frame="upright_patch_v1",
         units="meters in files, millimeters in statistics",side_fraction=SIZES,anchor_fraction={k:v.tolist() for k,v in POS.items()},
         checks={k:sum(bool(r[k]) for r in condensed) for k in ("correct_pos","correct_size","clean_layout","ink_inside","pass_all")},
         retries=sum(r["attempts"]>1 for r in condensed),stats={k:quant(k) for k in ("span_error_mm","center_error_mm","coverage_075","coverage_015","force_peak_N")},
         actual_side_range_mm={k:[min(v),max(v)] for k in SIZES for v in [[r["long_side_mm"] for r in condensed if r["size"]==k and r["long_side_mm"]!=None]]},
         position_accuracy_if_centered=1/9,size_accuracy_if_medium=1/3,both_if_fixed=1/27)
    write_json(OUT/"report.json",report)
    print(report["checks"],"retries",report["retries"],report["actual_side_range_mm"])
if __name__=="__main__":
    pa=argparse.ArgumentParser()
    pa.add_argument("asset",choices=[*OBJECTS,"collect"])
    pa.add_argument("--profile",choices=("initial","slow"),default="initial")
    args=pa.parse_args()
    if args.profile=="slow":
        OUT=OUT/"slow"
        SPEEDS=(.36,)
    collect() if args.asset=="collect" else build(args.asset)
