"""Post-hoc simulator sensitivity at frozen tool arguments. No inference or trajectory search."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import argparse,csv
import numpy as np
import mujoco as mj
from experiment import DEST,CACHE,CASES,digest,read,dump
from station_live import Station,Invalid,box
from physics import replay
from quality import sha_array
from station import build
from band import assess
from teacher import check_extra,seam_diagnostics
from between import Limits
from evaluate import load_np
RATIOS=(200,100,400)
def run_cell(case):
    name,ratio=case
    base=DEST/"episodes"/("manual_"+name)
    parent=read(base/"entry.json")
    raw=CACHE/parent["raw"]
    calls=read(raw/"calls.json")
    saved=load_np(raw/"trace.npz")
    # Start from the identical measured configuration, grasp, motion limits and object.
    s=Station("manual",solver_ratio=ratio)
    assert s.m.opt.cone==mj.mjtCone.mjCONE_ELLIPTIC and s.m.opt.impratio==ratio
    assert asdict(s.cfg)==dict(parent["cfg"],solver_ratio=float(ratio))
    assert asdict(s.layout)==parent["layout"] and np.array_equal(s.init,saved["initial"])
    assert not any(c["error"] for c in calls)
    stop=None
    for call in calls:
        s.call_no=call["call"]
        kind=call["name"]
        try:
            if kind=="pick_up":s.pick()
            elif kind=="paint":s.paint(**call["arguments"])
            elif kind=="finish":s.finish()
            else:assert kind=="observe"
        except Invalid as exc:
            stop="rejected: "+str(exc);break
        if s.halt:
            stop=s.halt;break
        assert s.sim.i==call["end_step"]
    action=np.asarray(s.actions,np.float32)
    assert np.array_equal(saved["action"][:len(action),7:],action[:,7:]),(case,"holder mismatch")
    # Fresh model and physics instance. No controller, model queries or reference path in replay.
    m=build(s.cfg,s.p,s.layout)
    data,other=replay(m,s.init,action)
    live=s.sim
    assert other==live.violations
    for key,v in live.a.items():
        assert np.array_equal(data[key],v[:live.i],equal_nan=True),(case,key)
    assert np.array_equal(live.d.qpos,data["final_qpos"]) and np.array_equal(live.d.qvel,data["final_qvel"])
    proof=dict(verified=True,action_sha256=sha_array(action),qpos_sha256=sha_array(data["qpos"]),
               force_sha256=sha_array(data["fn"]))
    report=dict(task=name,impratio=ratio,finished=s.ended,commands=len(action),duration_s=s.duration,
        original_calls_sha256=digest(raw/"calls.json"),holder_sha256=sha_array(action[:,7:]),
        source_action_sha256=parent["replay"]["action_sha256"],**proof)
    if s.ended and stop is None:
        assert len(action)==len(saved["action"])
        assert np.array_equal(s.plan["wrist"],load_np(raw/"plan.npz")["wrist"])
        plan={**s.plan,"action":action}
        stats,ink,_=assess(s.cfg,m,s.p,plan,data,other,s.original)
        check_extra(stats,seam_diagnostics(plan,data,s.meta),Limits())
        inkbox=box(ink["uv"]*1000)
        report.update(physical_pass=not stats["failed"],failed="|".join(stats["failed"]),
            layout_pass=bool(inkbox and inkbox["size_ok"] and inkbox["center_ok"]),
            ink_width_mm=inkbox["width_mm"] if inkbox else None,
            ink_height_mm=inkbox["height_mm"] if inkbox else None,
            force_above_ms=int((data["fn"]>1.6).sum()*2))
        for field in ("peak_shift_mm","peak_slip_deg","peak_force_N","coverage_075","excess_075",
                      "draw_in_band","peak_contact_tilt_deg","minimum_pad_N","return_com_error_mm",
                      "release_ok","marks_during_roll"):
            report[field]=stats[field]
        if ratio==200:
            assert all(v==parent["replay"][k] for k,v in proof.items())
            assert report["physical_pass"]==parent["physical_pass"] and report["layout_pass"]==parent["layout_pass"]
            assert all(stats[k]==parent["metrics"][k] for k in stats if k!="seams")
    else:
        report.update(physical_pass=False,layout_pass=False,failed=stop or "incomplete")
    folder=DEST/"solver"/name/str(ratio)
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/"trace.npz",initial=s.init,action=action,fn=data["fn"],
                        final_qpos=data["final_qpos"],final_qvel=data["final_qvel"])
    dump(folder/"result.json",report)
    print(name,ratio,report["failed"] or "pass",*(round(report.get(k,0),3) for k in
            ["peak_shift_mm","peak_slip_deg","peak_force_N"]),flush=True)
    return report

def run(args):
    cases=[(n,r) for n in CASES for r in RATIOS]
    if args.only:cases=[x for x in cases if x[0]==args.only]
    if args.jobs==1:
        rows=list(map(run_cell,cases))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows=list(pool.map(run_cell,cases))
    if not args.only:
        assert len(rows)==len(CASES)*len(RATIOS)
        dump(DEST/"audit/solver.json",rows)
        cols=list(dict.fromkeys(k for row in rows for k in row))
        with (DEST/"audit/solver.csv").open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        for r in RATIOS:print("impratio",r,"passed",sum(x["physical_pass"] for x in rows if x["impratio"]==r))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only",choices=CASES)
    p.add_argument("--jobs",type=int,default=3)
    run(p.parse_args())
