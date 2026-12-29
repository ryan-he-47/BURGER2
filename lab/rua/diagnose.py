"""Separate drift during drawing, landing and release. Hold duration fixed for the parked-pen check."""
import argparse
import numpy as np
from station import build,Layout
from rig import Setup,SUB,DT
from physics import replay,hand_relative,slip
from band import Band
from quality import sha_array
from experiment import DEST,CASES,read,dump
from evaluate import load_np

def frame_report(data,stage,cfg,curves=None,prefix=""):
    n=len(stage)
    idx=np.arange(n)
    anchor=np.flatnonzero(stage=="clamp")[-1]
    release=np.flatnonzero(stage=="open")[0]
    interval=(idx>=anchor)&(idx<release)
    firstwrite=np.flatnonzero(stage=="write")[0]
    lastwrite=np.flatnonzero(stage=="write")[-1]
    rel=hand_relative(data)
    dx,degrees=slip(data,anchor)
    def drift(point):
        t=rel[:,:,:3]@point+rel[:,:,3]
        return 1e3*np.linalg.norm(t-t[anchor],axis=1)
    centre=drift(np.array([0.,0.,-cfg.radius_m]))
    grip=drift(cfg.grip_center)
    if curves is not None:
        # Only the closed grasp interval is defined, from the reference clamp to just before open.
        if not prefix:
            curves.update(first_step=anchor,stop_step=release,dt_s=DT,
                          write_begin_step=firstwrite,write_stop_step=lastwrite+1)
        assert curves["first_step"]==anchor and curves["stop_step"]==release
        for field,values in [("shift_mm",dx),("angle_deg",degrees),("com_mm",centre),
                             ("grip_mm",grip),("tip_N",data["fn"])]:
            curves[prefix+field]=values[anchor:release].copy()
    def describe(i):
        return dict(time_s=i*DT,stage=stage[i],shift_mm=dx[i],rotation_deg=degrees[i],
                    centre_mm=centre[i],grip_point_mm=grip[i],base_N=data["base_N"][i],
                    pad_N=data["pad_N"][i],pen_N=data["fn"][i])
    def where_max(x):return int(np.argmax(np.where(interval,x,-np.inf)))
    violation=interval & ((dx>3)|(degrees>4))
    return dict(shift_peak=describe(where_max(dx)),rotation_peak=describe(where_max(degrees)),
                centre_peak=describe(where_max(centre)),grip_peak=describe(where_max(grip)),
                onset=describe(np.flatnonzero(violation)[0]) if violation.any() else None,
                violation_s=violation.sum()*DT,writing_peak_mm=dx[stage=="write"].max(),
                writing_peak_deg=degrees[stage=="write"].max(),
                write_start=describe(firstwrite),write_end=describe(lastwrite),
                at_last_clamp=describe(anchor),last_before_open=describe(release-1),
                by_stage=[dict(stage=k,start_s=l*DT,end_s=r*DT,max_mm=dx[l:r].max(),max_deg=degrees[l:r].max(),
                          max_grip_mm=grip[l:r].max(),max_base_N=data["base_N"][l:r].max(),
                          max_pen_N=data["fn"][l:r].max())
                          for l,r in zip(np.r_[anchor,1+np.flatnonzero(stage[anchor:release-1]!=stage[anchor+1:release])+anchor],
                                         np.r_[1+np.flatnonzero(stage[anchor:release-1]!=stage[anchor+1:release])+anchor,release])
                          for k in [stage[l]] if r>l])

def diagnose(tag):
    base=DEST/"episodes"/tag
    e=read(base/"entry.json")
    assert e["replay"]["verified"]
    if not e["metrics"]["finished"] or not e["metrics"]["pen_segments"]:return
    cfg=Setup(**e["cfg"])
    p=load_np(base/"plan.npz")
    d=load_np(base/"dynamics.npz")
    with np.load(base/"poses.npz") as f:
        d.update({k:f[k][:,:3,:] for k in ("T_WO","T_WH")})
    stage=np.repeat(p["stage"],SUB)
    series={}
    diag=frame_report(d,stage,cfg,series)
    assert np.isclose(diag["shift_peak"]["shift_mm"],e["metrics"]["peak_shift_mm"])
    assert np.isclose(diag["rotation_peak"]["rotation_deg"],e["metrics"]["peak_slip_deg"])
    record=dict(id=tag,measured=diag,source_sha256=e["replay"]["action_sha256"])
    if e["mode"]=="manual":
        actions=p["action"].copy()
        initial=d["qpos"][0]
        actions[:,:7]=initial[:7]
        assert np.array_equal(p["action"][:,7:],actions[:,7:])
        m=build(cfg,Band(),Layout(**e["layout"]))
        parked,other=replay(m,initial,actions)
        assert not parked["fn"].any() and not other
        reference=frame_report(parked,stage,cfg,series,"parked_")
        record.update(parked=reference,parked_action_sha256=sha_array(actions),
                      parked_qpos_sha256=sha_array(parked["qpos"]),parked_peak_pen_N=parked["fn"].max(),
                      parked_min_pad_N=parked["pad_N"][(stage=="write")].min(),
                      parked_drift_gate=bool(reference["onset"] is None))
        print(tag,"peak / rotation / stage",
              round(diag["shift_peak"]["shift_mm"],3),round(diag["rotation_peak"]["rotation_deg"],3),
              diag["shift_peak"]["stage"],"writing",round(diag["writing_peak_mm"],3),
              "parked",round(reference["shift_peak"]["shift_mm"],3),round(reference["rotation_peak"]["rotation_deg"],3),flush=True)
    if (base/"drift.json").exists():
        before=read(base/"drift.json")
        assert before["source_sha256"]==record["source_sha256"]
        if "parked_qpos_sha256" in before:
            assert record["parked_qpos_sha256"]==before["parked_qpos_sha256"]
    np.savez_compressed(base/"grip.npz",**series)
    dump(base/"drift.json",record)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names",nargs="+",choices=CASES)
    for name in cli.parse_args().names:
        for mode in ["manual","replan"]:
            diagnose(mode+"_"+name)
