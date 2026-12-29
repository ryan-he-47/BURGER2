"""Closed-loop simulation with explicit support references, for independent layouts."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np
from rig import (Setup, Solver, PARK,DOWN,SUPPORT_ARM,grip_pose,DT_CMD,SUB,DT,ROOT,DEFAULTS,Patch)
from tasks import load_source,condition,curves,write_json,read_json,json_lines
from motion import ease, BACK
from paths import DRAW,TRAVEL,SETTLE,LIFT,AIR,PRELOAD,TIP_R
from robot import F_STAR, model
from physics import Physics, OPEN
from quality import certify,metrics,poses
from scan_rig import RayProbe
from band import Band,trajectory,assess
from station import build,Layout,OUT
from between import make, Limits

SEED=np.array([-.67381018,.61705022,.85259756,-2.47686481,1.54501131,2.02704270,1.00165084])


def support(cfg,p,ik,plan,seed):
    origin=cfg.origin(p)
    ik.solve(PARK,DOWN)
    poses,grip=[],[]
    # Preserve the same arm start across +X grasp choices on each carrier.
    base=DEFAULTS.get(cfg.asset,cfg)
    rest=plan["wrist"][0,0]
    for i,(back,height,roll,finger) in enumerate(plan["wrist"]):
        if back==rest:
            goal=grip_pose(base,origin,back=BACK,height=height,angle=roll)
        else:
            goal=grip_pose(cfg,origin,back=back,height=height,angle=roll)
        poses.append(goal)
        grip.append(ik.solve(*goal,support=True,init=seed if i==0 else None))
    return poses,np.array(grip)


def drive(m,ik,plan,a,b,goals,q,jaw,initial=None):
    n=len(q)
    ik.d.qpos[SUPPORT_ARM]=q[0]
    ik.d.qpos[15:17]=OPEN
    if initial is None:
        initial=ik.d.qpos.copy()
    sim=Physics(m,initial,n)
    depth=0.
    pen=initial[:7].copy()
    plan.update(action=np.empty((n,15),np.float32),correction=np.zeros(n),
                pen_goal_W=np.empty((n,3)),pen_axis_W=np.empty((n,3)))
    for j in range(n):
        k=min(j+1,n-1)
        goal,axis=PARK,DOWN
        if a<=k<b:
            ph=plan["phase"][j]
            if ph in (SETTLE,DRAW):
                depth=np.clip(depth+DT_CMD*np.clip(.009*(F_STAR-sim.fbar),-.012,.012),-.0035,.0035)
            elif ph!=LIFT:
                depth=0.
            center,rot=sim.pose()
            inc=goals[k][1]@goals[j][1].T
            center,rot=goals[k][0]+inc@(center-goals[j][0]),inc@rot
            h=plan["height"][k]
            normal=rot@plan["normal"][k]
            delta=depth*np.clip((AIR-h)/(AIR+PRELOAD),0.,1.)
            goal=center+rot@plan["ref"][k]+(TIP_R+h-delta)*normal
            axis=-normal
            plan["correction"][j]=delta
            if k<a+26:
                f=ease((k-a+1)/27.)
                goal=(1-f)*PARK+f*goal
                axis=(1-f)*DOWN+f*axis
                axis/=np.linalg.norm(axis)
            last=(goal,axis)
        elif b<=k<b+27:
            f=ease((k-b+1)/27.)
            goal=(1-f)*last[0]+f*PARK
            axis=(1-f)*last[1]+f*DOWN
            axis/=np.linalg.norm(axis)
        if a<=k<b+27:
            pen=ik.solve(goal,axis)
        plan["pen_goal_W"][j]=goal
        plan["pen_axis_W"][j]=axis
        plan["action"][j]=np.r_[pen,q[k],jaw[k]]
        sim.tick(plan["action"][j].astype(float))
    return sim.finish(),sim.violations


def seam_diagnostics(plan,data,parts):
    draw=np.repeat(plan["phase"]==DRAW,SUB)
    mark=data["mark"]
    touch=draw|mark
    tilt=np.degrees(np.arccos(np.clip(-data["axis_W"][touch,2],-1,1)))
    theta=plan["wrist"][:,2]
    moving=np.repeat(np.abs(np.diff(theta,append=theta[-1]))>1e-8,SUB)
    point=data["contact_O"]
    seams=[]
    for row in parts:
        if not row["restart"]:
            continue
        j=row["segment"]
        prev=np.flatnonzero(mark & np.repeat(plan["stroke"]==j-1,SUB))
        nxt=np.flatnonzero(mark & np.repeat(plan["stroke"]==j,SUB))
        if not len(prev) or not len(nxt):
            seams.append(dict(segment=j,gap_mm=None))
            continue
        l,r=prev[-1],nxt[0]
        seams.append(dict(segment=j,gap_mm=float(1000*np.linalg.norm(point[l]-point[r])),
                         lift_s=float((r-l)*DT),unmarked=bool(not mark[l+1:r].any())))
    return dict(peak_contact_tilt_deg=float(tilt.max()),marks_during_roll=int(np.sum(moving & mark)),
                penup_transitions=len(parts)-1,interruptions=len(seams),seams=seams,
                relative_shift_max_mm=max((x["gap_mm"] or 0 for x in seams),default=0),
                max_roll_rate=float(np.abs(np.diff(theta[plan["stage"]=="write"])).max()/DT_CMD))


def check_extra(s,ext,limits):
    s.update(ext)
    if s["marks_during_roll"]:
        s["failed"].append("moved_while_marking")
    if s["peak_contact_tilt_deg"]>limits.tilt_deg:
        s["failed"].append("contact_tilt")
    if any(r["gap_mm"] is None or r["gap_mm"]>.75 or not r["unmarked"] for r in s["seams"]):
        s["failed"].append("restart_gap")


def save_layers(out,e,cfg,p,plan,data,ink,tgt,ref):
    folder=out/"episodes"/e["id"]
    folder.mkdir(exist_ok=True,parents=True)
    for name,arrays in dict(plan=plan,poses=poses(cfg,p,plan,data),ink=ink,target=tgt,reference=ref,
                              dynamics={k:v for k,v in data.items() if k not in ("T_WO","T_WH")}).items():
        path=folder/(name+".npz")
        np.savez_compressed(path,**arrays)
        e["files"][name]=path.relative_to(out).as_posix()


def trial(out,eid,cfg,p,layout,src,tgt,strokes,spec,limits=Limits(),speed=.52,seed=None,m=None,probe=None):
    e=dict(id=eid,asset=p.key,category=src["category"],source_id=src["key_id"],spec=spec,
           layout=asdict(layout) if layout else None,cfg=asdict(cfg),limits=asdict(limits),speed=speed,
           accepted=False,files={},mode="segmented",failed=[])
    folder=out/"episodes"/eid
    folder.mkdir(exist_ok=True,parents=True)
    srcfile=out/"sources"/(src["key_id"]+".json")
    if not srcfile.exists():
        write_json(srcfile,src)
    elif read_json(srcfile)!=src:
        raise ValueError("source conflict")
    e["files"]["source"]=srcfile.relative_to(out).as_posix()
    try:
        if m is None:
            m=build(cfg,p,layout)
        plan,a,b,parts=make(cfg,p,strokes,limits,speed)
        e["parts"]=parts
        ik=Solver(m)
        if seed is None and layout is not None:
            seed=SEED
        e["ik_seed"]=None if seed is None else list(seed)
        goals,q=support(cfg,p,ik,plan,seed)
        data,other=drive(m,ik,plan,a,b,goals,q,plan["wrist"][:,3])
        proof=certify(m,plan,data,other)
        if isinstance(p,Band):
            s,ink,ref=assess(cfg,m,p,plan,data,other,strokes)
        else:
            if probe is None:
                probe=RayProbe(model(p,"nominal"))
            s,ink,ref=metrics(m,cfg,p,probe,probe.check(p.span),strokes,spec,plan,data,other)
        check_extra(s,seam_diagnostics(plan,data,parts),limits)
        e.update(metrics=s,failed=s["failed"],accepted=not s["failed"],replay=proof)
        save_layers(out,e,cfg,p,plan,data,ink,tgt,ref)
        print(eid,"PASS" if e["accepted"] else e["failed"],[round(float(s[k]),3) for k in (
              "coverage_075","excess_075","peak_contact_tilt_deg","peak_force_N","peak_shift_mm",
              "peak_slip_deg","arm_speed_ratio","interruptions","relative_shift_max_mm")],other,flush=True)
    except ValueError as exc:
        e.update(failed=["planning"],error=str(exc))
        print(eid,"failed",exc,flush=True)
    write_json(folder/"entry.json",e)
    return e


def demo(dest,widths,same,limits,speed,only):
    for key in (["bottle","ycb_apple"] if only!="band" else []):
        cfg=DEFAULTS[key]
        p=Patch(key)
        layout=Layout() if same else None
        m=build(cfg,p,layout)
        probe=RayProbe(model(p,"nominal"))
        for cat in ("fish","worm","smiley face","heart"):
            src=load_source(cat)
            spec=condition(key,cat,"large","center")
            tgt,strokes=curves(p,src,spec)
            trial(dest,key+"_"+cat.replace(" ","_"),cfg,p,layout,src,tgt,strokes,spec,
                  limits,speed,m=m,probe=probe)
    if only=="short":
        return
    p=Band()
    for w in widths:
        grasp=read_json(ROOT/f"output/dual/band/selected/grasp_{w}.json")["selected"]
        cfg=replace(DEFAULTS["bottle"],grip_x=grasp["x_mm"]/1000)
        src,tgt,strokes=trajectory(p,"fish",w)
        trial(dest,"band_"+str(w),cfg,p,Layout() if same else None,src,tgt,strokes,dict(arc_mm=w),limits,speed)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("folder")
    cli.add_argument("--same",action="store_true")
    cli.add_argument("--only",choices=["short","band","all"],default="all")
    cli.add_argument("--widths",nargs="+",type=int,default=[120,72,90,105])
    cli.add_argument("--tilt",type=float,default=42.)
    cli.add_argument("--speed",type=float,default=.52)
    args=cli.parse_args()
    demo(OUT/args.folder,args.widths,args.same,Limits(tilt_deg=args.tilt),args.speed,args.only)
