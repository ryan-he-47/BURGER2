"""Screen end-grasp candidates against the entire object-relative pen path."""
import argparse
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

from rig import (PARK, DOWN, Patch, DEFAULTS, GRIP_TCP, ELEVATION, DT_CMD, Solver, scene,
                 grip_pose, OUT)
from physics import OPEN
from paths import TIP_R, program
from tasks import load_source, curves, condition, write_json, read_json
from band import Band, trajectory, test, ROOT_BAND

GRASP_STEP = .003
TOOL_MARGIN = .0035
PALM_MARGIN = .003
OPEN_MARGIN = .0015


def search_x(cfg, patch):
    """Only a parallel-jaw approach from local +X. No general grasp claim."""
    end = float(patch.v[:,0].max())
    # Conservative depth of the hand cavity, plus room for the finger pads.
    start = np.ceil((end-.0335)*1000)*.001
    return np.arange(max(start,0.), end-.010, GRASP_STEP)


def geometry(m, patch, cfg, paths, speed):
    """Build a scratch scene. Distances are measured here, not on the live simulation."""
    solver = Solver(m)
    d = solver.d
    solver.solve(PARK, DOWN)
    origin = cfg.origin(patch)
    palm, left, right = [m.body(f"support_{k}").id for k in ("hand","left_finger","right_finger")]
    def parts(body):
        return np.flatnonzero((m.geom_bodyid==body)&(m.geom_contype!=0)).tolist()
    pad_groups = [parts(left),parts(right)]
    obstacles = parts(palm)+parts(left)+parts(right)
    skin, tip, barrel = [m.geom(k).id for k in ("skin","tip","barrel")]
    prog = program(paths, patch, period=DT_CMD*speed, common_start=True)
    n = prog["normal"]
    nib = origin+prog["ref"]+(TIP_R+prog["height"])[:,None]*n
    # Free roll: a capsule is invariant under rotations about its axis.
    y = np.cross(n,[1.,0.,0.])
    y /= np.linalg.norm(y,axis=1,keepdims=True)
    rot = np.stack((np.cross(y,n),y,n),axis=2)
    assert np.allclose(np.linalg.det(rot),1.)
    def dist(g,h,cut=.012):
        return mj.mj_geomDistance(m,d,g,h,cut,None)
    results=[]
    for x in search_x(cfg,patch):
        c=replace(cfg,grip_x=float(x))
        solver=Solver(m)
        d = solver.d
        solver.solve(PARK,DOWN)
        row = dict(x_mm=float(round(1e3*x,3)), reasons=[])
        results.append(row)
        try:
            minpath = .012
            for b in np.linspace(.085,0.,17):
                solver.solve(*grip_pose(c,origin,back=b),support=True)
                d.qpos[15:17]=OPEN
                mj.mj_forward(m,d)
                minpath = min(minpath,*[dist(skin,g) for g in obstacles])
            palm_gap = min(dist(skin,g) for g in parts(palm))
            row.update(open_gap_mm=1000*minpath,palm_gap_mm=1000*palm_gap)
            if minpath<OPEN_MARGIN:
                row["reasons"].append("open approach")
            if palm_gap<PALM_MARGIN:
                row["reasons"].append("palm")
            # Estimate first-touch positions of the two opposed pads independently.
            contact = []
            for group in pad_groups:
                lo,hi=0.,OPEN
                for _ in range(14):
                    mid=.5*(lo+hi)
                    d.qpos[15:17]=mid
                    mj.mj_forward(m,d)
                    gap=min(dist(g,skin) for g in group)
                    if gap>0:
                        hi=mid
                    else:
                        lo=mid
                contact.append(hi)
            row.update(contact_mm=(1000*np.array(contact)).tolist())
            if min(contact)<cfg.closing+.006 or abs(contact[0]-contact[1])>.002:
                row["reasons"].append("uneven pads")
            d.qpos[15:17] = float(np.mean(contact))
            mj.mj_forward(m,d)
            if min(dist(g,skin) for g in obstacles if m.geom_type[g]==mj.mjtGeom.mjGEOM_MESH)<.001:
                row["reasons"].append("finger backing")
            closest=(.012, None, None, None)
            for i in range(len(n)):
                # The actual barrel centre is 54.5 mm back from the uncompressed tip.
                d.geom_xpos[tip] = nib[i]
                d.geom_xpos[barrel] = nib[i]+.0545*n[i]
                d.geom_xmat[barrel] = rot[i].ravel()
                for g in obstacles:
                    for h in (tip,barrel):
                        dx=dist(g,h)
                        if dx < closest[0]:
                            closest=(dx,i,m.body(m.geom_bodyid[g]).name,m.geom(h).name)
            row.update(pen_gap_mm=closest[0]*1000, closest_tick=closest[1],
                       closest_finger=closest[2], closest_tool=closest[3])
            if closest[0] < TOOL_MARGIN:
                row["reasons"].append("pen path")
            # Finish with a gross lift-IK check, still without any object reset or impulse.
            solver.solve(*grip_pose(c,origin,height=ELEVATION),support=True)
        except ValueError as exc:
            row["reasons"].append(str(exc))
    # Prefer the least axial offset: no motion is generated from a failed screen.
    allowed = [r for r in results if not r["reasons"]]
    choice = min(allowed,key=lambda row:abs(row["x_mm"])) if allowed else None
    return dict(candidates=results,selected=choice, approach="+X end, closing along Y",
                limits_mm=dict(open=OPEN_MARGIN*1000,palm=PALM_MARGIN*1000,tool=TOOL_MARGIN*1000))


def optimize(widths, speed, execute, out):
    cfg = DEFAULTS["bottle"]
    p = Band()
    m = scene(cfg,p)
    for width in widths:
        _,tgt,paths = trajectory(p,"fish",width)
        report = geometry(m,p,cfg,paths,speed)
        write_json(out/f"grasp_{width:g}.json",report)
        print("screen",width,[(r["x_mm"],round(r.get("pen_gap_mm",-99),2),r["reasons"])
                              for r in report["candidates"]],flush=True)
        if not execute or not report["selected"]:
            continue
        c = replace(cfg,grip_x=report["selected"]["x_mm"]/1000)
        # A fresh physical episode for the selected grasp. Never reuse dynamics of another grasp.
        model = scene(c,p)
        for mode in ("track","hold","between"):
            test(c,p,model,mode,width,speed,root=out)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--widths",type=float,nargs="+",default=[72,90,105,120])
    args.add_argument("--speed",type=float,default=.52)
    args.add_argument("--execute",action="store_true")
    args.add_argument("--out",type=Path,default=ROOT_BAND/"selected")
    a=args.parse_args()
    optimize(a.widths,a.speed,a.execute,a.out)
