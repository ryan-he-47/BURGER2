"""Privileged feasibility control. Never imported or visible to a model session.

Feed the old infinity design, scan and object pose to a separate test driver.
Use precisely the new world-motion tools. No changes to the guard or nib controller.
"""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from xyz_spec import CACHE,OUT,read,dump,digest
from xyz_agent import Trial
from xyz_audit import evaluate,load
from xyz_images import ink_layer
from robot import K_SPRING,F_STAR
from rig import TIP_R

def run():
    old=OUT.parent/"rua_wrap"
    original=old/"evidence/manual_eight/calls.json"
    folder=CACHE/"privileged_test"
    folder.mkdir(parents=True,exist_ok=True)
    t=Trial("eight",folder,source="privileged_interface_test")
    s=t.s
    def go(name,**args):
        output=t.act(name,**args)
        if not output.success or s.halt or t.calls[-1]["obs"].get("interrupted"):
            raise ValueError(str(t.calls[-1]["error"] or s.halt or "interrupted"))
    try:
        go("observe")
        go("pick_up")
        for call in read(original):
            if call["name"]!="paint":continue
            target=call["arguments"]
            if target["roll_deg"]!=s.roll:go("turn",roll_deg=target["roll_deg"])
            for path in target["strokes"]:
                # Privileged here and nowhere in the pen control interface.
                x,r=s.sim.pose()
                pos,normal=s.p.lift(np.array(path)/1000.)
                direction=normal@r.T
                centre=(x+pos@r.T+(TIP_R-F_STAR/K_SPRING)*direction)*1000.
                lean=np.degrees(np.arctan2(-direction[:,:2],direction[:,2:]))
                goals=np.c_[centre,lean].round(5)
                start,end=goals[[0,-1]].copy()
                start[:3]+=5*direction[0]
                end[:3]+=5*direction[-1]
                pre=start.copy();pre[2]=327.
                home=end.copy();home[2]=327.
                go("move",points=[pre.tolist(),start.tolist()],speed_mm_s=35.)
                go("move",points=goals.tolist()+[end.tolist()],speed_mm_s=11.)
                go("move",points=[home.tolist()],speed_mm_s=35.)
    except ValueError as e:
        print("Control stopped",e)
    finally:
        if s.picked and not s.halt and not s.ended:t.act("finish")
        t.close()
    result=evaluate(folder,False)
    ink=ink_layer(s.p,s.sim.a,s.sim.i)
    ref=load(old/"episodes/manual_eight/reference.npz")
    if len(ink["xyz_O"]):
        nearest=cKDTree(ink["xyz_O"]).query(ref["dense_xyz_O"])[0]
        cov=float(np.average(nearest<=.00075,weights=ref["dense_weights_m"]))
    else:cov=0.
    print("Reference coverage",cov,"calls",len(t.calls))
    dump(OUT/"checks/privileged.json",dict(source=result["source"],purpose="Test world-space motion with a known scan, pose and prior path. No model call.",
          prior_manifest_sha256=digest(original),metrics=result["metrics"],replay=result["replay"],
          coverage_075=cov,calls=[dict(name=c["name"],arguments=c["arguments"],error=c["error"]) for c in t.calls]))
if __name__=="__main__":run()
