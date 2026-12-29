"""Same-side Panda testbed. Separate from dual-0.3.0 so historical proofs still replay."""
import numpy as np
import mujoco as mj
from dataclasses import dataclass, asdict
from pathlib import Path
from rig import (scene, Solver, Patch, DEFAULTS, PARK, DOWN, grip_pose, ELEVATION,
                 ROOT, Rot, ARM, camera, vector)
from physics import OPEN
from robot import HOME
from motion import BACK

OUT = ROOT/"output/scale"

@dataclass(frozen=True)
class Layout:
    separation: float=.8
    setback: float=.39
    mid: float=.47
    yaw: float=90.

    def bases(self):
        return [[self.mid+sign*self.separation/2,-self.setback,0.] for sign in (-1,1)]


class Adapter:
    def __init__(self,p,layout):
        self.p,self.layout=p,layout

    def __getattr__(self,k):
        return getattr(self.p,k)

    def compile(self,root,work):
        world=root.find("worldbody")
        if self.layout is not None:
            for name,pos in zip(("link0","support_link0"),self.layout.bases()):
                base=world.find(f"body[@name='{name}']")
                quat=Rot.from_euler("z",self.layout.yaw,degrees=True).as_quat()
                base.attrib.update(pos=vector(pos),quat=vector(np.roll(quat,1)))
        palm=world.find(".//body[@name='support_hand']")
        # Mount above the jaws. A lateral placement hid the contact behind the near finger.
        camera(palm,"support_wrist",[-.102,0.,.022],[-.014,0.,.136],[0.,-1.,0.],64)
        camera(world,"head",[.47,-.76,.85],[.47,0,.205],[1.,0.,0.],56)
        return self.p.compile(root,work)


def build(cfg,p,layout=None,beauty=False):
    m=scene(cfg,Adapter(p,layout),beauty=beauty)
    return m


def check_seeds(p,cfg,layout):
    m=build(cfg,p,layout)
    ik=Solver(m)
    origin=cfg.origin(p)
    for q0 in (HOME, HOME+[-.7,0,0,0,0,0,0]):
        try:
            pen=ik.solve(PARK,DOWN,init=q0)
            print("pen",pen.round(4));break
        except ValueError as e:
            print(e)
    else:
        return
    ik.d.qpos[15:17]=OPEN
    rng=np.random.default_rng(0)
    lo,hi=m.jnt_range[8:15].T
    proposals=[HOME,np.array([.7,-.5,.5,-2.1,-1.3,1.65,1.])]
    proposals.extend(rng.uniform(lo,hi,(140,7)))
    results=[]
    for seed in proposals:
        try:
            q=ik.solve(*grip_pose(cfg,origin,back=BACK),support=True,init=seed)
            limit=10
            for back,h,r in [(.085,0,0),(0.,0.,0),(0.,ELEVATION,0),
                             (0.,ELEVATION,.4),(0.,ELEVATION,-.4)]:
                x=ik.solve(*grip_pose(cfg,origin,back=back,height=h,angle=r),support=True)
                limit=min(limit,(hi-x).min(),(x-lo).min())
                mj.mj_forward(m,ik.d)
                for c in ik.d.contact:
                    bodies=[m.body(m.geom_bodyid[g]).name for g in c.geom]
                    if "work" not in bodies:
                        raise ValueError("collision")
            results.append((float(limit),q.tolist()))
        except ValueError:
            pass
    print("seeds",len(results),sorted(results,reverse=True)[:2],flush=True)


if __name__=="__main__":
    p=Patch("bottle")
    for s in [.39,.45,.33]:
        print(s); check_seeds(p,DEFAULTS["bottle"],Layout(setback=s))
