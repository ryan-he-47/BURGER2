"""Render three current views on a second MuJoCo instance, with causal measured contacts only."""
from io import BytesIO
import numpy as np
import mujoco as mj
from station import build
from observe import Session, CAMS
from view import deposits, NAVY
from experiment import signal

class LiveCameras(Session):
    def __init__(self,s,colour=None):
        self.s=s
        self.p=s.p
        self.wrap=True
        self.m=m=build(s.cfg,self.p,s.layout,beauty=True)
        self.d=mj.MjData(m)
        self.opt=mj.MjvOption()
        self.opt.geomgroup[3],self.opt.geomgroup[5]=0,0
        self.work=m.body("work").id
        m.geom("skin").group[0]=4
        self.opt.geomgroup[4]=1
        self.col=NAVY
        self.w,self.h=320,240
        m.vis.global_.offwidth,m.vis.global_.offheight=self.w,self.h
        m.vis.map.znear=.0006
        m.vis.headlight.ambient[:]=.55
        m.vis.headlight.diffuse[:]=.18
        m.vis.headlight.specular[:]=.045
        m.light_diffuse[0]=[.41,.405,.40]
        m.light_diffuse[1]=[.24,.25,.28]
        m.vis.quality.numslices=26
        m.vis.quality.shadowsize=1024
        m.vis.quality.offsamples=4
        self.recolor()
        self.colour=colour
        self.neutral=m.geom("plinth").rgba.copy()
        x,r=s.sim.pose()
        self.base_z=x[2]-s.cfg.radius_m*r[2,2]
        self.renderer=mj.Renderer(m,height=self.h,width=self.w,max_geom=24000)
    def frames(self):
        sim=self.s.sim
        x,r=sim.pose()
        lift=x[2]-self.s.cfg.radius_m*r[2,2]-self.base_z
        signal(self.m,self.colour,lift>.05,self.neutral)
        self.poses={"T_WO":np.c_[r,x][None,:,:]}
        self.a={"qpos":sim.d.qpos.copy()[None,:],"qvel":sim.d.qvel.copy()[None,:]}
        ink,steps=self.s.ink()
        pos,n,_=self.p.points(ink)
        self.steps,self.xyz,self.mats=deposits(dict(physics_step=steps,xyz_O=pos,normal_O=n))
        # Render at index zero in a one-state scratch buffer. All deposits precede that instant.
        self.steps=self.steps-sim.i
        assert (self.steps<0).all() and (np.diff(self.steps)>0).all()
        for cam in CAMS:
            buf=BytesIO()
            self.render(0,cam).save(buf,format="PNG")
            yield cam,buf.getvalue()
