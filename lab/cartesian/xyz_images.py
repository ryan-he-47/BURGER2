"""The actual scan is used in the camera renderer and offline scorer only."""
from io import BytesIO
import numpy as np
import mujoco as mj
from cameras import LiveCameras,CAMS,signal
from view import deposits
from robot import F_MARK
from band import AXIS

def ink_layer(p,arrays,count):
    ids=np.flatnonzero(arrays["fn"][:count]>=F_MARK)
    contact=arrays["contact_O"][ids]
    xy=p.unwrap(contact)
    try:
        xyz,n,_=p.points(xy)
        fallback=False
    except ValueError:
        # Convex contact at an end cap need not admit a radial ray on the scanned mesh.
        xyz=contact.copy()
        n=xyz-AXIS
        n[:,0]=0.
        n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-10)
        n[np.linalg.norm(n,axis=1)<.5]=[0,0,1]
        fallback=True
    return dict(physics_step=ids,xyz_O=xyz,normal_O=n,uv=xy,contact_O=contact,
                raw_contact_rendering=fallback)

class CartesianCameras(LiveCameras):
    def frames(self):
        sim=self.s.sim
        x,r=sim.pose()
        lift=x[2]-self.s.cfg.radius_m*r[2,2]-self.base_z
        signal(self.m,self.colour,lift>.05,self.neutral)
        self.poses={"T_WO":np.c_[r,x][None,:,:]}
        self.a={"qpos":sim.d.qpos.copy()[None,:],"qvel":sim.d.qvel.copy()[None,:]}
        self.steps,self.xyz,self.mats=deposits(ink_layer(self.p,sim.a,sim.i))
        self.steps=self.steps-sim.i
        assert (self.steps<0).all() and (np.diff(self.steps)>0).all()
        if len(self.steps)+1200>self.renderer.scene.maxgeom:
            self.renderer.close()
            self.renderer=mj.Renderer(self.m,height=self.h,width=self.w,max_geom=max(48000,len(self.steps)+1800))
        for cam in CAMS:
            buf=BytesIO()
            self.render(0,cam).save(buf,format="PNG")
            yield cam,buf.getvalue()
