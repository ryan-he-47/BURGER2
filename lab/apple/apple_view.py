"""RGB from physical states. Geometry below is for painting contact marks and offline inspection only."""
from io import BytesIO
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw
from station import build
from observe import Session
from view import IVORY, set_cam, deposits
from movie import font
from robot import F_MARK
from apple_spec import SENSOR

CAMERAS=("top","front","wrist","support_wrist")
class InkMapper:
    def __init__(self,m):
        self.m=m
        self.d=d=mj.MjData(m);mj.mj_forward(m,d)
        body=m.body("work").id
        self.t=d.xpos[body].copy()
        self.center=m.body("work").ipos.copy()
        self.skin=m.geom("skin").id
        assert np.allclose(d.xmat[body].reshape(3,3),np.eye(3))
        self.seen=0
        self.pos=[];self.norm=[]

    def layer(self,buf,stop):
        ids=np.flatnonzero(buf["fn"][:stop]>=F_MARK)
        contact=buf["contact_O"][ids]
        # The convex contact centre need not lie on the photographed mesh.
        # Cast a ray onto the scan only after friction, loads and contact have been logged.
        for pt in contact[self.seen:]:
            n=np.empty(3,float)
            direction=pt-self.center;direction/=np.linalg.norm(direction)
            start=self.center+.12*direction
            dist=mj.mj_rayMesh(self.m,self.d,self.skin,self.t+start,-direction,n)
            if dist<0:
                raise ValueError("No visual surface on a contact ray")
            if direction@n<0:n=-n
            self.pos.append(start-dist*direction);self.norm.append(n)
        self.seen=len(ids)
        return dict(physics_step=ids,contact_O=contact,
            uv=np.c_[contact[:,1],-contact[:,0]],xyz_O=np.array(self.pos).reshape(-1,3),
            normal_O=np.array(self.norm).reshape(-1,3))

def border(im):
    """Stationary pixel scale on the two calibrated images. It uses no scene state."""
    w,h=im.size
    draw=ImageDraw.Draw(im);fg="#fafafa";bg="#25384a"
    for y in (0,h-16):draw.rectangle((0,y,w,y+16),fill=bg)
    for x in (0,w-24):draw.rectangle((x,0,x+24,h),fill=bg)
    f=font(11,"mono")
    for x in range(30,w-24,10):
        high=x%40==0
        for y,sign in ((15,1),(h-16,-1)):
            draw.line((x,y,x,y+sign*(5 if high else 2)),fill=bg,width=1)
            if high:draw.text((x,y-sign*8),str(x),font=f,anchor="mm",fill=fg)
    for y in range(20,h-16,10):
        high=y%40==0
        for x,sign in ((23,1),(w-24,-1)):
            draw.line((x,y,x+sign*(5 if high else 2),y),fill=bg)
            if high:draw.text((x-sign*11,y),str(y),font=f,anchor="mm",fill=fg)
    draw.text((12,7),"px",font=f,anchor="mm",fill=fg)
    return im

class AppleView(Session):
    def __init__(self,cfg,p,layout,w=480,h=360,high=False):
        self.p=p
        self.wrap=True # suppress the historical patch-alignment overlay
        self.m=m=build(cfg,p,layout,beauty=True)
        self.d=mj.MjData(m)
        self.w,self.h=w,h
        self.opt=mj.MjvOption()
        self.opt.geomgroup[3],self.opt.geomgroup[5]=0,0
        self.work=m.body("work").id
        m.geom("skin").group[0]=4
        self.opt.geomgroup[4]=1
        self.col=IVORY
        m.vis.global_.offwidth,m.vis.global_.offheight=w,h
        m.vis.map.znear=.0006
        m.vis.headlight.ambient[:]=.55
        m.vis.headlight.diffuse[:]=.18
        m.vis.headlight.specular[:]=.045
        m.light_diffuse[0]=[.41,.405,.40];m.light_diffuse[1]=[.24,.25,.28]
        m.vis.quality.numslices=26
        m.vis.quality.shadowsize=1536 if high else 1024
        m.vis.quality.offsamples=4
        self.recolor()
        self.renderer=mj.Renderer(m,height=h,width=w,max_geom=32000)

    def fixed(self,i,name):
        offset=[0,0,.7] if name=="top" else [0,-.76,0]
        eye,f=SENSOR[name]
        set_cam(self.m,"overview",np.array(eye)/1000.-offset,offset,[1,0,0],
                np.degrees(2*np.arctan(self.h/(2*f))))
        return border(super().render(i,"fixed"))

    def scene(self,i,name):
        if name in SENSOR:return self.fixed(i,name)
        if name=="detail":
            t=self.poses["T_WO"][i]
            centre=t[:3,3]+t[:3,:3]@self.m.body("work").ipos
            set_cam(self.m,"overview",centre,[-.063,-.071,.151],[.22,1.,0.],39)
        if name=="side":
            set_cam(self.m,"overview",[.472,0,.213],[-.146,-.451,.135],[1.,-.15,0.],31)
        return super().render(i,name)

class Camera(AppleView):
    def __init__(self,s):
        self.s=s
        self.mapper=InkMapper(s.m)
        super().__init__(s.cfg,s.p,s.layout)
    def frames(self):
        sim=self.s.sim
        x,r=sim.pose()
        self.poses={"T_WO":np.c_[r,x][None,:,:]}
        self.a={"qpos":sim.d.qpos.copy()[None,:],"qvel":sim.d.qvel.copy()[None,:]}
        self.steps,self.xyz,self.mats=deposits(self.mapper.layer(sim.a,sim.i))
        self.steps=self.steps-sim.i
        assert (self.steps<0).all()
        if len(self.steps)+1200>self.renderer.scene.maxgeom:
            self.renderer.close()
            self.renderer=mj.Renderer(self.m,height=self.h,width=self.w,max_geom=len(self.steps)+2000)
        for cam in CAMERAS:
            im=self.scene(0,cam)
            if "wrist" in cam:im=im.resize((320,240),Image.Resampling.LANCZOS)
            buf=BytesIO();im.save(buf,format="PNG")
            yield cam,buf.getvalue()
