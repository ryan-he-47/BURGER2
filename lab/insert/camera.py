"""Render measured MuJoCo samples, never the reference drawing or control targets."""
from verify import *
from pathlib import Path
from PIL import Image
import itertools

def normalized(x):
    return x/np.linalg.norm(x)

def look(scene,eye,target,up,fovy):
    fwd=normalized(target-eye)
    up=normalized(up-fwd*(fwd@up))
    for cam in scene.camera:
        cam.pos[:]=eye
        cam.forward[:]=fwd
        cam.up[:]=up
        cam.frustum_center=0.
        cam.frustum_top=cam.frustum_near*np.tan(np.deg2rad(fovy*.5))
        cam.frustum_bottom=-cam.frustum_top

class Film:
    def __init__(self,folder,w=960,h=600):
        self.folder=folder
        self.info=load(folder/"entry.json")
        self.control=read_arrays(folder/"actions.npz")
        self.data=read_arrays(folder/"actual.npz")
        self.s=Fixture(**self.info["station"])
        self.c=Settings(**self.info["params"])
        env=self.env=environment()
        m=self.m=attach(env,self.s)
        m.vis.global_.offwidth=max(m.vis.global_.offwidth,w)
        m.vis.global_.offheight=max(m.vis.global_.offheight,h)
        m.vis.map.znear=.00035
        m.vis.map.zfar=10.
        m.vis.headlight.ambient[:]=[.18,.18,.19]
        self.d=d=env.sim.data._data
        self.b=obj(env)
        self.vis=m.geom(ASSET+"_g0").id
        assert m.geom_type[self.vis]==mj.mjtGeom.mjGEOM_MESH
        self.w=w
        self.h=h
        self.g=mj.Renderer(m,height=h,width=w,max_geom=4500)
        self.opt=mj.MjvOption()
        self.opt.geomgroup[0]=0
        self.opt.sitegroup[:]=0
        self.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT]=0
        self.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE]=0
        self.opt.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT]=0
        self.at(0)
        self.ink=self.deposit()

    def at(self,i):
        self.i=i
        self.d.qpos[:]=self.data["qpos"][i]
        self.d.qvel[:]=self.data["qvel"][i]
        mj.mj_forward(self.m,self.d)
        self.pos=self.d.xpos[self.b].copy()
        self.rot=self.d.xmat[self.b].reshape(3,3).copy()

    def deposit(self):
        # Contact forces refer to the simulation box. Only for display, raycast
        # each accepted contact parallel to the face normal onto the visual mesh.
        rows=[]
        m,d,r=self.m,self.d,self.rot
        kept=None
        for i in np.flatnonzero(self.data["n"]>=MIN_F):
            point=self.data["touch"][i]
            if kept is not None and np.linalg.norm(point[:2]-kept[:2])<.000105:
                continue
            origin=self.pos+r@np.r_[point[:2],self.c.side*.040]
            dist=mj.mj_rayMesh(m,d,self.vis,origin,-self.c.side*r[:,2].copy())
            assert 0.<dist<.05,(i,dist)
            rows.append([i,*point[:2],self.c.side*(.040-dist)])
            kept=point
        return np.array(rows).reshape(-1,4)

    def overlay(self,scene):
        ink=self.ink[:np.searchsorted(self.ink[:,0],self.i,side="right")]
        points=self.pos+ink[:,1:]@self.rot.T
        identity=np.eye(3).ravel()
        # Bright red pigment with a dark under-edge against the printed package.
        for radius,lift,color in [(.00044,.00006,[.09,.02,.07,1]),(.00032,.00027,[.96,.024,.068,1])]:
            rgba=np.array(color,np.float32)
            size=np.array([radius]*3)
            for point in points:
                assert scene.ngeom<scene.maxgeom
                geom=scene.geoms[scene.ngeom]
                mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_SPHERE,size,point+self.c.side*lift*self.rot[:,2],identity,rgba)
                geom.specular=.05
                scene.ngeom+=1

    def photo(self,which="room",param=0):
        self.m.vis.headlight.ambient[:]=[.49,.49,.50] if self.c.side<0 and which in ("tool","hand") else [.18,.18,.19]
        self.g.update_scene(self.d,camera=-1,scene_option=self.opt)
        scene=self.g.scene
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=1
        r=self.rot if self.c.side==1 else self.rot@np.diag([1.,-1.,-1.])
        if which=="room":
            target=np.array([-.13,-.082,.28])
            eye=target+np.array([[1.,.87,.67],[1.3,.5,.86],[.50,1.28,1.0],[-1.15,-1.,.93]])[param]
            look(scene,eye,target,Z,40.)
        elif which=="tool":
            target=self.pos+r@np.r_[self.c.center,0.,PAD]
            offset=np.array([[0.,-.018,.046],[.016,.0,.046],[-.015,.013,.046],[.024,-.023,.043]])[param]
            eye=target+r@offset
            look(scene,eye,target,-r[:,1],32.)
        elif which=="hand":
            target=self.pos+r@np.r_[self.c.center/3,0.,PAD]
            sign=-1 if self.c.center<0 else 1
            eye=target+r@np.r_[.104*sign,.093,.123]
            look(scene,eye,target,-r[:,1],29.)
        elif which=="basket":
            target=self.d.xpos[self.m.body("basket_1_main").id].copy()
            target[2]=.051
            eye=target+np.array([[.09,.028,.31],[.115,-.04,.32],[0.,.08,.33],[.015,.0,.29],
                    [.02,.19,.33],[.0,-.18,.33],[-.13,.13,.33],[.14,.17,.33]])[param]
            look(scene,eye,target,np.array([0.,1.,0.]),34.)
        elif which=="pen":
            h=self.m.body("aux_robot0_right_hand").id
            q=self.d.xmat[h].reshape(3,3)
            eye=self.d.xpos[h]+q@np.array([.049,0.,.082])
            target=self.d.xpos[h]+q@np.array([0.,0.,self.s.pen])
            look(scene,eye,target,-q[:,1],37.)
        elif which=="native":
            self.g.update_scene(self.d,camera=param,scene_option=self.opt)
            scene=self.g.scene
        else:raise ValueError(which)
        self.overlay(scene)
        return Image.fromarray(self.g.render())

    def close(self):
        self.g.close()
        self.env.close()

def probe(p):
    view=Film(OUT/p,720,450)
    try:
        m=view.m
        print("model cameras",[m.camera(i).name for i in range(m.ncam)],m.stat.extent)
        print("ink",view.ink.shape,view.ink[:,3].min(),view.ink[:,3].max())
        tick=np.flatnonzero(view.control["phase"]=="draw")
        view.at(tick[-1]*SUB)
        p=DIR/"review"
        p.mkdir(exist_ok=True,parents=True)
        for k,kind in enumerate(["room","tool"]):
            sample=Image.new("RGB",(1440,900))
            for n in range(4):
                sample.paste(view.photo(kind,n),((n%2)*720,(n//2)*450))
            sample.save(p/f"{kind}.jpg",quality=95)
        sample=Image.new("RGB",(1440,900))
        for n,t in enumerate([0,tick[0],tick[len(tick)//2],tick[-1]+23]):
            view.at(t*SUB)
            sample.paste(view.photo("hand"),((n%2)*720,(n//2)*450))
        sample.save(p/"hand.jpg",quality=95)
    finally:
        view.close()

def basket_test():
    sheet=Image.new("RGB",(4*288,3*2*180))
    for row,name in enumerate(["trial/heart/2_draw","trial/star/7_draw","upright_slow/14_draw"]):
        v=Film(OUT/name,288,180)
        try:
            v.at(len(v.data["qpos"])-1)
            for k in range(8):
                sheet.paste(v.photo("basket",k),((k%4)*288,(row*2+k//4)*180))
        finally:v.close()
    sheet.save(DIR/"review/baskets.png")
if __name__=="__main__":
    if sys.argv[1]=="--basket":basket_test()
    else:probe(sys.argv[1])
