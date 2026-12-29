"""One live episode on a rigid scan. No demonstration, reference sketch or stored pose is read."""
from pathlib import Path
from io import BytesIO
import json
import numpy as np
import mujoco as mj
from PIL import Image
from scipy.spatial.transform import Rotation

from paths import TOP, DT, TIP_R, PRELOAD, AIR, SETTLE, LIFT, DRAW, program
from robot import ik, model, F_MARK, F_STAR, F_MAX, SPEED_LIMIT, servos
from scan_rig import Patch
from scan_camera import ScanView
from replay import execute

OUT = Path(__file__).resolve().parents[2]/"output"/"zero"
SUB = 25
PERIOD = DT*SUB
CAP = 720
STOP_N = 2.5
W,H = 320,240


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")


def png(array):
    buf=BytesIO()
    Image.fromarray(array).save(buf,format="PNG")
    return buf.getvalue()


def mm(x):
    return np.round(np.asarray(x)*1e3,3).tolist()


def uvz(v):
    return np.array([v[1],-v[0],v[2]])


def initial(p):
    xyz,n = p.lift(np.array([[0.,0.]]))
    q,_ = ik(p,dict(ref=xyz,normal=n,height=[.045]))
    return q[0],n[0]


class Arena:
    """All simulation is local. One reset, then only servos and mj_step."""
    def __init__(self, key, folder, cap=CAP):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True,exist_ok=True)
        self.patch = p = Patch(key)
        self.span = p.span
        m = self.m = model(p,"nominal")
        self.meta = dict(threshold_N=F_MARK, force_screen_N=F_MAX, emergency_stop_N=STOP_N,
                         max_commands=cap, asset=key, span_mm=round(1000*p.span), mujoco=mj.__version__)
        self.d = d = mj.MjData(m)
        self.home, self.n0 = initial(p)
        d.qpos[:7] = self.home
        mj.mj_forward(m,d)
        self.cam = mj.MjData(m)
        self.view = ScanView({"metadata_json":json.dumps(self.meta),"fn":[],"axis":[]},p,width=W,height=H)
        self.render = mj.Renderer(m,width=W,height=H,max_geom=CAP*SUB+200)
        self.b = m.body("nib").id
        self.hand = m.body("hand").id
        self.pair = {m.geom("tip").id,m.geom("canvas").id}
        self.ctrl, self.qs, self.vs, self.fn, self.pos = [],[],[],[],[]
        self.axis,self.tips,self.other = [],[],[]
        self.cmd,self.cap = [],cap
        self.last = self.home.copy()
        self.fbar = self.depth = 0.
        self.stop = ""
        self.last_uv = None
        self.xyz = .045*self.n0
        self._scratch()

    def _scratch(self):
        # Never disturb the warm-start of the live solver when observing.
        self.cam.qpos[:] = self.d.qpos
        self.cam.qvel[:] = self.d.qvel
        mj.mj_forward(self.m,self.cam)
        self.view.d = self.cam
        self.view.rot = self.cam.xmat[self.b].reshape(3,3)
        self.view.axis = self.view.rot[:,2]

    def images(self, tag=None):
        self._scratch()
        frames = [self.view.camera_rgb(self.render,c,c=="front") for c in ("front","wrist")]
        if tag is not None:
            for name,rgb in zip(("front","wrist"),frames):
                (self.folder/f"{tag}_{name}.png").write_bytes(png(rgb))
        return frames

    def inspect(self):
        self._scratch()
        for name in ["object","detail"]:
            arr=self.view.camera_rgb(self.render,self.view.camera(name),inspection=True)
            (self.folder/f"end_{name}.png").write_bytes(png(arr))

    def observation(self, start=0):
        self._scratch()
        f=np.asarray(self.fn[start:])
        p = self.cam.xpos[self.b]-TOP + TIP_R*self.view.axis
        return dict(time_s=round(self.d.time,4), remaining_s=round((self.cap-len(self.cmd))*PERIOD,3),
                    actual_tip_uvz_mm=mm(uvz(p)), commanded_uvz_mm=mm(uvz(self.xyz)),
                    joint_rad=np.round(self.d.qpos[:7],5).tolist(),
                    last_N=round(self.fn[-1],4) if self.fn else 0.,
                    segment_peak_N=round(float(f.max(initial=0)),4),
                    segment_ink_ms=round(1e3*DT*int((f>=F_MARK).sum()),3),
                    segment_overload_ms=round(1e3*DT*int((f>F_MAX).sum()),3), stopped=self.stop)

    def step(self, target):
        if self.stop:
            return False
        if len(self.cmd)>=self.cap:
            self.stop="horizon"
            return False
        m,d=self.m,self.d
        command=np.asarray(target,np.float32)
        if command.shape!=(7,) or not np.isfinite(command).all():
            self.stop="invalid_command"
            return False
        if np.any(command<m.jnt_range[:7,0]) or np.any(command>m.jnt_range[:7,1]):
            self.stop="joint_limit"
            return False
        target=command.astype(float)
        self.cmd.append(command)
        wrench=np.zeros(6)
        for ctrl in servos(m,d,self.last,target,SUB):
            self.qs.append(d.qpos.copy())
            self.vs.append(d.qvel.copy())
            self.ctrl.append(ctrl.copy())
            d.ctrl[:]=ctrl
            mj.mj_step(m,d)
            point=np.full(3,np.nan)
            total=maximum=0.
            other=False
            for j,c in enumerate(d.contact):
                if {c.geom1,c.geom2}!=self.pair:
                    other=True
                    continue
                mj.mj_contactForce(m,d,j,wrench)
                total+=wrench[0]
                if wrench[0]>maximum:
                    maximum=wrench[0]
                    point=c.pos.copy()
            self.fn.append(float(total))
            self.pos.append(point)
            self.other.append(other)
            self.axis.append(d.xmat[self.b].reshape(3,3)[:,2].copy())
            self.tips.append(d.xpos[self.b].copy())
            tip=d.xpos[self.b]-TOP
            self.fbar+=.2*(total-self.fbar)
            outside=abs(tip[:2]).max()+TIP_R>self.patch.extent
            near=tip[2] < self.patch.z.max()+TIP_R+.002
            if total>=F_MARK and not outside:
                self.view.deposit(point)
            if total>STOP_N:
                self.stop="normal_force"
            elif other:
                self.stop="other_collision"
            elif outside and near:
                self.stop="left_contact_patch"
            elif np.any(np.abs(tip)>[.16,.16,.25]):
                self.stop="left_workspace"
            elif not np.isfinite(d.qpos).all() or not np.isfinite(total):
                raise ValueError("Unstable integration")
            if self.stop:
                break
        self.last=target
        return not self.stop

    def surface(self, strokes):
        """Privileged controller. The model supplies all vertices, strokes and order."""
        curves=[np.asarray(s,dtype=float)*.001 for s in strokes]
        if not 1<=len(curves)<=12 or sum(map(len,curves))>240:
            raise ValueError("Supply 1 to 12 strokes and at most 240 points per call")
        for curve in curves:
            if curve.ndim!=2 or curve.shape[1]!=2 or not len(curve) or not np.isfinite(curve).all():
                raise ValueError("Each stroke must be a finite array of (u,v) pairs")
            if abs(curve).max()>self.span/2+1e-9:
                raise ValueError("Out of bounds. No motion executed.")
        if sum(np.linalg.norm(np.diff(c,axis=0),axis=1).sum() for c in curves)>.45:
            raise ValueError("Over 450 mm of strokes in one call")
        if self.last_uv is None:
            prog=program(curves,self.patch,period=PERIOD*.65,common_start=True)
        else:
            prog=program([self.last_uv[None],*curves],self.patch,period=PERIOD*.65)
            keep=prog["stroke"]>0
            prog={k:v[keep] for k,v in prog.items()}
        if len(prog["ref"])+len(self.cmd)>self.cap:
            raise ValueError(f"Call needs {PERIOD*len(prog['ref']):.2f} s, exceeds remaining budget")
        q,gain=ik(self.patch,prog,initial_q=self.last)
        for j,phase in enumerate(prog["phase"]):
            if phase in (SETTLE,DRAW):
                self.depth=np.clip(self.depth+PERIOD*np.clip(.009*(F_STAR-self.fbar),-.012,.012),
                                   -.0035,.0035)
            elif phase!=LIFT:
                self.depth=0.
            k=min(j+1,len(q)-1)
            amp=np.clip((AIR-prog["height"][j])/(AIR+PRELOAD),0.,1.)
            self.xyz=prog["ref"][k]+prog["height"][k]*prog["normal"][k]
            if not self.step(q[k]+self.depth*amp*gain[k]):
                return
        self.last_uv=curves[-1][-1].copy()

    def cartesian(self, points, speed_mm_s):
        """Absolute Cartesian pen path. No lifting onto the scan or hidden force correction."""
        path=np.asarray(points,float)
        if path.ndim!=2 or path.shape[1]!=3 or not 1<=len(path)<=200 or not np.isfinite(path).all():
            raise ValueError("Give 1 to 200 finite uvz triples")
        if not 3<=speed_mm_s<=50:
            raise ValueError("Choose speed between 3 and 50 mm/s")
        if (abs(path[:,:2]).max()>self.span*500+.001 or path[:,2].min() < -12 or path[:,2].max()>50):
            raise ValueError("Point outside the allowed work box")
        start=self.xyz.copy()
        parts=[]
        for u,v,z in path:
            end=np.array([-v,u,z])*.001
            count=max(1,int(np.ceil(np.linalg.norm(end-start)*1e3/(speed_mm_s*PERIOD))))
            parts.append(np.linspace(start,end,count+1)[1:])
            start=end
        samples=np.concatenate(parts)
        if len(samples)+len(self.cmd)>self.cap:
            raise ValueError(f"Call needs {PERIOD*len(samples):.2f} s, exceeds remaining budget")
        prog=dict(ref=samples,normal=np.tile(self.n0,(len(samples),1)),height=np.zeros(len(samples)))
        q,_=ik(self.patch,prog,initial_q=self.last)
        for p,cmd in zip(samples,q):
            self.xyz=p
            if not self.step(cmd):
                return

    def save(self, note):
        from ink_features import ink_features
        self.images("end")
        self.inspect()
        pos=np.asarray(self.pos).reshape(-1,3)
        uv=self.patch.unwrap(pos-TOP)
        f=np.asarray(self.fn)
        valid=f>=F_MARK
        data=dict(dt=DT,sub=SUB,shape=self.patch.key,case="nominal",qpos=np.asarray(self.qs).reshape(-1,self.m.nq),
            qvel=np.asarray(self.vs).reshape(-1,self.m.nv),ctrl=np.asarray(self.ctrl).reshape(-1,7),
            fn=f,mark=valid,contact_world=pos,ink_uv=uv,other_contact=np.asarray(self.other),
            tip_center_world=np.asarray(self.tips).reshape(-1,3),axis=np.asarray(self.axis).reshape(-1,3),
            action=np.asarray(self.cmd,np.float32).reshape(-1,7),final_qpos=self.d.qpos.copy(),
            final_qvel=self.d.qvel.copy(),metadata_json=json.dumps(self.meta))
        np.savez_compressed(self.folder/"physics.npz",**data)
        summary=ink_features(uv,f,dt=DT,span_mm=self.span*1000,mark_N=F_MARK,limit_N=F_MAX)
        speed=abs(data["qvel"][:,:7])/SPEED_LIMIT
        result=dict(**note,scene=self.meta,termination=self.stop or "finished",
                    commands=len(self.cmd),steps=len(f),sim_seconds=round(len(f)*DT,4),
                    speed_ratio=float(speed.max(initial=0)),other_contacts=int(np.sum(self.other)),
                    force_screen=bool((f<=F_MAX).all()),measured=summary)
        if len(f):
            replay_check(self.m,data)
            result["joint_replay_verified"]=True
        write(self.folder/"result.json",result)
        return result

    def close(self):
        self.render.close()


def replay_check(m,r):
    """Reproduce the complete prefix, including a possible mid-interval safety stop."""
    d=mj.MjData(m)
    d.qpos[:]=r["qpos"][0]
    d.qvel[:]=r["qvel"][0]
    mj.mj_forward(m,d)
    current=d.qpos[:7].copy()
    n=len(r["fn"])
    i=0
    controls=np.empty_like(r["ctrl"])
    for a in r["action"]:
        target=a.astype(float)
        for ctrl in servos(m,d,current,target,SUB):
            d.ctrl[:]=controls[i]=ctrl
            mj.mj_step(m,d)
            i+=1
            if i==n:
                break
        current=target
    assert i==n
    np.testing.assert_allclose(controls,r["ctrl"],atol=1e-9,rtol=1e-8)
    np.testing.assert_allclose(d.qpos,r["final_qpos"],atol=1e-9,rtol=1e-8)
    np.testing.assert_allclose(d.qvel,r["final_qvel"],atol=1e-9,rtol=1e-8)
    pos=np.empty_like(r["contact_world"])
    forces=np.empty_like(r["fn"])
    for i,_,_,force,point in execute(m,r):
        pos[i],forces[i]=point,force
    np.testing.assert_allclose(pos,r["contact_world"],atol=1e-9,rtol=1e-8,equal_nan=True)
    np.testing.assert_allclose(forces,r["fn"],atol=1e-9,rtol=1e-8)
    np.testing.assert_array_equal(forces>=F_MARK,r["mark"])
