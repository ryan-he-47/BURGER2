"""Offline LIBERO worker for Python 3.10. One local JSON stream; no network or pickle IPC."""
import sys,os,json,base64,traceback,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"tmp/id"
LIB=BASE/"runtime/Lib/site-packages/libero/libero"
CFG=BASE/"config"
CFG.mkdir(exist_ok=True,parents=True)
os.environ.update(LIBERO_CONFIG_PATH=str(CFG),NUMBA_CACHE_DIR=str(BASE/"numba"),
    MUJOCO_GL="glfw",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",HF_HUB_OFFLINE="1")
def paths():
    return dict(benchmark_root=LIB,bddl_files=LIB/"bddl_files",init_states=LIB/"init_files",
                assets=BASE/"assets",datasets=BASE/"dataset")
def setup():
    global np,mj,Rotation,OffScreenRenderEnv
    # Optional utilities (matplotlib) from the creating Python 3.10 installation,
    # only after every package in the isolated runtime.
    sys.path.append(str(Path(sys.base_prefix)/"Lib/site-packages"))
    os.environ["MPLCONFIGDIR"]=str(BASE/"mpl")
    import numpy as np
    import mujoco as mj
    if os.name=="nt":
        # robosuite 1.4.0 hardcodes a DLL next to binding_utils, not next to mujoco.
        import shutil
        src=Path(mj.__file__).with_name("mujoco.dll")
        dll=BASE/"runtime/Lib/site-packages/robosuite/utils/mujoco.dll"
        if not dll.exists():shutil.copyfile(src,dll)
        assert src.read_bytes()==dll.read_bytes()
        # Keep the GLFW backend; otherwise robosuite forces Linux EGL on Windows.
        macros=dll.parents[1]/"macros.py"
        source=macros.read_text()
        if "MUJOCO_GPU_RENDERING = True" in source:
            macros.write_text(source.replace("MUJOCO_GPU_RENDERING = True","MUJOCO_GPU_RENDERING = False"))
    from scipy.spatial.transform import Rotation
    import yaml
    content=yaml.safe_dump({k:v.as_posix() for k,v in paths().items()})
    (CFG/"config.yaml").write_text(content)
    import libero.libero as lib
    lib._assets_path_cache=str(BASE/"assets")
    import logging
    from unittest.mock import patch
    handler=logging.FileHandler
    def local_log(path,*a,**k):
        return handler(BASE/"robosuite.log" if path=="/tmp/robosuite.log" else path,*a,**k)
    with patch.object(logging,"FileHandler",local_log):
        from libero.libero.envs import OffScreenRenderEnv

def task_path(task):
    hits=[f for f in (LIB/"bddl_files").glob("libero*/*.bddl") if f.stem==task]
    if len(hits)!=1: raise ValueError(f"task {task}: {len(hits)} files")
    return hits[0]

class JointServo:
    """Exchange arm tracking only. Keep the task, gripper, robot and renderer from LIBERO."""
    def __init__(self,robot,sim):
        self.robot=robot
        self.c=robot.controller
        self.m=sim.model._model
        self.d=sim.data._data
        self.dt=float(self.m.opt.timestep)
        assert abs(self.dt-.002)<1e-9
        self.n=25
        self.arm=np.array(robot._ref_joint_pos_indexes)
        self.vel=np.array(robot._ref_joint_vel_indexes)
        self.old=self.c.run_controller
        self.c.run_controller=self.torque
        self.last=self.d.qpos[self.arm].copy()
        self.kp=np.array([4500.,4500.,3500.,3500.,2000.,2000.,2000.])
        self.kv=self.kp*.1
        self.limit=.90*.05*np.array([2.175]*4+[2.61]*3)
        self.site=robot.eef_site_id
        self.i=self.n

    def restore(self): self.c.run_controller=self.old

    def start(self,act,absolute):
        assert self.i==self.n,self.i
        m,d=self.m,self.d
        mj.mj_forward(m,d)
        x=d.site_xpos[self.site]
        r=d.site_xmat[self.site].reshape(3,3)
        if absolute:
            rhs=np.r_[act[:3]-x,Rotation.from_matrix(Rotation.from_rotvec(act[3:6]).as_matrix()@r.T).as_rotvec()]
        else:rhs=np.clip(act[:6],-1.,1.)*np.array([.05]*3+[.5]*3)
        jac=np.empty((6,m.nv))
        mj.mj_jacSite(m,d,jac[:3],jac[3:],self.site)
        j=jac[:,self.vel].copy()
        j[3:]*=.15
        rhs[3:]*=.15
        dq=j.T@np.linalg.solve(j@j.T+.008**2*np.eye(6),rhs)
        step=d.qpos[self.arm]+dq-self.last
        self.ratio=float(np.max(np.abs(step)/self.limit))
        self.q0=self.last.copy()
        self.last+=step/max(1.,self.ratio)
        self.v=(self.last-self.q0)/.05
        self.i=0

    def torque(self):
        d=self.d
        target=self.q0+self.v*self.i*self.dt
        self.i+=1
        torque=self.kp*(target-d.qpos[self.arm])+self.kv*(self.v-d.qvel[self.vel])
        # LIBERO arm uses torque motors, unlike the implicitly damped Menagerie actuators.
        # Solve the backward velocity term with the current arm mass block.
        M=np.zeros((self.m.nv,self.m.nv))
        mj.mj_fullM(self.m,M,d.qM)
        M=M[np.ix_(self.vel,self.vel)]
        request=M@np.linalg.solve(M+self.dt*np.diag(self.kv),torque)+d.qfrc_bias[self.vel]
        return request

class Worker:
    def __init__(self):
        self.env=None
        self.task=None
        self.servo=None
        self.original=None
        self.watch=()
    def close(self):
        if self.servo:self.servo.restore()
        self.servo=None
        if self.env is not None:self.env.close()
        self.env=None
        self.original=None
    def reset(self,task,init=0,absolute=False,control="native",seed=0,score_item=None,exchange=False):
        if self.original is not None:
            self.env.env.parsed_problem["goal_state"]=self.original
            self.original=None
        self.watch=()
        if self.servo:self.servo.restore()
        self.servo=None
        if self.task!=task or not self.env:
            self.close()
            self.task=task
            self.env=OffScreenRenderEnv(bddl_file_name=str(task_path(task)),camera_heights=256,
                        camera_widths=256,control_freq=20,hard_reset=True)
        env=self.env
        env.seed(seed)
        env.reset()
        self.robot=env.robots[0]
        self.robot.controller.use_delta=True
        v=np.load(BASE/"inits"/(task+".npy"),allow_pickle=False)
        state=v[init].copy()
        if exchange:
            assert score_item is not None
            # Controlled counterfactual only, before physics settles. Preserve z, attitude,
            # the other objects and all velocities. MuJoCo flattened state starts with time.
            m=env.sim.model._model
            slots=[]
            for obj in ("alphabet_soup_1","cream_cheese_1"):
                jid=m.body_jntadr[env.env.obj_body_id[obj]]
                assert jid>=0 and m.jnt_type[jid]==mj.mjtJoint.mjJNT_FREE
                slots.append(1+int(m.jnt_qposadr[jid]))
            xy=np.array(slots)[:,None]+np.arange(2)
            state[xy]=state[xy[::-1]].copy()
        self.obs=env.set_init_state(state)
        for _ in range(10): self.obs,_,_,_=env.step([0.]*6+[-1.])
        self.absolute=absolute
        self.robot.controller.use_delta=not absolute
        if control=="servo":self.servo=JointServo(self.robot,env.sim)
        elif control!="native":raise ValueError(control)
        self.done=False
        self.t=0
        self.recent=[]
        self.speed=0.
        self.lastq=env.sim.data.qpos.copy()
        self.pose_checks()
        if score_item is not None:
            # Language counterfactual only. Preserve object layout, appearance, robot
            # and proprioception. Evaluate the same LIBERO predicate on either item.
            self.watch=("alphabet_soup_1","cream_cheese_1")
            assert score_item in self.watch
            sim=self.env.env
            self.original=sim.parsed_problem["goal_state"]
            assert len(self.original)==1
            relation,source,region=self.original[0]
            assert source in self.watch and relation.lower()=="in" and region=="basket_1_contain_region"
            assert all(obj in sim.obj_body_id for obj in self.watch)
            self.predicates={obj:[relation,obj,region] for obj in self.watch}
            sim.parsed_problem["goal_state"]=[self.predicates[score_item]]
            self.scored=score_item
            assert not self.env.check_success()
        return self.reply()
    def items(self):
        if not self.watch:return None
        e=self.env.env
        return {obj:dict(pos=self.env.sim.data.body_xpos[e.obj_body_id[obj]].tolist(),
                         inside=bool(e._eval_predicate(self.predicates[obj]))) for obj in self.watch}
    def pose_checks(self):
        q=self.obs["robot0_eef_quat"]
        r=Rotation.from_quat(q).as_matrix()@np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        idx=self.robot.eef_site_id
        actual=self.env.sim.data.site_xmat[idx].reshape(3,3)
        # Sensor sample and live site can differ by a physics tick after settling.
        self.pose_err=[float(np.degrees(Rotation.from_matrix(r@actual.T).magnitude())),
                       float(np.linalg.norm(self.obs["robot0_eef_pos"]-self.env.sim.data.site_xpos[idx])*1000)]
        assert self.pose_err[0]<.1 and self.pose_err[1]<.25, self.pose_err
    def state(self):
        q=np.asarray(self.obs["robot0_eef_quat"],np.float32)
        w=np.clip(q[3],-1.,1.)
        den=np.sqrt(1.-w*w)
        rv=q[:3]*(2*np.arccos(w)/den if den>1e-8 else 0.)
        return np.r_[self.obs["robot0_eef_pos"],rv,self.obs["robot0_gripper_qpos"]].astype(np.float32)
    def reply(self):
        images=[np.ascontiguousarray(self.obs[k][::-1,::-1]) for k in ("agentview_image","robot0_eye_in_hand_image")]
        rgb=np.stack(images)
        assert rgb.shape==(2,256,256,3) and rgb.dtype==np.uint8
        return dict(t=self.t,obs=self.state().tolist(),records=self.recent,success=self.done,items=self.items(),
                    rgb=base64.b64encode(rgb.tobytes()).decode("ascii"),language=self.task.replace("_"," "),
                    bddl_language=self.env.language_instruction,reset_difference_deg_mm=self.pose_err,
                    state_hash=hashlib.sha256(self.env.sim.get_state().flatten().tobytes()).hexdigest())
    def step(self,actions):
        self.recent=[]
        for act in np.asarray(actions,float):
            if self.done:break
            assert act.shape==(7,) and np.isfinite(act).all()
            if self.servo:self.servo.start(act,self.absolute)
            self.obs,reward,done,info=self.env.step(act)
            self.t+=1
            self.done=bool(self.env.check_success())
            sim=self.env.sim
            self.recent.append(dict(state=self.state().tolist(),reward=float(reward),done=bool(done),
               ratio=self.servo.ratio if self.servo else None,success=self.done,
               joint=sim.data.qpos[self.robot._ref_joint_pos_indexes].tolist(),
               jvel=sim.data.qvel[self.robot._ref_joint_vel_indexes].tolist()))
            if self.watch:
                items=self.items()
                assert self.done==items[self.scored]["inside"]
                self.recent[-1]["items"]=items
        return self.reply()

def main():
    channel=sys.stdout
    sys.stdout=sys.stderr
    setup()
    w=Worker()
    try:
        for line in sys.stdin:
            msg=json.loads(line)
            op=msg.pop("op")
            if op=="quit":break
            if op=="reset":payload=w.reset(**msg)
            elif op=="step":payload=w.step(**msg)
            else:raise KeyError(op)
            print("REPLY "+json.dumps(payload,allow_nan=False),file=channel,flush=True)
    except Exception:
        traceback.print_exc()
        print("ERROR",file=channel,flush=True)
        raise
    finally:w.close()
if __name__=="__main__":main()
