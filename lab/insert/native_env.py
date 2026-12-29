"""Offline loader on top of the pinned LIBERO/robosuite runtime used by lab/id."""
from source import ROOT,BASE,OUT,TASK,ASSET,DEMO,fingerprint,SHA,dump,load,DIR
import os,sys,time
import libero_env as le
le.setup()
from libero.libero.envs.env_wrapper import ControlEnv
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
import xml.etree.ElementTree as ET
import h5py

def environment():
    env=ControlEnv(bddl_file_name=str(le.task_path(TASK)),control_freq=20,use_camera_obs=False,
         has_renderer=False,has_offscreen_renderer=False,ignore_done=True,hard_reset=False)
    env.seed(0)
    env.reset()
    return env

def begin(env,state):
    """Set both MuJoCo state and the Panda's non-physical action integrator.

    These LIBERO trajectories start after 0.25 s with an opened gripper. A new
    robosuite process has a zero accumulator. A second reset keeps the previous
    run's value. See calibrate.py for the first three recorded frames.
    """
    env.seed(0)
    env.reset()
    env.set_init_state(state)
    assert np.isclose(state[0],.25) and state[8]>.030 and state[9]<-.030
    env.robots[0].gripper.current_action=np.array([1.,-1.])

def probe():
    dset=np.load(BASE/"inits"/(TASK+".npy"),allow_pickle=False)
    env=environment()
    env.set_init_state(dset[0])
    m,d=env.sim.model._model,env.sim.data._data
    robot=env.robots[0]
    top=ET.fromstring(env.env.model.get_xml())
    DIR.mkdir(exist_ok=True,parents=True)
    (DIR/"source_scene.xml").write_text(ET.tostring(top,encoding="unicode"),encoding="utf8")
    print("m",m.nq,m.nv,m.nu,m.opt.timestep,"vectors",dset.shape,"sites",robot.eef_site_id)
    print("base",[(b.get("name"),b.get("pos")) for b in top.find("worldbody").findall("body")][:12])
    print("q",np.round(d.qpos[:9],3))
    for j in range(1,m.nbody):
        b=m.body(j)
        if j<17 or ASSET in b.name or "basket_1" in b.name:
            print(j,b.name,np.round(d.xpos[j],4))
    for j in range(m.ngeom):
        g=m.geom(j)
        if ASSET in m.body(g.bodyid[0]).name:
            print(j,g.name,g.type,g.size,d.geom_xpos[j],d.geom_xmat[j].round(3))
    print("arm",robot._ref_joint_pos_indexes,"vel",robot._ref_joint_vel_indexes,
          "ctrl",robot._ref_joint_actuator_indexes,"eef",m.site(robot.eef_site_id).name)
    print("gravity",m.opt.gravity,"fric",m.opt.cone,"solver",m.opt.solver,"iter",m.opt.iterations)
    print("step",env.step([0.]*6+[-1.])[1:3],env.check_success())
    env.close()
    print("done")

if __name__=="__main__":
    probe()
