"""Attach one torque-controlled native Panda after all original joints and actuators."""
from native_env import *
from copy import deepcopy
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class Fixture:
    x:float=.020
    y:float=-.555
    yaw:float=90.
    pen:float=.160
    radius:float=.00105
    stiffness:float=280.0
    damping:float=1.45
    tilt:float=37.
    azimuth:float=0.

def vec(x):
    return " ".join("%.10g"%v for v in x)

def arm_xml(xml,s):
    root=ET.fromstring(xml)
    world=root.find("worldbody")
    arm=deepcopy(world.find("body[@name='robot0_base']"))
    palm=arm.find(".//body[@name='robot0_right_hand']")
    palm.remove(palm.find("body[@name='gripper0_right_gripper']"))
    for parent in arm.iter():
        for cam in list(parent.findall("camera")):
            parent.remove(cam)
    for node in arm.iter():
        if node.get("name"):
            node.set("name","aux_"+node.get("name"))
        if node.tag=="geom" and node.get("group")=="1":
            node.attrib.pop("material",None)
            node.set("rgba",".32 .69 .67 1")
    arm.set("pos",vec([s.x,s.y,0.]))
    arm.set("quat",vec([np.cos(np.deg2rad(s.yaw/2)),0,0,np.sin(np.deg2rad(s.yaw/2))]))
    world.append(arm)
    # Identical arm inertias to the first Panda. The tool is fixed to its flange; the nib can yield axially.
    ET.SubElement(palm,"geom",name="pen_mount",type="cylinder",size=".028 .018",
                  pos="0 0 .018",rgba=".1 .18 .27 1",group="1")
    ET.SubElement(palm,"geom",name="pen_barrel",type="capsule",size=".0055",
                  fromto=vec([0,0,.033,0,0,s.pen-.029]),rgba=".035 .23 .30 1",group="1")
    ET.SubElement(palm,"geom",name="pen_ferrule",type="capsule",size=".0032",
                  fromto=vec([0,0,s.pen-.029,0,0,s.pen-.013]),rgba=".83 .50 .13 1",group="1")
    ET.SubElement(palm,"site",name="aux_aim",type="sphere",size=".0006",
                  pos=vec([0,0,s.pen]),rgba="0 0 0 0")
    nib=ET.SubElement(palm,"body",name="pen_nib",pos=vec([0,0,s.pen]),gravcomp="1")
    ET.SubElement(nib,"inertial",pos="0 0 0",mass=".0025",diaginertia="1.e-7 1.e-7 1.e-7")
    ET.SubElement(nib,"joint",name="pen_slide",type="slide",limited="true",range="-.008 .0015",
                  axis="0 0 1",damping=str(s.damping),stiffness=str(s.stiffness))
    ET.SubElement(nib,"geom",name="pen_stem",type="capsule",size=".00086",group="1",
                  fromto="0 0 -.016 0 0 -.0010",rgba=".16 .21 .22 1",contype="0",conaffinity="0")
    ET.SubElement(nib,"geom",name="pen_tip",type="sphere",size=str(s.radius),group="1",
                  priority="2",friction=".16 .0001 .0001",solref=".005 1",solimp=".96 .99 .0004",
                  rgba=".04 .08 .12 1",condim="3")
    actuators=root.find("actuator")
    motors=[x for x in actuators if x.get("joint","").startswith("robot0_")]
    assert len(motors)==7
    for motor in motors:
        m=deepcopy(motor)
        for field in ("name","joint"):
            m.set(field,"aux_"+m.get(field))
        actuators.append(m)
    return ET.tostring(root,encoding="unicode")

def attach(env,s=Fixture()):
    m0=env.sim.model._model
    xml=arm_xml(env.env.model.get_xml(),s)
    env.reset_from_xml_string(xml)
    m=env.sim.model._model
    assert (m.nq,m.nv,m.nu)==(m0.nq+8,m0.nv+8,m0.nu+7)
    for tag,num in [("joint",m0.njnt),("actuator",m0.nu),("body",m0.nbody),("geom",m0.ngeom)]:
        for i in range(num):
            assert getattr(m,tag)(i).name==getattr(m0,tag)(i).name,(tag,i)
    np.testing.assert_array_equal(m.body_mass[:m0.nbody],m0.body_mass)
    return m

def expand(state,q):
    assert state.shape==(110,) and len(q)==7
    return np.r_[state[:59],q,0.,state[59:],np.zeros(8)]

DEFAULT_Q=np.array([.01,-.24,-.02,-2.32,-.01,2.1,.79])
J=slice(58,65)
V=slice(51,58)
U=slice(9,16)

class IK:
    def __init__(self,m):
        self.m=m
        self.d=mj.MjData(m)
        self.site=m.site("aux_aim").id
        self.lo,self.hi=m.jnt_range[-8:-1].T
        self.last=DEFAULT_Q.copy()

    def fk(self,q):
        d,m=self.d,self.m
        d.qpos[J]=q
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_camlight(m,d)
        # mj_kinematics updates body poses. A local site is rigidly fixed to the palm.
        h=m.site_bodyid[self.site]
        a=d.xmat[h].reshape(3,3)[:,2]
        return d.xpos[h]+a*m.site_pos[self.site,2],a.copy()

    def solve(self,pos,axis,q0=None,n=100):
        d,m=self.d,self.m
        q=self.last.copy() if q0 is None else q0.copy()
        jac=np.zeros((6,m.nv))
        h=m.site_bodyid[self.site]
        for _ in range(n):
            x,a=self.fk(q)
            dx=pos-x
            dr=np.cross(a,axis)
            if np.linalg.norm(dx)<.000008 and np.linalg.norm(a-axis)<.000090:
                self.last=q.copy()
                return q
            mj.mj_jac(m,d,jac[:3],jac[3:],x,h)
            mat=jac[:,V].copy()
            mat[3:]=.16*(np.eye(3)-np.outer(a,a))@mat[3:]
            rhs=np.r_[dx,.16*dr]
            delta=mat.T@np.linalg.solve(mat@mat.T+.004**2*np.eye(6),rhs)
            q=np.clip(q+delta/max(1.,abs(delta).max()/.14),self.lo+.02,self.hi-.02)
        raise ValueError("unreachable: %.3f mm %.2f deg"%(np.linalg.norm(dx)*1e3,np.degrees(np.arccos(np.clip(a@axis,-1,1)))))

def contact_labels(m,d):
    def label(g):
        return m.geom(g).name or m.body(m.geom_bodyid[g]).name
    return [(label(c.geom[0]),label(c.geom[1])) for c in d.contact if any(
        m.body(m.geom_bodyid[g]).name.startswith(("aux_","pen_")) for g in c.geom)]

def probe():
    s=Fixture()
    env=environment()
    m=attach(env,s)
    print("attached",m.nq,m.nv,m.nu,flush=True)
    ik=IK(m)
    print("pose",ik.fk(DEFAULT_Q))
    initial=np.load(BASE/"inits"/(TASK+".npy"))[0]
    env.set_init_state(expand(initial,DEFAULT_Q))
    d=env.sim.data._data
    np.testing.assert_allclose(ik.fk(DEFAULT_Q)[0],d.site_xpos[ik.site],atol=1e-7)
    print("actuators",m.actuator_ctrlrange[U,1])
    axis=np.array([-.60,0,-.80])
    for point in [[.215,-.26,.28],[.165,-.05,.24],[.063,-.02,.19],[.065,.10,.15]]:
        try:
            q=ik.solve(np.array(point),axis)
            ik.d.qpos[:58]=d.qpos[:58]
            mj.mj_forward(m,ik.d)
            print(point,q.round(4),contact_labels(m,ik.d))
        except ValueError as ex:
            print(point,ex)
    print("env step",env.step([0.]*6+[-1.])[1:3])
    env.close()

if __name__=="__main__":
    probe()
