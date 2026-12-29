"""Single-arm simulation. The nominal planner cannot access the perturbed surface."""
from xml.etree import ElementTree as ET
from functools import lru_cache
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from paths import (R, ROOT, TOP, TIP_R, DT, SUB, DRAW, SETTLE, LIFT, PERIOD, pose,
                   unwrap, PHASES, AIR, PRELOAD)

SOURCE = ROOT / "third_party/panda"
F_MARK = .15
F_STAR = .85
F_MAX = 1.60
K_SPRING = 650.
HOME = np.array([0., -.35, 0., -2., 0., 1.65, .75])
SPEED_LIMIT = np.array([2.175]*4 + [2.61]*3)  # engineering screen in rad/s


def vector(p):
    return " ".join(map(str, p))


def camera(parent, name, pos, aim, right, fovy):
    back = np.subtract(pos, aim)
    back /= np.linalg.norm(back)
    up = np.cross(back, right)
    up /= np.linalg.norm(up)
    ET.SubElement(parent, "camera", name=name, pos=vector(pos), fovy=str(fovy),
                  xyaxes=vector(np.r_[np.cross(up, back), up]))


@lru_cache(maxsize=16)
def model(shape, case):
    # Menagerie Panda retains arm dynamics, actuator limits and collision meshes.
    root = ET.parse(SOURCE/"panda.xml").getroot()
    root.find("compiler").set("meshdir", (SOURCE/"assets").as_posix())
    root.find("option").attrib.update(timestep=str(DT), cone="elliptic", iterations="50")
    for tag in ("keyframe", "tendon", "equality"):
        root.remove(root.find(tag))
    act = root.find("actuator")
    act.remove(act[-1])
    meshes = root.find("asset")
    for mesh in meshes.findall("mesh"):
        if not mesh.get("name"):
            meshes.remove(mesh)
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class") == "visual":
                body.remove(geom)
    hand = root.find(".//body[@name='hand']")
    camera(root.find("worldbody"), "front", [1.05, -.90, .73],
           [.245, 0., .345], [.90, .805, 0.], 43)
    camera(hand, "wrist", [0., -.065, .055], [0., 0., .155], [1., 0., 0.], 49)
    for finger in hand.findall("body"):
        hand.remove(finger)
    ET.SubElement(hand, "geom", name="barrel", type="capsule", size=".004",
                  fromto="0 0 .060 0 0 .141", mass=".03")
    nib = ET.SubElement(hand, "body", name="nib", pos="0 0 .155")
    ET.SubElement(nib, "joint", name="compression", type="slide", axis="0 0 -1",
                  range="-.0003 .007", stiffness=str(K_SPRING), damping="3.5",
                  armature=".002", springref="0")
    ET.SubElement(nib, "geom", name="tip", type="sphere", size=str(TIP_R),
                  mass=".008", friction=".15 .001 .0001", solref=".005 1",
                  solimp=".96 .99 .0005", priority="2")
    ET.SubElement(nib, "site", name="point", size=".0001")
    origin, rot = pose(case)
    work = ET.SubElement(root.find("worldbody"), "body", name="work", pos=vector(origin),
                         quat=vector(np.roll(Rotation.from_matrix(rot).as_quat(), 1)))
    if hasattr(shape, "compile"):
        return shape.compile(root, work)
    spec = dict(plane=dict(type="box", size=".11 .11 .01", pos="0 0 -.01"),
                cylinder=dict(type="cylinder", size=f"{R} .1", pos=f"0 0 {-R}", quat="1 0 1 0"),
                sphere=dict(type="sphere", size=str(R), pos=f"0 0 {-R}"))
    ET.SubElement(work, "geom", name="canvas", **spec[shape])
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def ik(shape, prog, *, fixed_axis=None, initial_q=None):
    """Track 3 position and 2 direction constraints. Keep local roll free."""
    m = model(shape, "nominal")
    d = mj.MjData(m)
    d.qpos[:7] = HOME if initial_q is None else initial_q
    jac = np.zeros((6, m.nv))
    ident = np.eye(7)
    q, depth_gain = [], []
    for i, (p, n, h) in enumerate(zip(prog["ref"], prog["normal"], prog["height"])):
        goal = TOP + p + (TIP_R+h)*n
        # Optional ablation keeps tip-centre goals and force-correction direction
        # unchanged while fixing the pen direction. Roll is still unconstrained.
        pen = n if fixed_axis is None else fixed_axis
        for _ in range(65):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_camlight(m, d)
            # Use the body origin, which coincides with the nib site.
            bid = m.body("nib").id
            z = d.xmat[bid].reshape(3, 3)[:, 2]
            ep = goal - d.xpos[bid]
            er = np.cross(z, -pen)
            mj.mj_jacBody(m, d, jac[:3], jac[3:], bid)
            J = jac[:, :7].copy()
            J[3:] = .15*(np.eye(3)-np.outer(z,z))@J[3:]
            inv = np.linalg.solve(J.T@J + .002**2*ident, J.T)
            if np.linalg.norm(ep) < 2e-6 and np.linalg.norm(z+pen) < 2e-5:
                break
            dq = inv @ np.r_[ep, .15*er]
            d.qpos[:7] += dq / max(1., np.abs(dq).max()/.15)
        else:
            raise ValueError(f"unconverged IK at interval {i}")
        q.append(d.qpos[:7].copy())
        depth_gain.append(inv[:, :3] @ (-n))
    q = np.array(q)
    if np.any(q < m.jnt_range[:7,0]) or np.any(q > m.jnt_range[:7,1]):
        raise ValueError("joint range in planned path")
    return q, np.array(depth_gain)


def servos(m, d, start, target, sub):
    """Expand one commanded joint target into the controls for this interval."""
    kp, kv = m.actuator_gainprm[:, 0], -m.actuator_biasprm[:, 2]
    v = (target-start)/(sub*DT)
    base = start + kv/kp*v
    for step in range(sub):
        yield np.clip(base + v*step*DT + d.qfrc_bias[:7]/kp,
                      m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])


def rollout(shape, case, prog, plan, feedback, *, sub=SUB, action_dtype=np.float64):
    """Use simulated contact forces. Save aligned pre-step states and applied controls."""
    m = model(shape, case)
    d = mj.MjData(m)
    q, gain = plan
    d.qpos[:7] = q[0]  # the only state reset
    mj.mj_forward(m, d)
    origin, rot = pose(case)
    tip, surface = m.geom("tip").id, m.geom("canvas").id
    pair = {tip, surface}
    bid = m.body("nib").id
    nframes = len(q)*sub
    state = np.empty((nframes, m.nq+m.nv))
    controls = np.empty((nframes, 7))
    applied = np.empty_like(controls)
    force = np.zeros(nframes)
    pos = np.full((nframes, 3), np.nan)
    axis = np.empty_like(pos)
    tip_center = np.empty_like(pos)
    other = np.zeros(nframes, bool)
    wrench = np.zeros(6)
    fbar = 0.
    depth = 0.
    correction = np.zeros(len(q))
    commands = np.empty_like(q, dtype=action_dtype)
    period = sub*DT
    # Bias and target-velocity compensation for the Menagerie position servos.
    # Only the outer loop uses force, both conditions share identical joint servos.
    current = q[0].copy()
    for j, phase in enumerate(prog["phase"]):
        if feedback and phase in (SETTLE, DRAW):
            depth = np.clip(depth + period*np.clip(.009*(F_STAR-fbar), -.012, .012),
                            -.0035, .0035)
        elif phase != LIFT:
            depth = 0.
        correction[j] = depth
        amp = np.clip((AIR-prog["height"][j])/(AIR+PRELOAD),0,1)
        k = min(j+1,len(q)-1)
        commands[j] = q[k] + depth*amp*gain[k]
        target = commands[j].astype(float)
        for step, ctrl in enumerate(servos(m, d, current, target, sub)):
            i = j*sub + step
            d.ctrl[:] = ctrl
            state[i,:m.nq], state[i,m.nq:] = d.qpos, d.qvel
            controls[i] = d.ctrl
            mj.mj_step(m, d)
            applied[i] = d.actuator_force
            # implicitfast leaves Cartesian quantities at the pre-integration state.
            tip_center[i] = d.xpos[bid]
            axis[i] = d.xmat[bid].reshape(3,3)[:,2]
            strongest = 0.
            for cid in range(d.ncon):
                c = d.contact[cid]
                if {c.geom1, c.geom2} != pair:
                    other[i] = True
                    continue
                mj.mj_contactForce(m, d, cid, wrench)
                if wrench[0] > strongest:
                    strongest = wrench[0]
                    pos[i] = c.pos
                force[i] += wrench[0]
            fbar += .2*(force[i]-fbar)
        current = target
    if not np.isfinite(state).all() or abs(d.time - nframes*DT)>1e-6:
        raise ValueError("invalid physics rollout")
    local = (pos-origin) @ rot
    return dict(qpos=state[:, :m.nq], qvel=state[:, m.nq:], ctrl=controls,
                torque=applied, fn=force, contact_world=pos, contact_local=local,
                ink_uv=unwrap(local, shape), mark=force>=F_MARK, axis=axis,
                tip_center_world=tip_center,
                other_contact=other, depth_correction=correction, dt=DT, sub=sub,
                action=commands, final_qpos=d.qpos.copy(), final_qvel=d.qvel.copy(),
                phase_names=PHASES, qref=q, shape=shape, case=case, feedback=feedback, **prog)
