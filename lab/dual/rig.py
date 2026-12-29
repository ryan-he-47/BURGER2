"""Two Menagerie Panda arms. The object is a 6-DOF free body from t=0."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
import sys

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[2]
sys.path[0:0] = [str(ROOT/"pilot"), str(ROOT/"lab/layout")]
from paths import DT, TIP_R
from robot import K_SPRING, SOURCE, HOME, vector, camera
from scan_rig import Patch

OUT = ROOT/"output/dual"
DRAW_ARM = slice(0, 7)
SUPPORT_ARM = slice(8, 15)
ARM = np.r_[0:7, 8:15]
DT_CMD = .05
SUB = round(DT_CMD / DT)
PARK = np.array([.407, 0., .355])
DOWN = np.array([0., 0., -1.])
# Hand +Z points from palm to pads. The palm approaches the +X end of the object.
GRIP_R = np.array([[0., 0., -1.], [0., -1., 0.], [-1., 0., 0.]])
GRIP_TCP = .0584 + .0445
PEDESTAL = .12
ELEVATION = .097
GRIP_K = 1600.
SUPPORT_SEED = np.array([-1.3, -.92, 2.06, -2.33, -2.11, 2.36, .98])


@dataclass(frozen=True)
class Setup:
    asset: str
    mass_kg: float
    radius_m: float
    length_m: float
    grip_x: float
    grip_y: float
    grip_z: float
    closing: float
    mu: float = 1.10
    spin: float = .006
    solver_ratio: float = 200.
    base_x: float = 1.08
    base_y: float = .29
    object_x: float = .47
    object_y: float = 0.
    dx: float = 0.
    dy: float = 0.
    collision: str = "single"
    roll_deg: float = 0.

    def inertia(self):
        m, r, h = self.mass_kg, self.radius_m, self.length_m
        if self.asset == "ycb_apple":
            return [.4*m*r**2]*3
        return [.5*m*r**2, *([m*(3*r**2+h**2)/12]*2)]

    @property
    def grip_center(self):
        return np.array([self.grip_x, self.grip_y, self.grip_z])

    def origin(self, patch):
        """Neutral patch origin. A tilted start can change the required clearance."""
        return np.array([self.object_x, self.object_y,
                         PEDESTAL - self.start_vertices(patch)[:, 2].min() + .00008])

    def start_vertices(self, patch):
        if not self.roll_deg:
            return patch.v
        r = Rot.from_euler("x", self.roll_deg, degrees=True).as_matrix()
        return (patch.v-self.grip_center)@r.T + self.grip_center

    def start_pose(self, patch):
        r = Rot.from_euler("x", self.roll_deg, degrees=True)
        pos = self.origin(patch)
        if self.roll_deg:
            pos += self.grip_center - r.apply(self.grip_center)
        return pos, r


# Engineering proxies, not measured inertial or friction parameters.
DEFAULTS = {
    "bottle": Setup("bottle", .09, .033, .128, .031, -.00015, -.033, .018),
    "ycb_apple": Setup("ycb_apple", .105, .037, .072, .003, .0001, -.0375, .022),
}


def scene(cfg, patch, *, beauty=False):
    assert cfg.asset == patch.key
    root = ET.parse(SOURCE/"panda.xml").getroot()
    root.set("model", "BURGER2 dual")
    root.find("compiler").set("meshdir", (SOURCE/"assets").as_posix())
    root.find("option").attrib.update(timestep=str(DT), cone="elliptic", iterations="50",
                                      impratio=str(cfg.solver_ratio))
    root.remove(root.find("keyframe"))
    world = root.find("worldbody")
    draw = world.find("body")
    asset = root.find("asset")
    for mesh in asset.findall("mesh"):
        if mesh.get("name") or mesh.get("file") == "finger_0.obj":
            continue
        if beauty:
            mesh.set("file", (ROOT/"assets/panda_visual"/mesh.get("file")).as_posix())
        else:
            asset.remove(mesh)
    if not beauty:
        for body in draw.iter("body"):
            for geom in body.findall("geom"):
                if geom.get("class") == "visual":
                    body.remove(geom)
    support = deepcopy(draw)
    world.append(support)
    support.attrib.update(pos=vector([cfg.base_x, cfg.base_y, 0]), quat="0 0 0 1")
    for elm in support.iter():
        if elm.get("name") and not elm.get("name").startswith("finger_joint"):
            elm.set("name", "support_"+elm.get("name"))
        if elm.get("class", "").startswith("fingertip_pad_"):
            elm.attrib.update(condim="4", friction=vector([cfg.mu, cfg.spin, .0001]),
                              priority="1", solref=".006 1", solimp=".92 .98 .001")
    ET.SubElement(root.find("contact"), "exclude", body1="support_link0", body2="support_link1")
    actuators = root.find("actuator")
    squeeze = actuators[-1]
    actuators.remove(squeeze)
    for motor in list(actuators):
        partner = deepcopy(motor)
        for k in ("joint", "name"):
            partner.set(k, "support_"+motor.get(k))
        actuators.append(partner)
    # Act on mean jaw displacement in metres. Each pad gets half the tendon force.
    squeeze.attrib.update(name="grip", ctrlrange="0 .04", forcerange="-50 50",
                           gainprm=str(GRIP_K), biasprm=f"0 -{GRIP_K} -20")
    actuators.append(squeeze)
    hand = draw.find(".//body[@name='hand']")
    for finger in hand.findall("body"):
        hand.remove(finger)
    ET.SubElement(hand, "geom", name="barrel", type="capsule", size=".004",
                  fromto="0 0 .06 0 0 .141", mass=".03", rgba=".13 .19 .26 1")
    nib = ET.SubElement(hand, "body", name="nib", pos="0 0 .155")
    ET.SubElement(nib, "joint", name="compression", type="slide", axis="0 0 -1",
                  range="-.0003 .007", stiffness=str(K_SPRING), damping="3.5",
                  armature=".002", springref="0")
    ET.SubElement(nib, "geom", name="tip", type="sphere", size=str(TIP_R),
                  mass=".008", friction=".15 .001 .0001", priority="2", rgba=".04 .06 .1 1")
    ET.SubElement(nib, "site", name="point", size=".0001")
    # Decorative shaft ends before the contact sphere. No additional inertia or collisions.
    ET.SubElement(nib, "geom", type="capsule", fromto="0 0 -.018 0 0 -.0016",
                  size=".00125", contype="0", conaffinity="0", mass="0", rgba=".95 .56 .13 1")
    ET.SubElement(hand, "geom", type="cylinder", pos="0 0 .099", size=".0042 .018",
                  contype="0", conaffinity="0", mass="0", rgba=".1 .65 .66 1")
    # A low plinth leaves free space for the fingers to approach horizontally.
    ET.SubElement(world, "geom", name="table", type="box", pos=".58 0 -.033",
                  size="1.3 .8 .032", rgba=".67 .72 .78 1")
    cradle(world, cfg, patch)
    start, rotation = cfg.start_pose(patch)
    work = ET.SubElement(world, "body", name="work", pos=vector(start+[cfg.dx, cfg.dy, 0]),
                         quat=vector(np.roll(rotation.as_quat(), 1)))
    ET.SubElement(work, "freejoint", name="object_free")
    ET.SubElement(work, "inertial", pos=vector([0., 0., -cfg.radius_m]),
                  mass=str(cfg.mass_kg), diaginertia=vector(cfg.inertia()))
    cameras(world, hand)
    m = patch.compile(root, work)
    if cfg.collision in ("single", "legacy"):
        m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_MULTICCD
    if cfg.collision in ("legacy", "multi_legacy"):
        m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_NATIVECCD
    assert (m.nq, m.nv, m.nu, m.neq) == (24, 23, 15, 1)
    assert m.joint("object_free").qposadr[0] == 17
    assert m.joint("object_free").type[0] == mj.mjtJoint.mjJNT_FREE
    assert np.array_equal(m.actuator_trnid[:14, 0], ARM)
    assert {m.eq_obj1id[0], m.eq_obj2id[0]} == {15, 16}
    return m


def cradle(world, cfg, patch):
    """Fixed, shallow V support. Fit finite flat faces to the scan, never attach it."""
    apple = cfg.asset == "ycb_apple"
    center = cfg.origin(patch)
    x0 = cfg.object_x + (-.004 if apple else -.01)
    base = PEDESTAL-.006
    ET.SubElement(world, "geom", name="plinth", type="box", pos=vector([x0, cfg.object_y, base/2]),
                  size=vector([.036 if apple else .052, .037, base/2]), rgba=".24 .32 .41 1")
    yaw = np.deg2rad([45, 135, 225, 315] if apple else [90, 270])
    for i, a in enumerate(yaw):
        r = Rot.from_euler("ZY", [a, -.48])
        normal = r.as_matrix()[:, 2]
        target = np.array([x0, cfg.object_y, center[2]-cfg.radius_m])-cfg.radius_m*normal
        h = np.min(cfg.start_vertices(patch)@normal) + normal@(center-target)
        top = target + (h-.00008)*normal
        ET.SubElement(world, "geom", name=f"plinth_{i}", type="box",
                      pos=vector(top - .007*normal), quat=vector(np.roll(r.as_quat(), 1)),
                      size=vector([.013, .013 if apple else .047, .007]),
                      solref=".006 1", solimp=".92 .98 .001", rgba=".39 .5 .59 1")


def cameras(world, hand):
    ET.SubElement(world, "light",
                           pos=".1 -.6 1.6", dir=".2 .35 -1", diffuse=".57 .56 .55",
                           castshadow="true")
    ET.SubElement(world, "light", pos="1.15 .5 1.25", dir="-.35 -.3 -1",
                  diffuse=".27 .3 .33", castshadow="false")
    camera(world, "overview", [.58, -1.67, .87], [.58, 0, .31], [1, 0, 0], 33)
    camera(world, "front", [.28, -.44, .399], [.47, 0, .239], [.44, -.19, 0], 36)
    camera(hand, "wrist", [0., -.065, .055], [0., 0., .155], [1., 0., 0.], 49)


class Solver:
    """Scratch FK and damped IK. Never writes positions in the live simulation."""
    def __init__(self, model):
        self.m, self.d = model, mj.MjData(model)
        self.jac = np.empty((6, model.nv))
        self.pen = model.body("nib").id
        self.grasp = model.body("support_hand").id
        self.d.qpos[DRAW_ARM] = HOME
        self.d.qpos[SUPPORT_ARM] = SUPPORT_SEED
        self.d.qpos[15:17] = .04

    def fk(self):
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)

    def solve(self, pos, target, *, support=False, init=None, strict=True):
        body = self.grasp if support else self.pen
        arm = SUPPORT_ARM if support else DRAW_ARM
        q = self.d.qpos[arm]
        if init is not None:
            q[:] = init
        for _ in range(90):
            self.fk()
            r = self.d.xmat[body].reshape(3, 3)
            ep = pos-self.d.xpos[body]
            if support:
                er = Rot.from_matrix(target@r.T).as_rotvec()
            else:
                er = np.cross(r[:, 2], target)
            if (ep@ep < 1e-12 and er@er < 1e-10 and
                    (support or r[:, 2]@target > .999)):
                if strict and np.any((q < self.m.jnt_range[arm, 0]) | (q > self.m.jnt_range[arm, 1])):
                    raise ValueError(f"joint range {body} {q.round(3)}")
                return q.copy()
            mj.mj_jacBody(self.m, self.d, self.jac[:3], self.jac[3:], body)
            j = self.jac[:, arm].copy()
            if not support:
                j[3:] -= np.outer(r[:, 2], r[:, 2]@j[3:])
            j[3:] *= .16
            v = np.linalg.solve(j.T@j + .003**2*np.eye(7), j.T@np.r_[ep, .16*er])
            q += v / max(1., abs(v).max()/.18)
        raise ValueError(f"IK failed {body} {pos.round(4)} {q.round(3)}")


def grip_pose(cfg, origin, *, height=0., angle=0., back=0.):
    rot = Rot.from_euler("x", angle).as_matrix()
    center = origin+cfg.grip_center+[0., 0., height]
    return center + rot[:, 0]*(GRIP_TCP + back), rot@GRIP_R


def pairs(m, d):
    def label(g):
        return m.geom(g).name or m.body(m.geom_bodyid[g]).name
    return [(label(c.geom1), label(c.geom2), round(float(c.dist)*1000, 3)) for c in d.contact]


if __name__ == "__main__":
    for cfg in DEFAULTS.values():
        p = Patch(cfg.asset)
        m = scene(cfg, p)
        ik = Solver(m)
        print(cfg.asset, "pen", ik.solve(PARK, DOWN).round(3))
        for b, h in [(.087, 0.), (0., 0.), (0., ELEVATION)]:
            goal = grip_pose(cfg, cfg.origin(p), back=b, height=h)
            q = ik.solve(*goal, support=True, strict=False)
            mj.mj_forward(m, ik.d)
            print("grip", b, h, q.round(3), pairs(m, ik.d))
