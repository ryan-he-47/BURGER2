"""Single dynamics path for online teachers and independent, action-only replay."""
import numpy as np
import mujoco as mj
from rig import ARM, DT, SUB, DT_CMD
from robot import F_MARK

OPEN = .0399


class Physics:
    def __init__(self, m, initial, count):
        self.m = m
        d = self.d = mj.MjData(m)
        d.qpos[:] = initial  # only state initialization in the forward simulation
        self.current = np.r_[initial[ARM], initial[15:17].mean()]
        d.ctrl[:] = self.current
        mj.mj_forward(m, d)
        self.kp = m.actuator_gainprm[:14, 0]
        self.lag = -m.actuator_biasprm[:14, 2]/self.kp
        self.lo, self.hi = m.actuator_ctrlrange.T
        self.work, self.hand, self.nib = [m.body(k).id for k in ('work', 'support_hand', 'nib')]
        self.tip, self.canvas, self.skin, self.stand, self.table = [
            m.geom(k).id for k in ('tip', 'canvas', 'skin', 'plinth', 'table')]
        wrap = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "wrap")
        if wrap >= 0:
            self.canvas = wrap
        self.pad = {g: i for i, b in enumerate(('support_left_finger', 'support_right_finger'))
                    for g in np.flatnonzero((m.geom_bodyid == m.body(b).id) &
                                             (m.geom_type == mj.mjtGeom.mjGEOM_BOX))}
        assert len(self.pad) == 10
        self.supports = {g for g in range(m.ngeom) if m.geom(g).name.startswith('plinth')}
        self.fo = np.zeros(6)
        self.fbar = 0.
        self.i = 0
        self.violations = {}
        n = count*SUB
        self.a = dict(qpos=np.empty((n, m.nq)), qvel=np.empty((n, m.nv)),
                      ctrl=np.empty((n, m.nu)), motor_force=np.empty((n, m.nu)),
                      fn=np.zeros(n), pad_N=np.zeros((n, 2)), base_N=np.zeros(n),
                      contact_O=np.full((n, 3), np.nan), contact_W=np.full((n, 3), np.nan),
                      tip_W=np.empty((n, 3)), axis_W=np.empty((n, 3)),
                      T_WO=np.empty((n, 3, 4)), T_WH=np.empty((n, 3, 4)),
                      forbidden=np.zeros(n, bool), clipped=np.zeros(n, bool))

    def pose(self):
        # Current measured free-joint pose, including the most recent integration.
        m = np.empty(9)
        mj.mju_quat2Mat(m, self.d.qpos[20:24])
        return self.d.qpos[17:20].copy(), m.reshape(3, 3)

    def tick(self, command, *, max_steps=SUB, trip_normal=None):
        # Optional partial tick for the Cartesian force interlock. Replay uses the recorded
        # length, without a sensor trigger. The intended duration of the ramp stays DT_CMD.
        if not 1 <= max_steps <= SUB:
            raise ValueError("invalid physics step count")
        m, d, a = self.m, self.d, self.a
        vel = (command-self.current)/DT_CMD
        base = self.current.copy()
        base[:14] += self.lag*vel[:14]
        for j in range(max_steps):
            i = self.i
            ctrl = base + (j*DT)*vel
            ctrl[:14] += d.qfrc_bias[ARM]/self.kp
            d.ctrl[:] = np.clip(ctrl, self.lo, self.hi)
            a['clipped'][i] = np.any(d.ctrl != ctrl)
            a['qpos'][i], a['qvel'][i], a['ctrl'][i] = d.qpos, d.qvel, d.ctrl
            mj.mj_step(m, d)
            a["motor_force"][i] = d.actuator_force
            # implicitfast Cartesian fields, contacts and force refer to pre-integration q.
            for name, b in (("T_WO", self.work), ("T_WH", self.hand)):
                a[name][i, :, 3] = d.xpos[b]
                a[name][i, :, :3] = d.xmat[b].reshape(3, 3)
            a["tip_W"][i] = d.xpos[self.nib]
            a["axis_W"][i] = d.xmat[self.nib, 2::3]
            x, y, z = 0., 0., 0.
            for k, c in enumerate(d.contact):
                g, h = c.geom1, c.geom2
                mj.mj_contactForce(m, d, k, self.fo)
                f = max(0., self.fo[0])
                if g == self.tip and h == self.canvas or g == self.canvas and h == self.tip:
                    a["fn"][i] += f
                    x += f*c.pos[0]
                    y += f*c.pos[1]
                    z += f*c.pos[2]
                    continue
                if h == self.skin:
                    g, h = h, g
                if g == self.skin:
                    if h in self.pad:
                        a["pad_N"][i, self.pad[h]] += f
                        continue
                    if h in self.supports:
                        a["base_N"][i] += f
                        continue
                a["forbidden"][i] = True
                label = "/".join(sorted(m.geom(b).name or m.body(m.geom_bodyid[b]).name
                                        for b in (g, h)))
                self.violations[label] = max(self.violations.get(label, 0.), float(f))
            fn = a["fn"][i]
            if fn > 0:
                pt = np.array([x, y, z])/fn
                a["contact_W"][i] = pt
                a["contact_O"][i] = (pt-d.xpos[self.work]) @ d.xmat[self.work].reshape(3, 3)
            self.fbar += .2*(fn-self.fbar)
            self.i += 1
            if trip_normal is not None and fn > trip_normal:
                break
        self.current = command.copy() if j+1 == SUB else self.current + ((j+1)*DT)*vel

    def finish(self):
        assert self.i == len(self.a["qpos"])
        if np.any(self.d.warning.number) or not np.isclose(self.d.time, self.i*DT):
            raise RuntimeError("MuJoCo warning or time reset")
        self.a.update(mark=self.a["fn"] >= F_MARK, final_qpos=self.d.qpos.copy(),
                      final_qvel=self.d.qvel.copy(), dt=DT, sub=SUB)
        return self.a


def replay(m, initial, actions):
    sim = Physics(m, initial, len(actions))
    for a in actions:
        sim.tick(a.astype(float))
    return sim.finish(), sim.violations


def hand_relative(data):
    """Measured T_HO with H = support hand; no nominal grip assumption."""
    wo, wh = data["T_WO"], data["T_WH"]
    p = wh[:, :, :3].transpose(0, 2, 1)
    return np.concatenate((p@wo[:, :, :3], p@(wo[:, :, 3:]-wh[:, :, 3:])), 2)


def slip(data, origin_index):
    ho = hand_relative(data)
    dx = np.linalg.norm(ho[:, :, 3]-ho[origin_index, :, 3], axis=1)*1000
    theta = np.einsum("nij,ij->n", ho[:, :, :3], ho[origin_index, :, :3])
    return dx, np.degrees(np.arccos(np.clip(.5*(theta-1), -1, 1)))
