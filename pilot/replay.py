"""Replay saved actuator commands and check that they reproduce a MuJoCo run."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from paths import R, TIP_R
from robot import model


def execute(m, data):
    """Yield live MuJoCo data and pre-integration contact readings for each step."""
    if m.opt.timestep != float(data["dt"]):
        raise ValueError("Physics timestep differs from the recording")
    d = mj.MjData(m)
    d.qpos[:] = data["qpos"][0]
    d.qvel[:] = data["qvel"][0]
    mj.mj_forward(m, d)
    pair = {m.geom("tip").id, m.geom("canvas").id}
    wrench = np.zeros(6)
    for i, command in enumerate(data["ctrl"]):
        previous = d.qpos.copy()
        d.ctrl[:] = command
        mj.mj_step(m, d)
        force, strongest, point = 0., 0., np.nan
        for j in range(d.ncon):
            c = d.contact[j]
            if {c.geom1, c.geom2} == pair:
                mj.mj_contactForce(m, d, j, wrench)
                if wrench[0] > strongest:
                    strongest = wrench[0]
                    point = c.pos.copy()
                force += wrench[0]
        yield i, d, previous, force, point


def clearance_test(data):
    """Play the identical stored commands with the cylinder lowered by 6 mm."""
    m = model("cylinder", "lower6")
    cid = m.geom("canvas").id
    bid = m.body("nib").id
    tips, forces = [], []
    for _, d, _, force, _ in execute(m, data):
        tips.append(d.xpos[bid].copy())
        forces.append(force)
    tip = np.array(tips)
    center = d.geom_xpos[cid]
    gap = np.linalg.norm((tip - center)[:, 1:], axis=1) - R - TIP_R
    threshold = json.loads(str(data["metadata_json"]))["threshold_N"]
    result = dict(key_id=json.loads(str(data["metadata_json"]))["key_id"],
                  support_offset_z_m=float(center[2] + R - data["surface_origin"][2]),
                  steps=len(forces), threshold_N=threshold,
                  nominal_mark_steps=int(data["mark"].sum()),
                  lowered_mark_steps=int(np.count_nonzero(np.asarray(forces) >= threshold)),
                  lowered_min_clearance_mm=round(float(gap.min()*1000), 4),
                  lowered_tip_y_span_mm=round(float(np.ptp(tip[:, 1])*1000), 4),
                  lowered_max_force_N=float(max(forces)))
    if result["nominal_mark_steps"] == 0 or gap.min() <= 0 or max(forces) > 0:
        raise ValueError(f"Expected contact only at nominal height. Observed {result}")
    return result


def check(file, clearance=False):
    with np.load(file, allow_pickle=False) as data:
        m = model(str(data["shape"]), str(data["case"]))
        bid = m.body("nib").id
        qpos = np.empty_like(data["qpos"])
        tip = np.empty_like(data["tip_center_world"])
        axis = np.empty_like(data["axis"])
        contact = np.full_like(data["contact_world"], np.nan)
        force = np.zeros_like(data["fn"])
        for i, d, previous, value, point in execute(m, data):
            qpos[i], force[i], contact[i] = previous, value, point
            tip[i] = d.xpos[bid]
            axis[i] = d.xmat[bid].reshape(3, 3)[:, 2]

        for name, values in (("qpos", qpos), ("tip_center_world", tip), ("axis", axis),
                             ("fn", force), ("contact_world", contact)):
            np.testing.assert_allclose(values, data[name], rtol=1e-8, atol=1e-9,
                                       equal_nan=True, err_msg=name)
        print(f"{file.name}: {len(force)} physics steps reproduced from controls")
        if clearance and str(data["shape"]) == "cylinder" and str(data["case"]) == "nominal":
            report = clearance_test(data)
            file.with_name("clearance.json").write_text(json.dumps(report, indent=2)+"\n",
                                                        encoding="utf-8")
            print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--clearance", action="store_true",
                        help="Also replay nominal cylinder commands over a lowered cylinder")
    args = parser.parse_args()
    for file in args.files:
        check(file, args.clearance)
