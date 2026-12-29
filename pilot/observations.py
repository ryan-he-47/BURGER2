"""Read only current state and past ink for each policy frame. Units are SI."""
from contextlib import nullcontext
import json

import mujoco as mj
import numpy as np

from camera import View
from robot import model, servos

CAMERAS = ("front", "wrist")
WIDTH, HEIGHT = 320, 240


def calibration(m, d, name):
    """OpenCV camera-to-world transform: x right, y down, z forward."""
    cid = m.camera(name).id
    f = .5 * HEIGHT / np.tan(np.deg2rad(m.cam_fovy[cid]) * .5)
    K = np.array([[f, 0, (WIDTH-1)/2], [0, f, (HEIGHT-1)/2], [0, 0, 1.]])
    pose = np.eye(4)
    pose[:3, :3] = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1., -1., -1.])
    pose[:3, 3] = d.cam_xpos[cid]
    return K, pose


def replay_targets(run, actions, on_frame=None, *, surface=None):
    """Drive the physics from policy-rate actions. Logs are only comparison oracles.

    A distinct scratch state for the cameras avoids changing the solver warm start.
    Only contacts strictly before the frame timestamp can produce visible ink.
    """
    shape, case = str(run["shape"]), str(run["case"])
    m = model(surface if surface is not None else shape, case)
    d = mj.MjData(m)
    d.qpos[:] = run["qpos"][0]
    d.qvel[:] = run["qvel"][0]
    mj.mj_forward(m, d)
    sub = int(run["sub"])
    controls, states, forces = run["ctrl"], run["qpos"], run["fn"]
    if actions.shape != (len(controls)//sub, 7) or len(controls) % sub:
        raise ValueError("Action sequence must contain one 7-vector per control interval")
    if float(run["dt"]) != m.opt.timestep:
        raise ValueError("Incorrect simulation timestep")
    current = d.qpos[:7].copy()
    pair = {m.geom("tip").id, m.geom("canvas").id}
    wrench = np.zeros(6)
    threshold = json.loads(str(run["metadata_json"]))["threshold_N"]
    cal = {f"T_world_{name}": [] for name in CAMERAS}
    measured = np.zeros_like(forces)
    contacts = np.full_like(run["contact_world"], np.nan)
    generated = np.empty_like(controls)
    positions = np.empty_like(states)
    view = None
    if on_frame:
        if surface is None:
            view = View(run)
        else:
            from scan_camera import ScanView
            view = ScanView(run, surface, width=WIDTH, height=HEIGHT)
    if view:
        view.d = mj.MjData(m)
    ctx = mj.Renderer(m, width=WIDTH, height=HEIGHT, max_geom=len(forces)+100) if view else nullcontext()
    with ctx as renderer:
        for j, action in enumerate(actions):
            if view:
                view.d.qpos[:] = d.qpos
                view.d.qvel[:] = d.qvel
                mj.mj_forward(m, view.d)
                view.rot = view.d.xmat[view.nib].reshape(3, 3)
                view.axis = view.rot[:, 2]
                frame = {}
                for name in CAMERAS:
                    K, T = calibration(m, view.d, name)
                    cal[f"K_{name}"] = K
                    cal[f"T_world_{name}"].append(T)
                    frame[name] = view.camera_rgb(renderer, name, name == "front")
                on_frame(j, frame, d.qpos[:7].astype(np.float32), action.copy())
            target = np.asarray(action, float)
            for s, ctrl in enumerate(servos(m, d, current, target, sub)):
                i = j*sub + s
                positions[i], generated[i], d.ctrl[:] = d.qpos, ctrl, ctrl
                mj.mj_step(m, d)
                strongest = 0.
                for cid, contact in enumerate(d.contact):
                    if {contact.geom1, contact.geom2} == pair:
                        mj.mj_contactForce(m, d, cid, wrench)
                        if wrench[0] > strongest:
                            strongest = wrench[0]
                            contacts[i] = contact.pos
                        measured[i] += wrench[0]
                if view and measured[i] >= threshold:
                    view.deposit(contacts[i])
            current = target
    for label, actual, expected in (("ctrl", generated, controls), ("qpos", positions, states),
                                    ("fn", measured, forces), ("contacts", contacts, run["contact_world"]),
                                    ("final q", d.qpos, run["final_qpos"]),
                                    ("final v", d.qvel, run["final_qvel"])):
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8, equal_nan=True,
                                   err_msg=f"Policy command replay mismatch in {label}")
    np.testing.assert_array_equal(measured >= threshold, run["mark"])
    return {name: np.asarray(value) for name, value in cal.items()} if view else {}
