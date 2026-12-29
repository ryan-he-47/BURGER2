"""Acceptance tests in the object frame, and an independent physics replay."""
import hashlib
import numpy as np
from rig import ARM, DT, SUB, ELEVATION, Rot
from physics import slip, hand_relative, replay
from robot import SPEED_LIMIT
from paths import TOP, DRAW, TRAVEL
from scan_metrics import measure, reasons
from build import score


def sha_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def certify(m, plan, a, other):
    """No surface path, future object pose or teacher code enters this replay."""
    again, collisions = replay(m, a["qpos"][0], plan["action"])
    if other != collisions:
        raise AssertionError("contact list mismatch")
    for key, value in a.items():
        if not np.array_equal(value, again[key], equal_nan=True):
            raise AssertionError(f"physics replay mismatch: {key}")
    return {"verified": True, "action_sha256": sha_array(plan["action"]),
            "qpos_sha256": sha_array(a["qpos"]), "force_sha256": sha_array(a["fn"])}


def hom(mat):
    out = np.broadcast_to(np.eye(4), (len(mat), 4, 4)).copy()
    out[:, :3] = mat
    return out


def poses(cfg, p, plan, data):
    n = len(plan["action"])
    height, angle = plan["wrist"][:, 1:3].T
    r = Rot.from_euler("x", angle[:, None]+np.deg2rad(cfg.roll_deg)).as_matrix()
    origin = cfg.origin(p) + cfg.grip_center - r @ cfg.grip_center
    origin[:, 2] += height
    local = np.eye(4)
    local[:3, :3] = p.R
    local[:3, 3] = -p.R @ p.center
    return dict(T_WO=hom(data["T_WO"]), T_WH=hom(data["T_WH"]), T_HO=hom(hand_relative(data)),
                T_O_native=local, physics_time_s=np.arange(n*SUB)*DT,
                T_WO_nominal=hom(np.concatenate([r, origin[:, :, None]], 2)),
                command_time_s=np.arange(n)*SUB*DT)


def metrics(m, cfg, p, probe, field, strokes, spec, plan, data, other):
    wo = data["T_WO"]
    rw = wo[:, :, :3].transpose(0, 2, 1)
    axis = np.einsum("nij,nj->ni", rw, data["axis_W"])
    tip = np.einsum("nij,nj->ni", rw, data["tip_W"]-wo[:, :, 3])
    measured = p.unwrap(data["contact_O"])
    # Transform EACH sample back to a stationary copy of the same mesh for v0.2's ray tests.
    legacy = dict(phase=plan["phase"], contact_local=data["contact_O"], ink_uv=measured,
                  tip_center_world=TOP+tip, axis=axis, other_contact=data["forbidden"],
                  **{k: data[k] for k in ("qvel", "fn", "mark", "dt", "sub")})
    s, ink, dense = measure(probe, p, strokes, legacy)
    s["layout"] = layout = score(measured[data["mark"]], p, spec)
    return joint_checks(m, cfg, plan, data, other, wo, axis, s, ink, dense, reasons(s, field))


def joint_checks(m, cfg, plan, data, other, wo, axis, s, ink, dense, geometry_failures):
    layout = s["layout"]
    s["contacts"] = other
    stage = np.repeat(plan["stage"], SUB)
    active = stage == "write"
    draw = np.repeat(plan["phase"] == DRAW, SUB)
    clamp = np.flatnonzero(stage == "clamp")[-1]
    until_release = (np.arange(len(wo)) >= clamp) & (np.arange(len(wo)) < np.flatnonzero(stage == "open")[0])
    airborne = np.isin(stage, ["hold","write","withdraw","unwind","present","restore"])
    end = stage == "restored"
    dx, ang = slip(data, clamp)
    pos = wo[:, :, 3]
    roll = np.degrees(np.unwrap(np.arctan2(wo[:, 2, 1], wo[:, 2, 2])))
    zero = data["qpos"][0]
    normal_ref = np.repeat(plan["normal"], SUB, axis=0)[draw]
    normal_error = np.arccos(np.clip((-axis[draw]*normal_ref).sum(1), -1, 1))
    travel = np.repeat(plan["phase"] == TRAVEL, SUB)
    speed = np.abs(data["qvel"][:, ARM])/np.tile(SPEED_LIMIT, 2)
    joints = data["qpos"][:, ARM]
    bound = m.jnt_range[ARM]
    com = pos - cfg.radius_m*wo[:, :, 2]
    s.update(init_sha256=sha_array(zero), frames=len(plan["action"]), ink_roll_deg=float(np.ptp(roll[draw])),
             roll_during_draw_deg=float(abs(np.diff(roll))[draw[:-1] & draw[1:]].sum()),
             roll_during_transfer_deg=float(abs(np.diff(roll))[travel[:-1] & travel[1:]].sum()),
             normal_error_p95_deg=float(np.degrees(np.percentile(normal_error, 95))),
             minimum_com_lift_mm=float(1000*(com[airborne, 2].min()-com[0, 2])),
             on_stand_in_air=bool((data["base_N"][airborne] > .01).any()),
             minimum_pad_N=float(data["pad_N"][until_release].min()),
             peak_pad_N=float(data["pad_N"].max()),
             peak_shift_mm=float(dx[until_release].max()), peak_slip_deg=float(ang[until_release].max()),
             carry_shift_mm=float(dx[airborne].max()), carry_slip_deg=float(ang[airborne].max()),
             return_com_error_mm=float(1e3*np.linalg.norm(com[-1]-com[0])),
             stand_end_N=float(data["base_N"][end].mean()),
             release_ok=bool((data["pad_N"][end] < .01).all() and
                             (data["qpos"][end, 15:17] > .039).all() and
                             data["base_N"][end].mean() > .4*9.81*cfg.mass_kg),
             drift_after_return_mm=float(1000*np.linalg.norm(com[end]-com[-1], axis=1).max()),
             arm_speed_ratio=float(speed.max()), min_joint_margin_rad=float(np.minimum(
                 joints-bound[:, 0], bound[:, 1]-joints).min()),
             ctrl_clipped_steps=int(data["clipped"].sum()),
             offstage_marks=int((data["mark"] & ~active).sum()),
             pad_free_at_start=bool((data["pad_N"][0] == 0).all()))
    additional = {
        "layout": not layout["clean_layout"],
        "pickup": not s["pad_free_at_start"] or s["minimum_com_lift_mm"] < 85 or s["on_stand_in_air"],
        "lost_grip": s["minimum_pad_N"] < 1,
        "grip_load": s["peak_pad_N"] > 25,
        "slip": s["peak_shift_mm"] > 3 or s["peak_slip_deg"] > 4,
        "release": not s["release_ok"] or s["return_com_error_mm"] > 8 or s["drift_after_return_mm"] > 2,
        "arm_limits": s["arm_speed_ratio"] > 1 or s["min_joint_margin_rad"] < 0 or s["ctrl_clipped_steps"] > 0,
        "stray_ink": s["offstage_marks"] > 0,
        "axis": s["normal_error_p95_deg"] > 8,
    }
    s["failed"] = geometry_failures + [k for k, v in additional.items() if v]
    return s, ink, dense
