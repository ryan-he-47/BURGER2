"""Task-space teacher. Nominal left grasp path, observed object feedback on the pen."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
import mujoco as mj
from rig import (Solver, ARM, SUPPORT_ARM, PARK, DOWN, ELEVATION, SUB, DT_CMD, DEFAULTS,
                 Patch, grip_pose, scene, Rot)
from paths import program, PHASES, DRAW, LIFT, SETTLE, TRAVEL, AIR, TIP_R, PRELOAD
from physics import Physics, OPEN, slip
from robot import F_STAR, SPEED_LIMIT

BACK = .085
GRAB = ('rest', 'reach', 'close', 'clamp', 'raise', 'hold')
RETURN = ('lower', 'land', 'open', 'retreat', 'restored')


def ease(t):
    return t*t*(3-2*t)


def ramp(seconds):
    return ease(np.arange(round(seconds/DT_CMD))/round(seconds/DT_CMD))


def grip_schedule(cfg, turn, *, present=False, wide=False):
    """Precompute wrist poses and left jaw goals at the start of each interval."""
    phases, rows = [], []
    # Begin and end with the same wrist pose for every grasp on the same scan.
    reference = DEFAULTS.get(cfg.asset,cfg)
    back = BACK + (reference.grip_x - cfg.grip_x)
    state = np.array([back, 0., 0., OPEN])

    def move(tag, seconds, **changes):
        nonlocal state
        goal = state.copy()
        for name, v in changes.items():
            goal[("back", "height", "angle", "finger").index(name)] = v
        s = ramp(seconds)[:, None]
        rows.append(state + s*(goal-state))
        phases.extend([tag]*len(s))
        state = goal

    move("rest", .25)
    move("reach", 1., back=0.)
    move("close", .55, finger=cfg.closing)
    move("clamp", .30)
    move("raise", 1.15, height=ELEVATION)
    initial_roll = -np.deg2rad(cfg.roll_deg) if present else 0.
    if cfg.roll_deg:
        move("present", 2., angle=initial_roll)
    move("hold", .35)
    start = len(phases)
    if len(turn):
        for angle in turn:
            state[2] = initial_roll + angle
            rows.append(state.copy()[None])
        phases += ["write"]*len(turn)
    end = len(phases)
    if wide:
        # First clear a wraparound surface, then restore the pickup orientation.
        move("withdraw", 1.5)
        move("unwind", 2.4, angle=initial_roll)
    else:
        move("unwind", .95, angle=initial_roll)
    if cfg.roll_deg:
        move("restore", 2., angle=0.)
    move("lower", 1.25, height=.0015)
    move("land", .25)
    move("open", .6, finger=OPEN)
    move("retreat", 1.0, back=back)
    move("restored", .45)
    return np.vstack(rows), np.array(phases), start, end


def wrist_curve(prog, mode):
    """Rotate the local normal towards world up about the long axis, with bounded slew."""
    normals = prog["normal"]
    target = np.arctan2(normals[:, 1], normals[:, 2])
    if mode in ("hold", "present"):
        return np.zeros(len(target))
    if mode == "between":
        anchors, values = [0], [0.]
        for s in np.unique(prog["stroke"]):
            k = np.flatnonzero((prog["stroke"] == s) & (prog["phase"] != TRAVEL))
            value = np.mean(target[k])
            anchors.extend([k[0], k[-1]])
            values.extend([value, value])
        i = np.searchsorted(anchors, np.arange(len(target)), side="right").clip(1,len(anchors)-1)
        t = (np.arange(len(target))-np.array(anchors)[i-1])/np.diff(anchors)[i-1]
        return np.array(values)[i-1]+ease(t)*np.diff(values)[i-1]
    if mode not in ("track", "frozen_pen"):
        raise ValueError(mode)
    curve = gaussian_filter1d(target, .42/DT_CMD, mode="nearest")
    curve *= ease(np.clip(np.arange(len(target))*DT_CMD/1.4, 0., 1.))
    return np.clip(curve, -.39, .39)


def schedule(cfg, p, strokes=None, *, speed=.52, mode="track", coordinator=None):
    if strokes is not None:
        prog = program(strokes, p, period=DT_CMD*speed, common_start=True)
        if mode == "between":
            # Allow the lifted pen and both wrists to settle between two strokes.
            ids = np.arange(len(prog["phase"]))
            last_air = (prog["phase"] == TRAVEL) & (np.roll(prog["phase"], -1) != TRAVEL)
            reps = np.ones(len(ids), int)
            reps[last_air & (prog["stroke"] > 0)] += 28
            prog = {k: np.repeat(v, reps, axis=0) for k, v in prog.items()}
        if coordinator is None:
            turn = wrist_curve(prog, mode)
        else:
            prog, turn = coordinator(prog, mode)
    else:
        turn = np.deg2rad(15)*np.sin(np.linspace(0., 2*np.pi, 120))**3
    schedule, stages, a, b = grip_schedule(cfg, turn, present=mode!="hold", wide=coordinator is not None)
    n = len(stages)
    plan = dict(stage=stages, wrist=schedule, phase=np.full(n, -1),
                stroke=np.full(n, -1), ref=np.full((n, 3), np.nan),
                normal=np.full((n, 3), np.nan), height=np.full(n, np.nan),
                uv=np.full((n, 2), np.nan), phase_names=np.array(PHASES))
    if strokes is not None:
        for k, v in prog.items():
            plan[k][a:b] = v
    return plan, a, b


def run(cfg, p, m, strokes=None, *, speed=.52, mode="track", early_stop=True, coordinator=None):
    plan, a, b = schedule(cfg, p, strokes, speed=speed, mode=mode, coordinator=coordinator)
    ik = Solver(m)
    ik.solve(PARK, DOWN)
    origin = cfg.origin(p)
    grip = []
    pose = []
    for back, height, roll, finger in plan["wrist"]:
        if back == plan["wrist"][0,0] and cfg.asset in DEFAULTS:
            target = grip_pose(DEFAULTS[cfg.asset],origin,height=height,angle=roll,back=BACK)
        else:
            target = grip_pose(cfg,origin,height=height,angle=roll,back=back)
        pose.append(target)
        grip.append(ik.solve(*pose[-1], support=True))
    ik.d.qpos[SUPPORT_ARM] = grip[0]
    ik.d.qpos[15:17] = OPEN
    n = len(grip)
    sim = Physics(m, ik.d.qpos.copy(), n)
    depth = 0.
    parked = ik.d.qpos[:7].copy()
    q = parked
    plan.update(action=np.empty((n, 15), np.float32), correction=np.zeros(n),
                pen_goal_W=np.empty((n, 3)), pen_axis_W=np.empty((n, 3)))
    fixed = None
    for j, stage in enumerate(plan["stage"]):
        k = min(j+1, n-1)
        goal, axis = PARK, DOWN
        if j == a-1:
            fixed = sim.pose()
            com_z = fixed[0][2]-cfg.radius_m*fixed[1][2,2]
            if early_stop and com_z-(origin[2]-cfg.radius_m) < ELEVATION-.02:
                raise ValueError("pickup failed")
        if strokes is not None:
            if a <= k < b:
                ph = plan["phase"][j]
                if ph in (SETTLE, DRAW):
                    depth = np.clip(depth+DT_CMD*np.clip(.009*(F_STAR-sim.fbar), -.012, .012),
                                    -.0035, .0035)
                elif ph != LIFT:
                    depth = 0.
                if mode == "frozen_pen":
                    center, rot = fixed
                else:
                    # Predict only the commanded incremental support motion, remeasure every tick.
                    center, rot = sim.pose()
                    inc = pose[k][1] @ pose[j][1].T
                    center, rot = pose[k][0] + inc@(center-pose[j][0]), inc@rot
                h = plan["height"][k]
                normal = rot @ plan["normal"][k]
                delta = depth*np.clip((AIR-h)/(AIR+PRELOAD), 0., 1.)
                goal = center + rot@plan["ref"][k] + (TIP_R+h-delta)*normal
                axis = -normal
                plan["correction"][j] = delta
                # Blend from a common park into the initial, lifted approach.
                if k < a+26:
                    f = ease((k-a+1)/27.)
                    goal = (1-f)*PARK+f*goal
                    axis = (1-f)*DOWN+f*axis
                    axis /= np.linalg.norm(axis)
                last = (goal, axis)
                com_z = center[2]-cfg.radius_m*rot[2,2]
                if early_stop and com_z < origin[2]-cfg.radius_m+ELEVATION-.03:
                    raise ValueError(f"lost object at {j}")
            elif b <= k < b+27:
                f = ease((k-b+1)/27.)
                goal = (1-f)*last[0]+f*PARK
                axis = (1-f)*last[1]+f*DOWN
                axis /= np.linalg.norm(axis)
            if a <= k < b+27:
                q = ik.solve(goal, axis)
        plan["pen_goal_W"][j], plan["pen_axis_W"][j] = goal, axis
        plan["action"][j] = np.r_[q, grip[k], plan["wrist"][k, 3]]
        sim.tick(plan["action"][j].astype(float))
    return plan, sim.finish(), sim.violations


def brief(cfg, plan, data, violations):
    wr = np.repeat(plan["stage"] == "write", SUB)
    i = np.flatnonzero(wr)[0]
    dx, ang = slip(data, i)
    z = data["T_WO"][:, 2, 3]
    speeds = abs(data["qvel"][:, ARM])/np.tile(SPEED_LIMIT, 2)
    print(cfg.asset, "z rel mm", np.round(1000*(np.array([z[i], z[wr].min(), z[-1]])-z[0]), 3),
          "drift", round(dx[wr].max(), 3), round(ang[wr].max(), 3),
          "pad", data["pad_N"][wr].min(0).round(2), data["pad_N"].max(0).round(1),
          "vmax%", round(np.max(speeds)*100), "clip", data["clipped"].sum(),
          "fn", round(data["fn"].max(), 2), "other", violations)


if __name__ == "__main__":
    for cfg in DEFAULTS.values():
        p = Patch(cfg.asset)
        m = scene(cfg, p)
        plan, data, other = run(cfg, p, m, early_stop=False)
        brief(cfg, plan, data, other)
        for phase in (*GRAB, "write", *RETURN):
            i = np.flatnonzero(plan["stage"] == phase)[-1]*SUB+SUB-1
            print(phase, (data["T_WO"][i, :, 3]*1000).round(2),
                  (data["qpos"][i, 15:17]*1e3).round(2), data["pad_N"][i].round(1),
                  round(data["base_N"][i], 2))
