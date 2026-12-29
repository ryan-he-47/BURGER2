"""Wrap a real human stroke around a cylindrical region of the GSO scan."""
import argparse
import hashlib
from dataclasses import asdict, replace
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from rig import DEFAULTS, OUT, Patch, DT_CMD, DT, SUB, scene
from tasks import load_source, write_json, json_lines
from robot import model, F_MARK, F_MAX, F_STAR
from scan_rig import RayProbe
from paths import TOP, TRAVEL, DRAW, dense
from motion import run, ease
from quality import certify, poses, joint_checks

ROOT_BAND = OUT/"band"
RADIUS = .033
AXIS = np.array([0., -.00015, -.033])
BOUNDS = np.array([.065,.029])


class Band(Patch):
    """(u, v) = (nominal arclength about X, -X). Raycast the actual irregular skin."""
    def __init__(self):
        super().__init__("bottle")
        self.base = Patch("bottle")
        self.probe = RayProbe(model(self.base,"nominal"))

    def compile(self, root, work):
        # Use a duplicate collision-only copy of the scan convex hull for the tip.
        # The original skin remains a visual mesh plus the gripper collision hull.
        ET.SubElement(work, "geom", name="wrap", type="mesh", mesh="scan",
                      contype="0", conaffinity="2", group="5", rgba="0 0 0 0")
        m = super().compile(root,work)
        m.geom("canvas").conaffinity[0] = 0
        assert m.geom("wrap").conaffinity[0] == 2
        return m

    def points(self, uv):
        uv = np.asarray(uv,float)
        u,v = uv.T
        theta = u/RADIUS
        radial = np.c_[np.zeros_like(theta),np.sin(theta),np.cos(theta)]
        origin = AXIS + .09*radial
        origin[:,0] = -v
        probe = self.probe
        hits = np.empty(len(uv))
        normals = np.empty_like(radial)
        for i in range(len(uv)):
            hits[i] = mj.mj_rayMesh(probe.m,probe.d,probe.skin,TOP+origin[i],-radial[i],normals[i])
        if np.any(hits<0):
            raise ValueError("ray missed skin")
        normals[(normals*radial).sum(1)<0] *= -1
        return origin-hits[:,None]*radial, normals, radial

    def lift(self, uv):
        if np.any(abs(uv)>BOUNDS):
            raise ValueError("outside cylindrical band")
        xyz, _, direction = self.points(uv)
        # The radial axis is a smooth pen-direction prior. Audit against mesh normals separately.
        return xyz,direction

    @staticmethod
    def unwrap(xyz):
        d = xyz-AXIS
        return np.c_[RADIUS*np.arctan2(d[:,1],d[:,2]),-d[:,0]]


def trajectory(p, cat, width_mm):
    src = load_source(cat)
    # A band can legitimately exceed the 100 mm limit of the old square adapter.
    # Preserve aspect and order exactly. The band has its own axial and arc bounds.
    raw = [np.asarray(q, dtype=float) for q in src["xy"]]
    xy = np.concatenate(raw)
    if not np.isfinite(xy).all() or width_mm <= 0 or np.ptp(xy[:,0]) <= 0:
        raise ValueError("invalid wrap width or points")
    if src["y_down"]:
        xy[:,1] *= -1
    uv = (xy-.5*(xy.max(0)+xy.min(0))) * ((width_mm/1000)/np.ptp(xy[:,0]))
    xyz, n = p.lift(uv)
    tgt = dict(uv=uv, offsets=np.cumsum([0,*map(len,raw)]), xyz_O=xyz, normal_O=n,
               radius_m=RADIUS, span_m=width_mm/1000, frame="bottle_arc_v1")
    paths = np.split(tgt["uv"],tgt["offsets"][1:-1])
    return src,tgt,paths


def coordination(prog, mode):
    # Use identical timing for all modes, including a longer inter-stroke transfer.
    if mode != "between":
        last_air = (prog["phase"] == TRAVEL) & (np.roll(prog["phase"],-1) != TRAVEL)
        reps = np.ones(len(last_air),int)
        reps[last_air & (prog["stroke"]>0)] += 28
        prog = {k:np.repeat(v,reps,axis=0) for k,v in prog.items()}
    u = prog["uv"][:,0]
    theta = u/RADIUS
    if mode=="hold":
        angle = np.zeros(len(u))
    elif mode=="between":
        # Minimum possible worst absolute roll residual for each connected stroke.
        angle = np.zeros(len(u))
        prev = 0.
        for stroke in np.unique(prog["stroke"]):
            take = prog["stroke"]==stroke
            pen = take & (prog["phase"]!=TRAVEL)
            air = take & ~pen
            mid = (theta[pen].max()+theta[pen].min())*.5
            angle[pen] = mid
            angle[air] = prev + (mid-prev)*ease(np.arange(air.sum())/max(1,air.sum()))
            prev = mid
    elif mode=="track":
        angle = gaussian_filter1d(theta, .31/DT_CMD, mode="nearest")
        angle *= ease(np.clip(np.arange(len(u))*DT_CMD/.9, 0., 1.))
    else:
        raise ValueError(mode)
    return prog, np.clip(angle, -1.54, 1.54)


def assess(cfg, m, p, plan, data, other, strokes):
    wo = data["T_WO"]
    axis = np.einsum("nji,nj->ni",wo[:,:,:3],data["axis_W"])
    contact = data["contact_O"][data["mark"]]
    xy = p.unwrap(contact)
    actual, n, _ = p.points(xy)
    loc = np.flatnonzero(data["mark"])
    ink = dict(xyz_O=actual, normal_O=n, uv=xy, physics_step=loc)
    ref, weights, offsets = [],[],[0]
    for stroke in strokes:
        raw = dense(stroke, spacing=.00010)
        pts,_,_ = p.points(raw)
        ds = np.linalg.norm(np.diff(pts,axis=0),axis=1)
        weights.extend(.5*(np.r_[ds,0]+np.r_[0,ds]))
        ref.extend(pts)
        offsets.append(len(ref))
    ref,weights = np.array(ref),np.array(weights)
    reference = dict(dense_xyz_O=ref,dense_offsets=np.array(offsets),dense_weights_m=weights)
    f = data["fn"]
    draw = np.repeat(plan["phase"]==DRAW,SUB)
    travel = np.repeat(plan["phase"]==TRAVEL,SUB)
    gap = np.flatnonzero(np.diff(np.r_[False,draw&~data["mark"],False]))
    target = np.vstack(strokes)
    layout = dict(clean_layout=False)
    cover = excess = 0.
    if len(actual):
        offset = np.linalg.norm(actual-contact,axis=1)*1000
        dc = 500*np.linalg.norm((xy.max(0)+xy.min(0))-(target.max(0)+target.min(0)))
        dw = abs(np.ptp(xy[:,0])-np.ptp(target[:,0]))*1000
        layout = dict(center_error_mm=float(dc), span_error_mm=float(dw),
                      clean_layout=bool(dc<=.75 and dw<=.75 and (abs(xy)<=BOUNDS).all()))
        coverage = cKDTree(actual).query(ref)[0]
        cover = np.average(coverage<=.00075,weights=weights)
        _,keep = np.unique(np.floor(actual/.0002).astype(int),axis=0,return_index=True)
        excess = (cKDTree(ref).query(actual[keep])[0]>.00075).mean()
        mesh_axis = np.degrees(np.arccos(np.clip(np.sum(-axis[loc]*n,axis=1),-1,1)))
    else:
        offset = mesh_axis = np.array([999.])
    s = dict(coverage_075=float(cover), excess_075=float(excess),layout=layout,
             duration_s=float(len(f)*DT),draw_in_band=float(((f[draw]>=F_MARK)&(f[draw]<=F_MAX)).mean()),
             longest_gap_ms=float((gap[1::2]-gap[::2]).max(initial=0)*DT*1000),
             draw_mae_N=float(np.abs(f[draw]-F_STAR).mean()),peak_force_N=float(f.max()),
             travel_marks=int(data["mark"][travel].sum()),ink_steps=len(loc),
             target_length_mm=float(weights.sum()*1000),
             command_arc_deg=float(np.degrees(np.ptp(target[:,0])/RADIUS)),
             axis_world_peak_deg=float(np.degrees(np.arccos(np.clip(-data["axis_W"][draw,2],-1,1))).max()),
             mesh_axis_error_p95_deg=float(np.percentile(mesh_axis,95)),
             contact_to_skin_p95_mm=float(np.percentile(offset,95)),
             contact_to_skin_max_mm=float(offset.max()))
    tests = {"off_target":cover<.95 or excess>.05, "travel_mark":s["travel_marks"]>0,
             "gap":s["longest_gap_ms"]>20 or s["draw_in_band"]<.98,
             "force":s["peak_force_N"]>F_MAX, "other_collision":bool(other),
             "skin_offset":s["contact_to_skin_p95_mm"]>.15 or s["contact_to_skin_max_mm"]>.50}
    return joint_checks(m,cfg,plan,data,other,wo,axis,s,ink,reference,[k for k,v in tests.items() if v])


def test(cfg, p, m, mode, width, speed, cat="fish", root=ROOT_BAND):
    src,tgt,strokes = trajectory(p,cat,width)
    eid = f"band_{cat}_{width:g}_{mode}_{speed:g}"
    folder = root/"episodes"/eid
    folder.mkdir(exist_ok=True,parents=True)
    files = {}
    entry = dict(id=eid, asset=cfg.asset, category=cat, frame="bottle_arc_v1", source_id=src["key_id"],
                 cfg=asdict(cfg), mode=mode, width_mm=width,speed=speed,accepted=False,files=files)
    try:
        plan, a, other = run(cfg,p,m,strokes,speed=speed,mode=mode,coordinator=coordination)
        summary,ink,dense_ref = assess(cfg,m,p,plan,a,other,strokes)
        entry.update(metrics=summary, failed=summary["failed"], accepted=not summary["failed"])
        proof = certify(m,plan,a,other)
        entry.update(replay=proof)
        sets = dict(plan=plan, poses=poses(cfg,p,plan,a), ink=ink, target=tgt, reference=dense_ref,
                    dynamics={k:v for k,v in a.items() if k not in ("T_WO","T_WH")})
        for name, ar in sets.items():
            path=folder/(name+".npz")
            np.savez_compressed(path,**ar)
            files[name]=path.relative_to(root).as_posix()
        print(eid, summary["failed"], [round(summary[k],3) for k in (
            "coverage_075","excess_075","draw_in_band","contact_to_skin_p95_mm","contact_to_skin_max_mm",
            "peak_shift_mm","peak_slip_deg","peak_force_N","arm_speed_ratio","ink_roll_deg")],
              summary["contacts"],summary["layout"],flush=True)
    except ValueError as exc:
        entry.update(accepted=False, failed=["execution"],error=str(exc))
        print(eid, "failure",exc,flush=True)
    write_json(folder/"entry.json",entry)
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths",nargs="+",type=float,default=[90])
    parser.add_argument("--speed",type=float,default=.52)
    parser.add_argument("--modes",nargs="+",default=["track","hold","between"])
    parser.add_argument("--out",type=type(ROOT_BAND),default=ROOT_BAND)
    opt=parser.parse_args()
    p=Band()
    cfg=DEFAULTS["bottle"]
    m=scene(cfg,p)
    for width in opt.widths:
        for mode in opt.modes:
            test(cfg,p,m,mode,width,opt.speed,root=opt.out)
