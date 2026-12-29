"""Distances on measured scan triangles, plus control diagnostics at 500 Hz."""
import numpy as np
from scipy.spatial import cKDTree

from paths import dense, DRAW, TRAVEL, TIP_R, TOP
from robot import F_MARK, F_STAR, F_MAX, SPEED_LIMIT


def measure(probe, patch, strokes, r):
    # Sample the source strokes independently, before smoothing, with no pen-up bridges.
    target, weights, offsets = [], [], [0]
    for stroke in strokes:
        uv = dense(stroke, spacing=.00010)
        xyz, _ = probe.sample(np.c_[-uv[:,1], uv[:,0]])
        ds = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        weights.extend(.5*(np.r_[0.,ds]+np.r_[ds,0.]))
        target.extend(xyz)
        offsets.append(len(target))
    target, w = np.asarray(target), np.asarray(weights)
    i = np.flatnonzero(r["mark"])
    contact = r["contact_local"][i]
    ink, normals = probe.sample(contact[:,:2])
    points = dict(xyz_O=ink, normal_O=normals, uv=r["ink_uv"][i], physics_step=i)
    reference = dict(dense_xyz_O=target, dense_weights_m=w, dense_offsets=np.array(offsets))
    if len(ink):
        # One sample per occupied 0.2 mm cell to avoid counting dwell as spatial excess.
        cells = np.floor(ink/.0002).astype(int)
        _, keep = np.unique(cells, axis=0, return_index=True)
        e = cKDTree(target).query(ink[keep])[0]*1000
        excess = float(np.mean(e>.75))
        t2i = cKDTree(ink).query(target)[0]*1000
        p95 = float(np.percentile(np.abs(ink[:,2]-contact[:,2])*1000,95))
        max_z = float(np.max(np.abs(ink[:,2]-contact[:,2]))*1000)
    else:
        t2i, excess, p95, max_z = np.full(len(target),np.inf), None, None, None
    draw, travel = [np.repeat(r["phase"]==x, r["sub"]) for x in (DRAW, TRAVEL)]
    fn = r["fn"]
    f = fn[draw]
    gaps = np.flatnonzero(np.diff(np.r_[False, draw & ~r["mark"], False]))
    gap = (gaps[1::2]-gaps[::2]).max(initial=0)
    speed = abs(r["qvel"][:, :7])/SPEED_LIMIT
    # The sphere may leave the finite patch in free space. Verify it stays within
    # bounds whenever close enough to meet the tallest sampled part of the patch.
    tip = r["tip_center_world"] - TOP
    outside = (np.abs(tip[:,:2]).max(1) + TIP_R > patch.extent) & (tip[:,2] < patch.z.max()+TIP_R+.002)
    axis = -r["axis"][draw]
    summary = dict(duration_s=len(fn)*r["dt"], ink_steps=len(i),
        target_length_mm=float(w.sum()*1000),
        coverage_075=float(np.average(t2i<=.75,weights=w)),
        coverage_015=float(np.average(t2i<=.15,weights=w)),
        excess_075=excess, contact_to_skin_p95_mm=p95, contact_to_skin_max_mm=max_z,
        peak_force_N=float(fn.max()), overload_ms=float((fn>F_MAX).sum()*r["dt"]*1000),
        draw_in_band=float(np.mean((f>=F_MARK)&(f<=F_MAX))),
        draw_mae_N=float(np.abs(f-F_STAR).mean()), longest_gap_ms=float(gap*r["dt"]*1000),
        tilt_peak_deg=float(np.degrees(np.arccos(np.clip(axis[:,2].min(),-1,1)))),
        speed_ratio=float(speed.max()), travel_marks=int(r["mark"][travel].sum()),
        other_contacts=int(r["other_contact"].sum()), near_outside=int(outside.sum()))
    return summary, points, reference


def reasons(s, check):
    rules = {
        "mesh_field": check["p95_mm"] > .10 or check["max_mm"] > .30,
        "skin_offset": (s["contact_to_skin_p95_mm"] or 0) > .15 or (s["contact_to_skin_max_mm"] or 0) > .50,
        "force": s["peak_force_N"] > F_MAX,
        "speed": s["speed_ratio"] > 1.,
        "gap": s["draw_in_band"] < .98 or s["longest_gap_ms"] > 20.,
        "off_target": s["coverage_075"] < .95 or s["excess_075"] is None or s["excess_075"] > .05,
        "travel_mark": s["travel_marks"] > 0,
        "other_collision": s["other_contacts"] > 0,
        "left_patch": s["near_outside"] > 0,
    }
    return [reason for reason, failed in rules.items() if failed]
