"""Offline trajectory-tracking diagnostics for fixed plane/cylinder runs.

Evaluates a rollout against its reference DRAW path in unwrapped (u, v) coordinates,
where Euclidean distance matches surface geodesic distance on plane/cylinder patches.
Continuous tracking diagnostics only: no semantic/composite scores and no file I/O.
Force band: [F_MARK=0.15, F_MAX=1.60] N (F_STAR=0.85 N) over DRAW steps. Target
subdivision: 0.1 mm equal arc-length per DRAW stroke (tail kept); ink dedup: 0.2 mm grid.
"""
import math
import numpy as np
from scipy.spatial import cKDTree

F_MARK, F_STAR, F_MAX = 0.15, 0.85, 1.60
DRAW_ID, TRAVEL_ID = 2, 4
TARGET_STEP_M, INK_CELL_M = 1e-4, 2e-4  # 0.1 mm target step; 0.2 mm ink grid cell


def _num(x):
    v = float(x)
    return v if math.isfinite(v) else None


def _phase_id(run, name, default):
    if "phase_names" not in run:
        return default
    names = [str(x) for x in np.asarray(run["phase_names"]).ravel()]
    return names.index(name) if name in names else default


def _target_samples(uv, phase, stroke, draw_id):
    """Subdivide each contiguous DRAW stroke in (u, v) with stroke tail preserved."""
    n = len(phase)
    if n == 0:
        return np.empty((0, 2)), np.empty(0)
    is_draw = phase == draw_id
    starts = np.flatnonzero(is_draw & np.r_[True, ~is_draw[:-1] | (stroke[1:] != stroke[:-1])])
    ends = np.flatnonzero(is_draw & np.r_[~is_draw[1:] | (stroke[:-1] != stroke[1:]), True]) + 1
    pts_list, w_list = [], []
    for s0, s1 in zip(starts, ends):
        end = s1 + 1 if s1 < n and stroke[s1] == stroke[s1 - 1] else s1
        poly = uv[s0:end]
        if not np.isfinite(poly).all():
            raise ValueError("Invalid reference point inside a stroke")
        if len(poly) == 0:
            continue
        seg = np.hypot(*np.diff(poly, axis=0).T) if len(poly) > 1 else np.empty(0)
        arc = np.r_[0.0, np.cumsum(seg)]
        length = float(arc[-1])
        if length <= 1e-12:
            pts_list.append(poly[:1])
            w_list.append(np.zeros(1))
            continue
        keep = np.r_[True, seg > 1e-12]
        k = max(1, int(math.ceil(length / TARGET_STEP_M)))
        ds, grid = length / k, np.linspace(0.0, length, k + 1)
        pts = np.column_stack((np.interp(grid, arc[keep], poly[keep, 0]), np.interp(grid, arc[keep], poly[keep, 1])))
        w = np.full(k + 1, ds)
        w[0] = w[-1] = 0.5 * ds
        pts_list.append(pts)
        w_list.append(w)
    return (np.vstack(pts_list), np.concatenate(w_list)) if pts_list else (np.empty((0, 2)), np.empty(0))


def _dedup_ink(raw_ink):
    """Deduplicate valid ink points by 0.2 mm grid centroids to prevent dwell inflation."""
    if len(raw_ink) == 0:
        return np.empty((0, 2))
    cells = np.floor(raw_ink / INK_CELL_M).astype(np.int64)
    _, inv, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    return np.column_stack((np.bincount(inv, raw_ink[:, 0]) / counts, np.bincount(inv, raw_ink[:, 1]) / counts))


def _wquantile(values, weights, q):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    return float(np.interp(q, (np.cumsum(w) - 0.5 * w) / w.sum(), v))


def evaluate(run, tolerance_mm=0.75):
    """Evaluate a rollout dict or np.load(..., allow_pickle=False) record.

    Returns a flat dict of Python int/float/None scalars for json.dumps(allow_nan=False).
    Units: mm, ms, N, deg, and ratios in [0, 1]. Denominators: target_coverage_ratio over
    target DRAW arc length (None if 0); excess_ink_ratio over deduplicated ink cells
    (None if no ink, 1.0 if ink without target); draw_force_in_band_ratio over DRAW steps
    for fn in [0.15, 1.60] N; travel_mark_ratio over TRAVEL steps (None if 0).
    """
    tol_mm = float(tolerance_mm)
    if "shape" in run and str(run["shape"]) not in {"plane", "cylinder"}:
        raise ValueError("UV distances are valid only on the plate and local cylinder patch")
    if not math.isfinite(tol_mm) or tol_mm < 0.0:
        raise ValueError("tolerance_mm must be finite and non-negative")
    dt = float(np.asarray(run["dt"]).item()) if "dt" in run else 0.002
    sub = int(np.asarray(run["sub"]).item()) if "sub" in run else 5
    if sub <= 0 or not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt and sub must be positive")
    phase, stroke = np.asarray(run["phase"], dtype=int).ravel(), np.asarray(run["stroke"], dtype=int).ravel()
    uv, normal = np.asarray(run["uv"], dtype=float).reshape(-1, 2), np.asarray(run["normal"], dtype=float).reshape(-1, 3)
    fn, mark = np.asarray(run["fn"], dtype=float).ravel(), np.asarray(run["mark"], dtype=bool).ravel()
    ink_uv, axis = np.asarray(run["ink_uv"], dtype=float).reshape(-1, 2), np.asarray(run["axis"], dtype=float).reshape(-1, 3)
    other = np.asarray(run["other_contact"], dtype=bool).ravel()
    if len(phase) * sub != len(fn) or not (len(stroke) == len(uv) == len(normal) == len(phase)):
        raise ValueError("inconsistent control array lengths")
    if not (len(mark) == len(ink_uv) == len(axis) == len(other) == len(fn)):
        raise ValueError("inconsistent simulation array lengths")

    tol_m = tol_mm * 1e-3
    draw_id, travel_id = _phase_id(run, "draw", DRAW_ID), _phase_id(run, "travel", TRAVEL_ID)
    draw, travel = np.repeat(phase == draw_id, sub), np.repeat(phase == travel_id, sub)
    draw_steps, travel_steps = int(draw.sum()), int(travel.sum())
    tgt_pts, tgt_w = _target_samples(uv, phase, stroke, draw_id)
    tgt_len_m = float(tgt_w.sum())
    if not np.isfinite(fn).all() or not np.isfinite(ink_uv[mark]).all():
        raise ValueError("Non-finite force or deposited ink location")
    raw_ink = ink_uv[mark]
    ink_pts = _dedup_ink(raw_ink)

    cov = t2i_50 = t2i_95 = t2i_max = None
    if tgt_len_m > 0.0:
        if len(raw_ink):
            d_t2i, _ = cKDTree(raw_ink).query(tgt_pts)
            pos = tgt_w > 0.0
            cov = _num(min(1.0, tgt_w[d_t2i <= tol_m].sum() / tgt_len_m))
            t2i_50, t2i_95 = _num(_wquantile(d_t2i[pos], tgt_w[pos], 0.50) * 1e3), _num(_wquantile(d_t2i[pos], tgt_w[pos], 0.95) * 1e3)
            t2i_max = _num(d_t2i[pos].max() * 1e3)
        else:
            cov = 0.0

    dots = tgt_pts[tgt_w == 0]
    hit_dots = 0
    if len(dots) and len(raw_ink):
        hit_dots = int((cKDTree(raw_ink).query(dots)[0] <= tol_m).sum())
    excess = i2t_50 = i2t_95 = i2t_max = None
    if len(ink_pts):
        if len(tgt_pts):
            d_i2t, _ = cKDTree(tgt_pts).query(ink_pts)
            excess = _num(np.mean(d_i2t > tol_m))
            q50, q95 = np.quantile(d_i2t, (0.50, 0.95))
            i2t_50, i2t_95, i2t_max = _num(q50 * 1e3), _num(q95 * 1e3), _num(d_i2t.max() * 1e3)
        else:
            excess = 1.0

    fn_ok, fn_draw = fn[np.isfinite(fn)], fn[draw]
    fn_draw_ok = fn_draw[np.isfinite(fn_draw)]
    gap_ms = in_band = ang_50 = ang_95 = ang_max = None
    if draw_steps:
        gaps = np.flatnonzero(np.diff(np.r_[False, draw & ~(fn >= F_MARK), False]))
        gap_ms = _num(int((gaps[1::2] - gaps[::2]).max(initial=0)) * dt * 1e3)
        in_band = _num(np.mean((fn_draw >= F_MARK) & (fn_draw <= F_MAX)))
        a, t = axis[draw], np.repeat(-normal, sub, axis=0)[draw]
        na, nt = np.linalg.norm(a, axis=1), np.linalg.norm(t, axis=1)
        ok = np.isfinite(a).all(1) & np.isfinite(t).all(1) & (na > 0) & (nt > 0)
        if ok.any():
            ah, th = a[ok] / na[ok, None], t[ok] / nt[ok, None]
            ang = np.degrees(2.0 * np.arctan2(np.linalg.norm(ah - th, axis=1), np.linalg.norm(ah + th, axis=1)))
            a50, a95 = np.quantile(ang, (0.50, 0.95))
            ang_50, ang_95, ang_max = _num(a50), _num(a95), _num(ang.max())

    travel_marks = int((travel & mark).sum())
    return {
        "tolerance_mm": tol_mm, "force_band_low_N": F_MARK, "force_band_high_N": F_MAX,
        "target_length_mm": _num(tgt_len_m * 1e3), "ink_cell_count": int(len(ink_pts)),
        "point_targets": int(len(dots)), "point_hits": hit_dots,
        "target_coverage_ratio": cov, "excess_ink_ratio": excess,
        "target_to_ink_p50_mm": t2i_50, "target_to_ink_p95_mm": t2i_95, "target_to_ink_max_mm": t2i_max,
        "ink_to_target_p50_mm": i2t_50, "ink_to_target_p95_mm": i2t_95, "ink_to_target_max_mm": i2t_max,
        "draw_steps": draw_steps, "longest_draw_gap_ms": gap_ms,
        "peak_force_N": _num(fn_ok.max()) if len(fn_ok) else None,
        "draw_peak_force_N": _num(fn_draw_ok.max()) if len(fn_draw_ok) else None,
        "draw_force_in_band_ratio": in_band,
        "draw_force_mae_N": _num(np.abs(fn_draw-F_STAR).mean()) if draw_steps else None,
        "overload_ms": _num((fn > F_MAX).sum() * dt * 1000),
        "travel_steps": travel_steps, "travel_mark_steps": travel_marks,
        "travel_mark_ratio": _num(travel_marks / travel_steps) if travel_steps else None,
        "other_contact_steps": int(other.sum()),
        "axis_angle_p50_deg": ang_50, "axis_angle_p95_deg": ang_95, "axis_angle_max_deg": ang_max,
    }
