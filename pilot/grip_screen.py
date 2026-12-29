"""Geometric parallel-jaw opening pre-screener for rigid triangle meshes.

Screens horizontal grasp axes (+Z vertical) via exact triangle-plane sections
across a ~12 mm finger-pad height (e.g. Panda gripper, ~80 mm nominal opening).
Opening-width pre-screen only; does not claim force closure or grasp stability.
"""

from __future__ import annotations

import numpy as np

_PAD_MM, _STEP_MM, _N_ANGLES, _MAX_STEPS = 12.0, 3.0, 72, 160


def _empty(reason: str) -> dict[str, object]:
    return {
        "fits_opening": False, "width_mm": None, "margin_mm": None,
        "z_mm": None, "angle_deg": None, "spread_mm": None, "reason": reason,
    }


def _slice_bounds(
    pa: np.ndarray, pb: np.ndarray, z: float, dirs: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    da, db = pa[:, 2] - z, pb[:, 2] - z
    cross = ((da < 0.0) & (db > 0.0)) | ((da > 0.0) & (db < 0.0))
    on = da == 0.0
    pts = []
    if np.any(cross):
        t = -da[cross] / (db[cross] - da[cross])
        pts.append(pa[cross, :2] + t[:, None] * (pb[cross, :2] - pa[cross, :2]))
    if np.any(on):
        pts.append(pa[on, :2])
    if not pts:
        return None
    proj = np.vstack(pts) @ dirs.T
    lo, hi = proj.min(axis=0), proj.max(axis=0)
    return (lo, hi) if float(np.max(hi - lo)) > 1e-6 else None


def screen(
    vertices, faces, *, opening_mm: float = 80.0, clearance_mm: float = 4.0
) -> dict[str, object]:
    """Recommend one horizontal parallel-jaw opening candidate for a mesh.

    vertices: (N, 3) meters with +Z vertical; faces: (M, 3) triangle indices.
    Returns a flat JSON-serializable dict: fits_opening, width_mm, margin_mm
    (opening_mm - clearance_mm - width_mm), z_mm (pad center above geometric
    bottom), angle_deg (+X toward +Y in [0, 180)), spread_mm (enclosing width
    minus min slice width over the ~12 mm pad), and reason. Opening-only
    geometric pre-screen; does not imply force closure or physical stability.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.intp)
    if (
        v.ndim != 2 or v.shape[1] != 3 or len(v) == 0
        or f.ndim != 2 or f.shape[1] != 3 or len(f) == 0
        or not np.all(np.isfinite(v)) or int(f.min()) < 0 or int(f.max()) >= len(v)
        or not (np.isfinite(opening_mm) and np.isfinite(clearance_mm))
    ):
        return _empty("invalid_input")

    tris = v[f] * 1000.0
    z0 = float(tris[:, :, 2].min())
    height = float(tris[:, :, 2].max()) - z0
    edge = min(max(3.0, 0.10 * height), 15.0)
    span = height - 2.0 * edge
    if span < _PAD_MM - 1e-6:
        return _empty("no_valid_slice")

    if span <= _MAX_STEPS * _STEP_MM:
        n_steps = max(4, int((span + 1e-6) // _STEP_MM))
        n_steps -= n_steps % 2
        k_steps, used = 4, min(span, n_steps * _STEP_MM)
    else:
        n_steps, used = _MAX_STEPS, span
        k_steps = max(1, int(round(_PAD_MM * n_steps / span)))
    win, z_mid = k_steps + 1, 0.5 * height
    zs = np.linspace(z0 + z_mid - 0.5 * used, z0 + z_mid + 0.5 * used, n_steps + 1)
    angles = np.linspace(0.0, 180.0, _N_ANGLES, endpoint=False)
    dirs = np.column_stack((np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))))

    pa = tris.reshape(-1, 3)
    pb = np.roll(tris, -1, axis=1).reshape(-1, 3)
    lo, hi = np.zeros((2, len(zs), _N_ANGLES))
    valid = np.zeros(len(zs), dtype=bool)
    for i, z in enumerate(zs):
        res = _slice_bounds(pa, pb, float(z), dirs)
        if res is not None:
            lo[i], hi[i], valid[i] = res[0], res[1], True

    usable, widths = float(opening_mm) - float(clearance_mm), hi - lo
    best = {True: None, False: None}
    for j in range(len(zs) - win + 1):
        if not np.all(valid[j : j + win]):
            continue
        env_w = hi[j : j + win].max(axis=0) - lo[j : j + win].min(axis=0)
        spread = np.maximum(0.0, env_w - widths[j : j + win].min(axis=0))
        margin = usable - env_w
        z_rel = 0.5 * float(zs[j] + zs[j + win - 1]) - z0
        score = env_w + 2.5 * spread + 0.05 * abs(z_rel - z_mid)
        for is_fit, mask in ((True, margin >= 0.0), (False, np.ones(_N_ANGLES, bool))):
            if not np.any(mask):
                continue
            idx = int(np.argmin(np.where(mask, score, np.inf)))
            sc = float(score[idx])
            if best[is_fit] is None or sc < best[is_fit][0]:
                best[is_fit] = (sc, {
                    "fits_opening": is_fit, "width_mm": float(env_w[idx]) + 0.0,
                    "margin_mm": float(margin[idx]) + 0.0, "z_mm": float(z_rel) + 0.0,
                    "angle_deg": float(angles[idx]) + 0.0,
                    "spread_mm": float(spread[idx]) + 0.0,
                    "reason": "ok" if is_fit else "too_wide",
                })
    chosen = best[True] if best[True] is not None else best[False]
    return chosen[1] if chosen is not None else _empty("no_valid_slice")
