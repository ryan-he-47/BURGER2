"""Object-frame stroke geometry. All simulation units are metres, seconds and radians."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
R = 0.065
SPAN = 0.052
TOP = np.array([0.47, 0.0, 0.18])   # nominal patch centre in world
DT = 0.002
SUB = 5
PERIOD = DT * SUB
AIR = 0.009
PRELOAD = 0.00160
TIP_R = 0.0015
SHAPES = ("plane", "cylinder", "sphere")
# rotations about the *top* of the object, not the centre of the ball
CASES = {"nominal": (0., 0.), "pitch5": (5., 0.), "low": (0., -0.0018),
         "high": (0., 0.0018), "lower6": (0., -.006)}
PHASES = ("approach", "settle", "draw", "lift", "travel")
APPROACH, SETTLE, DRAW, LIFT, TRAVEL = range(5)


def normalize(item):
    curves = []
    for x, y, t in item["drawing"]:
        if not len(x) == len(y) == len(t) or not x:
            raise ValueError("Expected raw nonempty x,y,t strokes")
        curves.append(np.column_stack((x, -np.asarray(y))))
    xy = np.concatenate(curves)
    span = np.ptp(xy, axis=0).max()
    if span <= 0 or not np.isfinite(xy).all():
        raise ValueError("Degenerate drawing")
    mid = (xy.max(0) + xy.min(0)) / 2
    return [(c - mid) * SPAN / span for c in curves]


def drawings(path=ROOT / "data/raw6.ndjson"):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            yield item, normalize(item)


def pose(case):
    pitch, dz = CASES[case]
    return TOP + [0., 0., dz], Rotation.from_euler("y", pitch, degrees=True).as_matrix()


def lift(uv, shape):
    """Return patch-relative surface position and outward unit normal."""
    if hasattr(shape, "lift"):
        return shape.lift(uv)
    u, v = np.asarray(uv).T
    z = np.zeros_like(u)
    if shape == "plane":
        return np.c_[-v, u, z], np.c_[z, z, z+1]
    if shape == "cylinder":   # axis parallel to x
        n = np.c_[z, np.sin(u/R), np.cos(u/R)]
        return np.c_[-v, z, z-R] + R*n, n
    if shape == "sphere":
        a = np.hypot(u, v) / R
        b = np.sinc(a / np.pi) / R
        n = np.c_[-v*b, u*b, np.cos(a)]
        return R*n - [0, 0, R], n
    raise ValueError(shape)


def unwrap(xyz, shape):
    """Project measured contact midpoints onto the physical patch for inspection."""
    if hasattr(shape, "unwrap"):
        return shape.unwrap(xyz)
    x, y, z = xyz.T
    if shape == "plane":
        return np.c_[y, -x]
    if shape == "cylinder":
        return np.c_[R*np.arctan2(y, R+z), -x]
    if shape == "sphere":
        r = np.hypot(x, y)
        scale = R*np.arctan2(r, R+z) / np.maximum(r, 1e-12)
        return np.c_[y*scale, -x*scale]
    raise ValueError(shape)


def arclength(x):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]


def sample(path, at):
    s = arclength(path)
    keep = np.r_[True, np.diff(s) > 1e-10]
    return np.stack([np.interp(at, s[keep], row[keep]) for row in path.T], axis=1)


def dense(path, spacing=.0002):
    length = arclength(path)[-1]
    return sample(path, np.linspace(0, length, max(2, int(np.ceil(length/spacing))+1)))


def program(curves, shape, *, period=PERIOD, common_start=False):
    """Retain stroke ordinal and direction. Each row starts a control interval."""
    all_rows = []
    for stroke, raw in enumerate(curves):
        # Smooth only the motion reference, keep unmodified polylines for scoring.
        line = dense(raw)
        smooth = gaussian_filter1d(line, 2.0, axis=0, mode="nearest")
        smooth[[0, -1]] = line[[0, -1]]

        def segment(phase, xy, height, seconds):
            count = max(1, int(np.ceil(seconds/period)))
            t = np.arange(count) / count
            a = t*t*(3-2*t)
            uvs = sample(xy, a*arclength(xy)[-1])
            h = height[0] + (height[1]-height[0])*a
            all_rows.append(np.c_[uvs, h, np.full(count, phase), np.full(count, stroke)])
        if not stroke and common_start:
            # Do not give away the first stroke in the initial state.
            segment(TRAVEL, np.array([[0., 0.], raw[0]]), (.045, AIR), 1.)
        if stroke:
            transit = np.array([curves[stroke-1][-1], raw[0]])
            segment(TRAVEL, transit, (AIR, AIR), max(.15, arclength(transit)[-1]/.045))
        segment(APPROACH, raw[:1], (AIR, -PRELOAD), .36)
        segment(SETTLE, raw[:1], (-PRELOAD, -PRELOAD), .32)
        segment(DRAW, smooth, (-PRELOAD, -PRELOAD), max(.08, arclength(smooth)[-1]/.024))
        segment(LIFT, raw[-1:], (-PRELOAD, AIR), .36)
    p = np.concatenate(all_rows)
    points, normals = lift(p[:, :2], shape)
    return dict(uv=p[:, :2], ref=points, normal=normals, height=p[:, 2],
                phase=p[:, 3].astype(int), stroke=p[:, 4].astype(int))
