"""Rigid scans: inspect geometry in metres, then sample a drawing patch without seeing a sketch."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
import trimesh as tm

from paths import ROOT

ASSETS = ROOT.parent / "assets" / "scans"
DEFAULT_OUT = ROOT.parent / "output" / "v02"
MANIFEST = json.loads((ASSETS / "manifest.json").read_text(encoding="utf8"))
NAMES = [k for k in MANIFEST if k != "omni_meta"]
FINGER_CLEARANCE_MM = 4.
SPAN = .036
STEP = .001


def load_bytes(key):
    item = MANIFEST[key]
    payload = (ASSETS / item["file"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != item["sha256"]:
        raise ValueError(f"Unexpected asset checksum: {key}")
    return payload


def read_mesh(key):
    data = BytesIO(load_bytes(key))
    if key == "omni_apple":
        # glTF Y up -> Z up. This mirror does not promise physical units.
        m = tm.load(data, file_type="glb", force="mesh", process=False)
        v = np.asarray(m.vertices)[:, [0, 2, 1]].copy()
        v[:, 1] *= -1
        v *= .080 / np.ptp(v, axis=0).max()
        return v, np.asarray(m.faces), None, None
    with tarfile.open(fileobj=data) as tar:
        # Read only named regular files. Never extract arbitrary archive paths or load MTL links.
        def member(name):
            f, = [f for f in tar if f.isfile() and Path(f.name).name == name]
            if f.size > 32_000_000:
                raise ValueError("Oversized scan component")
            return tar.extractfile(f).read()
        ycb = key == "ycb_apple"
        obj = member("textured.obj" if ycb else "visual_geometry.obj")
        tex = member("texture_map.png" if ycb else "texture.png")
        m = tm.load(BytesIO(obj), file_type="obj", force="mesh", process=False, skip_materials=True)
        return np.array(m.vertices), np.array(m.faces), np.array(m.visual.uv), tex


def geometry(v, faces):
    """Weld UV duplicates in a temporary topology copy only."""
    if not np.isfinite(v).all() or not len(faces) or faces.min() < 0 or faces.max() >= len(v):
        raise ValueError("Invalid mesh")
    m = tm.Trimesh(vertices=v.copy(), faces=faces.copy(), process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    return dict(faces=len(faces), extents_mm=np.round(np.ptp(v, axis=0)*1e3, 2).tolist(),
                watertight=bool(m.is_watertight), oriented=bool(m.is_winding_consistent),
                degenerate=int((m.area_faces < 1e-14).sum()), euler=int(m.euler_number),
                components=int(m.body_count), signed_volume_ml=round(float(m.volume)*1e6, 2))


def project(v, faces, grid):
    """Orthographic frontmost triangle at each (X,Y) sample. Grid rows are increasing Y."""
    tris = v[faces]
    side = len(grid)
    d = grid[1]-grid[0]
    q = (tris[:, :, :2]-grid[0])/d
    lo, hi = np.maximum(0, np.ceil(q.min(1))).astype(int), np.minimum(side-1, np.floor(q.max(1))).astype(int)
    wh = np.maximum(0, hi-lo+1)
    count = wh.prod(1)
    fi = np.repeat(np.arange(len(faces)), count)
    seq = np.arange(len(fi)) - np.repeat(np.cumsum(count)-count, count)
    x, y = lo[fi, 0] + seq % wh[fi, 0], lo[fi, 1] + seq // wh[fi, 0]
    ab = q[fi, 1] - q[fi, 0]
    ac = q[fi, 2] - q[fi, 0]
    ap = np.c_[x, y] - q[fi, 0]

    def cross(a, b):
        return a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]

    det = cross(ab, ac)
    with np.errstate(invalid="ignore", divide="ignore"):
        b, c = cross(ap, ac)/det, cross(ab, ap)/det
        weights = np.c_[1-b-c, b, c]
    take = (np.min(weights, axis=1) >= -1e-9) & (abs(det) > 1e-10)
    fi, weights, ind = fi[take], weights[take], (y*side+x)[take]
    depth = (weights*tris[fi, :, 2]).sum(1)
    # Each location keeps the outer skin. A handle or a rim causes a jump, rejected below.
    order = np.lexsort((-depth, ind))
    chosen = order[np.unique(ind[order], return_index=True)[1]]
    out = np.full(side*side, np.nan)
    ids = np.full(side*side, -1, int)
    bary = np.zeros((side*side, 3))
    out[ind[chosen]], ids[ind[chosen]], bary[ind[chosen]] = depth[chosen], fi[chosen], weights[chosen]
    return out.reshape(side,side), ids.reshape(side,side), bary.reshape(side,side,3)


def basis(deg):
    a = np.deg2rad(deg)
    return np.array([[0., 0., -1.], [-np.sin(a), np.cos(a), 0.], [np.cos(a), np.sin(a), 0.]])


def find_patch(v, faces, span=SPAN):
    """Fixed grid, fixed size and score for all categories. No sketch or class is passed."""
    mid = (v.max(0)+v.min(0))*.5
    lower = v.min(0)[2]
    # Robust centre of sections reduces the effect of cup handles on anchor placement.
    mid[:2] = np.median(v[:, :2], axis=0)
    radius = round((span / 2 + .006) / STEP)
    grid = np.arange(-radius, radius+1) * STEP
    candidates = []
    best = None
    for yaw in np.arange(-180., 180., 22.5):
        transform = basis(yaw)
        for frac in (.5, .4, .60):
            center = mid.copy()
            center[2] = lower+frac*np.ptp(v[:, 2])
            local = (v-center) @ transform.T
            z, _, _ = project(local, faces, grid)
            test = dict(yaw_deg=yaw, height_fraction=frac, missing=int(np.isnan(z).sum()))
            candidates.append(test)
            if not np.isfinite(z).all():
                continue
            sm = gaussian_filter(z, 1.35)
            inner = np.s_[3:-3,3:-3]
            slope_deg = np.degrees(np.arctan(np.hypot(*np.gradient(sm, STEP))))
            rough = 1000*np.abs((z-sm)[inner])
            maxangle = float(slope_deg[inner].max())
            residual = float(np.percentile(rough, 95))
            jump = 1000*max(np.max(np.abs(np.diff(z, axis=i))) for i in (0,1))
            score = maxangle + 80*residual + 5*float(jump) + 10*abs(frac-.5)
            test.update(max_tilt_deg=round(maxangle,3), rough_p95_mm=round(residual,4),
                        largest_step_mm=round(float(jump),3), score=round(score,3))
            if maxangle>52 or residual>.30 or jump>2.8:
                continue
            test["eligible"] = True
            if best is None or score < best[0]:
                best = score, center+transform[2]*z[radius,radius], transform, z-z[radius,radius], test
    return best, candidates


def patch_texture(v, faces, uv, texture, span=SPAN):
    """Sample texture inside the drawing square plus 2 mm per side."""
    n = round((span/2 + .002) / .00025)
    grid = np.arange(-n, n+1) * .00025
    _, ids, w = project(v, faces, grid)
    coords = (uv[faces[ids]] * w[:, :, :, None]).sum(2)
    rgb = np.asarray(Image.open(BytesIO(texture)).convert("RGB"))
    sampling = [(1.-coords[:,:,1])*(len(rgb)-1), coords[:,:,0]*(rgb.shape[1]-1)]
    return np.stack([map_coordinates(a, sampling, order=1, mode="nearest") for a in rgb.transpose(2,0,1)], 2), ids >= 0
