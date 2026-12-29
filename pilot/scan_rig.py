"""MuJoCo rigid scan with a local, non-convex sampled collision surface."""
from io import BytesIO
from xml.etree import ElementTree as ET
import json
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from paths import TOP
from scans import read_mesh, DEFAULT_OUT, MANIFEST


def obj_bytes(v, f, uv):
    data = BytesIO()
    np.savetxt(data, v, fmt="v %.10g %.10g %.10g")
    if uv is not None:
        np.savetxt(data, uv, fmt="vt %.10g %.10g")
        np.savetxt(data, np.repeat(f+1, 2, axis=1), fmt="f %d/%d %d/%d %d/%d")
    else:
        np.savetxt(data, f+1, fmt="f %d %d %d")
    return data.getvalue()


class Patch:
    def __init__(self, key, out=DEFAULT_OUT, *, legacy=False):
        self.key = key
        self.legacy = legacy
        self.entry = json.loads((out/"catalog.json").read_text(encoding="utf8"))[key]
        if not self.entry["accepted_patch"]:
            raise ValueError(f"No valid patch on {key}")
        with np.load(out/"patches"/f"{key}.npz", allow_pickle=False) as patch:
            self.z = patch["z"]
            self.center, self.R = patch["anchor"], patch["rotation"]
            self.step, self.span = float(patch["step"]), float(patch["span"])
            if str(patch["sha256"]) != MANIFEST[key]["sha256"]:
                raise ValueError("Source changed, rerun curate.py")
        self.extent = self.step * (len(self.z)-1) / 2
        v, self.f, self.uv, self.tex = read_mesh(key)
        self.v = (v-self.center) @ self.R.T
        self.dy, self.dx = np.gradient(gaussian_filter(self.z, 1.35 if legacy else 2.5), self.step)
        self.T = np.eye(4)  # native mesh (metric Z-up) -> world at nominal fixture
        self.T[:3, :3], self.T[:3, 3] = self.R, TOP-self.R@self.center

    def lift(self, uv):
        u, v = np.asarray(uv).T
        if np.any(np.abs(uv) > self.extent + 1e-9):
            raise ValueError("Target outside patch")
        idx = (np.stack([u, -v]) + self.extent)/self.step
        z, a, b = [map_coordinates(arr, idx, order=1, mode="nearest")
                   for arr in (self.z, self.dx, self.dy)]
        n = np.c_[-a, -b, np.ones(len(z))]
        return np.c_[-v, u, z], n/np.linalg.norm(n, axis=1)[:, None]

    @staticmethod
    def unwrap(xyz):
        return np.c_[xyz[:, 1], -xyz[:, 0]]

    def compile(self, root, work):
        asset = root.find("asset")
        files = {"scan.obj": obj_bytes(self.v, self.f, self.uv)}
        ET.SubElement(asset, "mesh", name="scan", file="scan.obj", inertia="shell")
        attrs = {}
        if self.tex:
            files["atlas.png"] = self.tex
            ET.SubElement(asset, "texture", name="atlas", file="atlas.png", type="2d")
            ET.SubElement(asset, "material", name="print", texture="atlas", specular=".04")
            attrs["material"] = "print"
        # Non-tip geoms (bit 1) see the conservative convex hull. The nib (bit 2)
        # sees only the local height field on the object, avoiding double contact.
        tip = root.find(".//geom[@name='tip']")
        tip.attrib.update(contype="2", conaffinity="1")
        if not self.legacy:
            tip.attrib.update(solref=".004 1", solimp=".60 .90 .0005")
        ET.SubElement(work, "geom", name="skin", type="mesh", mesh="scan",
                      contype="0", conaffinity="1", **attrs)
        z0, amp = float(self.z.min()), max(1e-6, float(np.ptp(self.z)))
        n = str(len(self.z))
        ET.SubElement(asset, "hfield", name="relief", nrow=n, ncol=n,
                      size=f"{self.extent} {self.extent} {amp} .008")
        ET.SubElement(work, "geom", name="canvas", type="hfield", hfield="relief",
                      contype="0", conaffinity="2", group="5", pos=f"0 0 {z0}", rgba="0 0 0 0")
        m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)
        m.hfield_data[:] = ((self.z-z0)/amp).ravel()
        return m


class RayProbe:
    """Check collision vs full visual geometry in the fixed nominal pose."""
    def __init__(self, m):
        self.m = m
        self.d = mj.MjData(m)
        mj.mj_forward(m, self.d)
        self.skin = m.geom("skin").id
        self.field = m.geom("canvas").id
        self.dir = np.array([0., 0., -1.])

    def hit(self, xy, field=False):
        func, geom = (mj.mj_rayHfield, self.field) if field else (mj.mj_rayMesh, self.skin)
        p = TOP + [xy[0], xy[1], .09]
        n = np.empty(3)
        distance = func(self.m, self.d, geom, p, self.dir, n)
        if distance < 0:
            raise ValueError("Ray outside measured surface")
        return .09-distance, n if n[2] >= 0 else -n

    def sample(self, xy):
        hits = [self.hit(p) for p in xy]
        return np.c_[xy, [h[0] for h in hits]], np.asarray([h[1] for h in hits]).reshape(-1,3)

    def check(self, span):
        # Half-cell offsets sample the interpolated faces, not just the grid nodes.
        t = np.arange(-span/2+.0005, span/2, .001)
        err = np.array([abs(self.hit([x,y])[0] - self.hit([x,y], True)[0])
                        for x in t for y in t]) * 1000
        return dict(samples=len(err), p95_mm=float(np.percentile(err,95)), max_mm=float(err.max()))
