"""Render saved MuJoCo states, object-local metrology and strictly past ink."""
import argparse
from pathlib import Path
from functools import lru_cache
import shutil
import json

import numpy as np
from PIL import Image
import mujoco as mj

from rig import OUT, ROOT, Setup, Patch, scene, DT, SUB
from tasks import read_json
from quality import sha_array
from camera import add, DISC, BOX
from scan_rig import RayProbe
from robot import model

NAVY = np.array([.015, .056, .20, 1.])
IVORY = np.array([1., .956, .76, 1.])
CYAN = np.array([.09, .79, .87, 1.])


def find(task, root=OUT):
    folder = root/"episodes"/task
    if not folder.exists():
        folder, = (root/"episodes").glob(task+"_*")
    entry = read_json(folder/"entry.json")
    if not entry.get("replay", {}).get("verified"):
        raise ValueError("Unverified record")
    return entry


def load(entry, name, root=OUT):
    with np.load(root/entry["files"][name], allow_pickle=False) as f:
        return dict(f)


def axes(normals):
    normal = np.ascontiguousarray(normals)
    x = np.cross([0., 1., 0.], normal)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    return np.stack([x, np.cross(normal, x), normal], axis=2)


def guide(probe, span):
    # No task-specific cue. Oriented corners and one short line at the top.
    loc = []
    edge = span/2
    for x in (-1., 1.):
        for y in (-1., 1.):
            for i in np.arange(0, .0041, .00027):
                loc.extend([[x*(edge-i), y*edge], [x*edge, y*(edge-i)]])
    for u in np.arange(-.002, .0021, .00027):
        loc.append([u, edge])
        loc.append([u, edge+.002-abs(u)])
    uv = np.array(loc)
    xyz, n = probe.sample(np.c_[-uv[:, 1], uv[:, 0]])
    return xyz+n*.00005, axes(n)


def deposits(ink):
    # Draw every occupied 0.12 mm cell once. Retain the timestamp of its first contact.
    _, indices = np.unique(np.floor(ink["xyz_O"]/.00012).astype(int), axis=0, return_index=True)
    indices.sort()
    n = ink["normal_O"][indices]
    return ink["physics_step"][indices], ink["xyz_O"][indices]+n*.000043, axes(n)


def set_cam(m, name, target, offset, right, fovy):
    z = np.array(offset, float)
    z /= np.linalg.norm(z)
    y = np.cross(z, right)
    y /= np.linalg.norm(y)
    r = np.column_stack([np.cross(y, z), y, z])
    cam = m.cam(name)
    cam.pos[:] = np.add(target, offset)
    mj.mju_mat2Quat(cam.quat, r.ravel())
    cam.fovy[0] = fovy


def put_dots(scene, xyz, mats, pos, rot, radius, color):
    size = np.array([radius, .000029, 0.])
    for v, mat in zip(xyz@rot.T+pos, rot@mats):
        add(scene, DISC, size, v, color, mat)


class ReplayView:
    def __init__(self, entry, root=OUT, w=800, h=560, high=True):
        self.entry, self.w, self.h = entry, w, h
        cfg = Setup(**entry["cfg"])
        p = Patch(cfg.asset)
        self.p = p
        self.a = load(entry, "dynamics", root)
        self.plan = load(entry, "plan", root)
        self.poses = load(entry, "poses", root)
        if sha_array(self.a["qpos"]) != entry["replay"]["qpos_sha256"]:
            raise ValueError("Dynamics archive changed")
        if sha_array(self.plan["action"]) != entry["replay"]["action_sha256"]:
            raise ValueError("Action archive changed")
        self.steps, self.xyz, self.mats = deposits(load(entry, "ink", root))
        self.guide = guide(RayProbe(model(p, "nominal")), p.span)
        self.col = IVORY if cfg.asset == "ycb_apple" else NAVY
        m = self.m = scene(cfg, p, beauty=high)
        self.d = mj.MjData(m)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3], self.opt.geomgroup[5] = int(not high), 0
        self.opt.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT] = 0
        m.vis.global_.offwidth, m.vis.global_.offheight = w, h
        m.vis.map.znear = .0006
        m.vis.headlight.ambient[:] = .57
        m.vis.headlight.diffuse[:] = .18
        m.vis.headlight.specular[:] = .045
        m.vis.quality.numslices = 26
        m.vis.quality.shadowsize = 1536
        m.vis.quality.offsamples = 4
        m.light_diffuse[0] = [.41, .405, .40]
        m.light_diffuse[1] = [.24, .25, .28]
        self.work = m.body("work").id
        self.skin = m.geom("skin").id
        m.geom_group[self.skin] = 4
        self.opt.geomgroup[4] = 1
        self.isolated = mj.MjvOption()
        self.isolated.geomgroup[:] = 0
        self.isolated.geomgroup[4] = 1
        self.recolor()
        self.renderer = mj.Renderer(m, height=h, width=w, max_geom=4500)
        self.now = -1
        self.is_high = high
        self.rendered = 0

    def recolor(self):
        m = self.m
        # Keep the apple's scan texture. Lightly desaturate printed packaging.
        if self.p.tex and self.p.key == "bottle":
            tid = m.texture("atlas").id
            i = m.tex_adr[tid]
            n = m.tex_height[tid]*m.tex_width[tid]
            c = m.tex_nchannel[tid]
            tex = m.tex_data[i:i+n*c].reshape(-1, c)
            tex[:, :3] = np.rint(tex[:, :3]*.39+np.array([239, 232, 214])*.61)
        m.geom("barrel").rgba[:3] = [.08, .15, .25]
        m.geom("tip").rgba[:3] = [.085, .16, .26]
        for i in range(m.ngeom):
            name = m.body(m.geom_bodyid[i]).name
            if name.startswith("support_") and m.geom_group[i] == 2:
                material = m.geom_matid[i]
                if material != -1 and m.material(material).name in ("off_white", "white"):
                    m.geom_matid[i] = -1
                    m.geom_rgba[i] = [.65, .84, .86, 1.]
        m.vis.rgba.fog[:] = [.82, .87, .91, 1.]

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def render(self, i, camera, *, show_guide=True, ink=True):
        m, d = self.m, self.d
        d.qpos[:] = self.a["qpos"][i]
        d.qvel[:] = self.a["qvel"][i]
        d.ctrl[:] = self.a["ctrl"][i]
        t = self.poses["T_WO"][i]
        rot, pos = t[:3, :3], t[:3, 3]
        if camera == "wide":
            set_cam(m, "overview", [.535, .075, .362], [-.22, -1.67, .505], [1., 0., 0.], 32)
        if camera == "hands":
            set_cam(m, "overview", [.495, 0, .223], [-.128, -.365, .242], [.365, -.128, 0], 35)
        if camera == "macro":
            set_cam(m, "overview", pos, rot@np.array([.067, -.018, .094]), rot[:, 1], 27)
        if camera == "patch":
            set_cam(m, "overview", pos, rot[:, 2]*.108, rot[:, 1], 25)
        mj.mj_forward(m, d)
        if np.max(abs(d.xpos[self.work]-pos)) > 1e-10 or np.max(abs(d.xmat[self.work]-rot.ravel())) > 1e-10:
            raise ValueError("render pose differs from the measured pose")
        sim_camera = camera if camera in ("wrist", "front") else "overview"
        self.renderer.update_scene(d, camera=sim_camera,
                                   scene_option=self.isolated if camera=="patch" else self.opt)
        sc = self.renderer.scene
        if camera in ("wide", "hands", "front", "wrist"):
            # A backdrop behind the table. Render-only and identical in every task.
            add(sc, BOX, [3., .03, 2.], [.5, .92, .66], [.62, .70, .78, 1.])
            add(sc, BOX, [3., 2., .005], [.5, 0., -.007], [.67, .72, .78, 1.])
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = int(camera in ("wide", "hands", "front"))
        if show_guide:
            put_dots(sc, *self.guide, pos, rot, .00031, CYAN)
        if ink:
            keep = np.searchsorted(self.steps, i, side="left")
            put_dots(sc, self.xyz[:keep], self.mats[:keep], pos, rot, .00048, self.col)
        self.rendered += 1
        return Image.fromarray(self.renderer.render()).convert("RGB")


def inspect(task, high=True):
    entry = find(task)
    with ReplayView(entry, w=520, h=368, high=high) as v:
        i = int(np.flatnonzero(v.plan["phase"] == 2)[-1]*SUB)
        ims = [v.render(i, camera) for camera in ("wide", "hands", "macro", "patch", "front", "wrist")]
        grid = Image.new("RGB", (3*v.w, 2*v.h))
        for n, im in enumerate(ims):
            grid.paste(im, ((n%3)*v.w, (n//3)*v.h))
        grid.save(ROOT/"tmp"/(entry["asset"]+"_views.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--low", action="store_true")
    args = parser.parse_args()
    inspect(args.task, not args.low)
