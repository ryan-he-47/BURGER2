"""RGB from actual fixed-mesh simulation replays. Appearance is independent of the sketch."""
import json
import numpy as np
import mujoco as mj

from camera import View, INK, DISC, BOX, add, lighting
from paths import TOP
from replay import execute
from robot import model
from scan_rig import RayProbe
from scans import patch_texture
from texture_screen import evaluate_texture

LIGHT = (255, 249, 217)
MATTE = np.array([.96, .91, .80])
DOT_SIZE = np.array([.00052, .000026, 0.])


def palette(patch):
    dark = patch.entry["appearance"]
    result = dict(mode=dark["recommendation"], light_ink=False, dark=dark)
    if not patch.tex or dark["recommendation"] == "retain":
        return result
    rgb, valid = patch_texture(patch.v, patch.f, patch.uv, patch.tex, patch.span)
    light = evaluate_texture(rgb, valid, mm_per_px=.25, ink_rgb=LIGHT)
    result.update(light=light)
    if light["recommendation"] == "retain":
        result.update(mode="retain",light_ink=True)
    return result


class ScanView(View):
    """Full geometry and deposited dots, with optional material changes before GL upload."""
    def __init__(self, run, patch, style=None, width=640, height=480):
        self.shape, self.patch = patch.key, patch
        self.style = style or palette(patch)
        m = self.m = model(patch,"nominal")
        self.probe = RayProbe(m)
        self.skin = m.geom("skin").id
        self.nib = m.body("nib").id
        self.steps = execute(m, run)
        self.i = -1
        self.saved_force, self.saved_axis = run["fn"], run["axis"]
        self.threshold = json.loads(str(run["metadata_json"]))["threshold_N"]
        self.dots = []
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3], self.opt.geomgroup[5] = 1, 0
        m.geom_group[self.skin] = 1
        m.vis.global_.offwidth, m.vis.global_.offheight = width, height
        m.vis.global_.fovy = 26
        m.vis.map.znear = .001
        m.vis.headlight.ambient[:] = .53
        m.vis.headlight.diffuse[:] = .31
        m.vis.headlight.specular[:] = .055
        m.vis.quality.numslices = 32
        m.vis.quality.shadowsize = 2048
        for j in range(m.ngeom):
            if j==self.skin:
                continue
            name = m.body(m.geom_bodyid[j]).name
            navy = name in ("link0", "link2", "link4", "link7")
            m.geom_rgba[j,:3] = [.22,.32,.39] if navy else [.81,.84,.87]
        m.geom("barrel").rgba[:3] = [1., .315, .085]
        m.geom("tip").rgba[:3] = [.04, .09, .18]
        # Composite a pale coating in the temporary simulation material only.
        if patch.tex:
            tid = m.texture("atlas").id
            adr = m.tex_adr[tid]
            n = m.tex_height[tid]*m.tex_width[tid]
            nc = m.tex_nchannel[tid]
            rgb = m.tex_data[adr:adr+n*nc].reshape(-1,nc)[:,:3]
            if not hasattr(patch,"raw"):
                patch.raw = rgb.copy()
            rgb[:] = patch.raw
            if self.style["mode"] == "attenuate":
                rgb[:] = np.rint(.33*patch.raw+.67*255*MATTE)
        self.material()

    def material(self, raw=False):
        matte = not self.patch.tex or (not raw and self.style["mode"]=="neutral")
        self.m.geom_matid[self.skin] = -1 if matte else self.m.material("print").id
        self.m.geom_rgba[self.skin,:3] = MATTE if matte else np.ones(3)
        self.color = np.r_[np.array(LIGHT)/255.,1.] if not raw and self.style["light_ink"] else INK

    def deposit(self, point):
        if self.dots and np.linalg.norm(point[:2]-self.dots[-1][0][:2]) < .00011:
            return
        z, n = self.probe.hit(point[:2]-TOP[:2])
        t = np.array([n[2], 0., -n[0]])
        t /= np.linalg.norm(t)
        axes = np.column_stack([t, np.cross(n,t), n])
        self.dots.append((np.r_[point[:2], TOP[2]+z]+.000035*n, axes))

    def camera(self, shot):
        cam = mj.MjvCamera()
        cam.azimuth, cam.elevation = 180., -62.
        if shot == "wide":
            cam.distance, cam.azimuth, cam.elevation = 2.07, 120, -21
            cam.lookat[:] = [.23, 0., .35]
        elif shot == "object":
            v = self.patch.v
            cam.lookat[:] = TOP + (v.min(0)+v.max(0))*.5
            cam.distance = np.ptp(v,axis=0).max()*3.08
            cam.azimuth, cam.elevation = 13., -65.
        elif shot == "work":
            cam.distance = .147
            cam.lookat[:] = TOP+[0., 0., .002]
            cam.azimuth, cam.elevation = 185., -51.
        elif shot == "detail":
            cam.distance = self.patch.span*3.1
            cam.lookat[:] = TOP+[0.,0.,-.002]
            cam.elevation = -79.
        else:
            raise ValueError(shot)
        return cam

    def camera_rgb(self, renderer, cam, wide=False, *, inspection=False, show_ink=True):
        # Inspection mode hides only the robot for an unobstructed final reading.
        opt = self.opt
        if inspection:
            opt = mj.MjvOption()
            opt.geomgroup[:] = 0
            opt.geomgroup[1] = 1
        elif not isinstance(cam,str) and cam.azimuth==185.:
            opt = mj.MjvOption()
            opt.geomgroup[3], opt.geomgroup[5] = 0, 0
        renderer.update_scene(self.d, camera=cam, scene_option=opt)
        sc = renderer.scene
        if not isinstance(cam, str) and cam.azimuth == 13.:
            for eye in sc.camera:
                eye.up[:] *= -1
        lighting(sc, wide)
        add(sc, BOX, [12,12,.01], [0,0,-.012], [.115,.17,.22,1])
        if not inspection:
            if wide or isinstance(cam,str):
                add(sc, BOX, [.67,.55,.015], [.21,0,-.015], [.25,.31,.35,1])
                v = self.patch.v
                h = TOP[2]+v[:,2].min()
                xy = TOP[:2]+v[v[:,2]<=v[:,2].min()+.001,:2].mean(0)
                add(sc, DISC, [.025,h/2,0], [*xy,h/2], [.24,.31,.35,1])
                add(sc, DISC, [.038,.006,0], [*xy,.006], [.16,.22,.26,1])
            add(sc, DISC, [.00125,.007,0], self.d.xpos[self.nib]-.007*self.axis,
                [.08,.12,.20,1], self.rot)
        if show_ink:
            for center, axes in self.dots:
                add(sc, DISC, DOT_SIZE, center, self.color, axes)
        return renderer.render()
