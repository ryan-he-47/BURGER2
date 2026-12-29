"""MuJoCo camera views of a control replay. Decorative geoms never enter physics."""
import json

import mujoco as mj
import numpy as np
from PIL import Image

from paths import TOP, R
from replay import execute
from robot import model

W, H = 826, 652
BOX = mj.mjtGeom.mjGEOM_BOX
DISC = mj.mjtGeom.mjGEOM_CYLINDER
INK = np.array([.035, .125, .36, 1], np.float32)
DOT = np.array([.00049, .000022, 0.])


def add(scene, kind, size, pos, color, axes=np.eye(3)):
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError("Increase renderer geometry capacity for this drawing")
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(geom, kind, np.asarray(size, float), np.asarray(pos, float),
                    axes.ravel(), np.asarray(color, np.float32))
    geom.specular = .04


def lighting(scene, wide):
    sun = scene.lights[scene.nlight]
    scene.nlight += 1
    sun.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL
    sun.pos[:] = [1.05, -1.6, 2.5]
    sun.dir[:] = [-.325, .52, -.79]
    sun.diffuse[:] = [.40, .395, .38]
    sun.specular[:] = .07
    sun.castshadow = wide
    sun.attenuation[:] = [1, 0, 0]
    sun.texid = -1


class View:
    """Calibrated for the fixed plate and cylinder at their nominal pose."""
    def __init__(self, data):
        self.shape = str(data["shape"])
        if self.shape not in ("plane", "cylinder") or str(data["case"]) != "nominal":
            raise ValueError("Expected nominal fixed plate or cylinder")
        m = self.m = model(self.shape, "nominal")
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        m.vis.global_.fovy = 26
        m.vis.map.znear = .003
        m.vis.headlight.ambient[:] = .44
        m.vis.headlight.diffuse[:] = .34
        m.vis.headlight.specular[:] = .12
        m.vis.quality.numslices = 72
        m.vis.quality.shadowsize = 2048
        for j in range(m.ngeom):
            name = m.body(m.geom_bodyid[j]).name
            navy = name in ("link0", "link2", "link4", "link7")
            m.geom_rgba[j, :3] = [.22, .32, .39] if navy else [.81, .84, .87]
        m.geom("barrel").rgba[:3] = [1., .315, .085]
        m.geom("tip").rgba[:3] = [.04, .09, .18]
        m.geom("canvas").rgba[:3] = [.96, .93, .86]
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 1  # Display the actual arm collision meshes.
        self.threshold = json.loads(str(data["metadata_json"]))["threshold_N"]
        self.dots = []
        self.nib = m.body("nib").id
        self.steps = execute(m, data)
        self.i = -1
        self.saved_force = data["fn"]
        self.saved_axis = data["axis"]

    def advance(self, end):
        while self.i < end:
            self.i, self.d, _, force, point = next(self.steps)
            self.rot = self.d.xmat[self.nib].reshape(3, 3)
            self.axis = self.rot[:, 2]
            if abs(force - self.saved_force[self.i]) > 1e-7 or np.max(
                    np.abs(self.axis - self.saved_axis[self.i])) > 1e-7:
                raise ValueError(f"Replay diverged on {self.shape}, step {self.i}")
            if force >= self.threshold:
                self.deposit(point)
        self.tilt = np.degrees(np.arctan2(-self.axis[1], -self.axis[2]))

    def deposit(self, point):
        # Project the solver's contact midpoint onto the actual surface.
        # Suppress nearly coincident stamps for rendering only. No joining of points.
        p = point.copy()
        rot = np.eye(3)
        if self.shape == "cylinder":
            yz = p[1:] - [0, TOP[2] - R]
            s, c = yz / np.linalg.norm(yz)
            rot[1:, 1:] = [[c, s], [-s, c]]
            p[1:] = [R*s, TOP[2] - R + R*c]
        else:
            p[2] = TOP[2]
        if not self.dots or np.linalg.norm(p - self.dots[-1][0]) >= .00013:
            self.dots.append((p, rot))

    def render(self, renderer, wide=False):
        cam = mj.MjvCamera()
        if wide:
            cam.distance, cam.azimuth, cam.elevation = 2.17, 120, -21
            cam.lookat[:] = [.23, 0, .35]
        else:
            cam.distance, cam.azimuth, cam.elevation = .159, 180, -49
            cam.lookat[:] = TOP + [0, 0, .003]
        # implicitfast updates d.xpos and d.xmat before integrating each step.
        image = Image.fromarray(self.camera_rgb(renderer, cam, wide))
        return (image.crop((87, 0, W-87, H)) if wide else
                image.crop((0, 182, W, H-182)))

    def camera_rgb(self, renderer, cam, wide):
        """Full sensor frame, with no crop, annotations or reference path."""
        renderer.update_scene(self.d, camera=cam, scene_option=self.opt)
        scene = renderer.scene
        lighting(scene, wide)
        add(scene, BOX, [12, 12, .01], [0, 0, -.012], [.13, .19, .235, 1])
        sensor = isinstance(cam, str)
        if sensor:
            add(scene, BOX, [.67, .55, .015], [.21, 0, -.015], [.25, .31, .35, 1])
            add(scene, BOX, [.02, 4., 1.4], [-1.4, 0, 1.], [.19, .24, .29, 1])
            add(scene, BOX, [4., .02, 1.4], [0, 1.6, 1.], [.19, .24, .29, 1])
        if (wide or sensor) and self.shape == "plane":
            add(scene, BOX, [.089, .089, .08], [.47, 0, .08], [.27, .34, .39, 1])
        elif wide or sensor:
            add(scene, BOX, [.084, .05, .039], [.47, 0, .039], [.27, .34, .39, 1])
        # Draw the sliding stem joining the simulated barrel to the ball tip.
        add(scene, DISC, [.00125, .007, 0], self.d.xpos[self.nib] - .007*self.axis,
            [.08, .12, .20, 1], self.rot)
        for center, axes in self.dots:
            add(scene, DISC, DOT, center, INK, axes)
        return renderer.render()
