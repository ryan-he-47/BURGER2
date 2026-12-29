"""Open-loop perturbations. Deliberately do not replan after changing the physics."""
from dataclasses import replace
from rig import Setup, Patch, scene, OUT, SUB
from physics import replay, OPEN, slip
from view import find, load
from tasks import json_lines
from paths import DRAW
import numpy as np


def stress(asset, category):
    e = find(f"{asset}_{category}_large_center_track")
    p = Patch(asset)
    cfg = Setup(**e["cfg"])
    a = load(e,"dynamics")
    plan = load(e,"plan")
    hold = np.repeat(plan["stage"]=="write", SUB)
    clamp = np.flatnonzero(np.repeat(plan["stage"]=="clamp",SUB))[-1]
    draw = np.repeat(plan["phase"]==DRAW,SUB)
    for tag, changes in [
            ("native",{}), ("open_jaws",{}), ("very_slippery",dict(mu=.025,spin=.00015)),
            ("soft_tangent",dict(solver_ratio=15.)), ("double_mass",dict(mass_kg=2*cfg.mass_kg)),
            ("lateral_1mm",dict(dy=.001)), ("lateral_3mm",dict(dy=.003)),
            ("opposite_1mm",dict(dy=-.001)), ("opposite_3mm",dict(dy=-.003))]:
        c = replace(cfg,**changes)
        m = scene(c,p)
        initial = a["qpos"][0].copy()
        initial[17:20] += [0.,c.dy,0.]
        actions = plan["action"].copy()
        if tag=="open_jaws":
            actions[:,-1] = OPEN
        d, other = replay(m,initial,actions)
        if tag=="native":
            for k in ("qpos","qvel","fn","mark","contact_O"):
                np.testing.assert_array_equal(d[k],a[k])
        wo = d["T_WO"]
        z = wo[:,2,3]-cfg.radius_m*wo[:,2,2]
        dx, ang = slip(d,clamp)
        record = dict(id=e["id"], asset=asset, test=tag, parameters=changes,
                      com_lift_min_mm=round(float(1000*(z[hold].min()-z[0])),4),
                      grip_slip_deg=round(float(ang[hold].max()),4), grip_shift_mm=round(float(dx[hold].max()),4),
                      pad_min_N=round(float(d["pad_N"][hold].min()),4),
                      draw_mark_ratio=round(float(d["mark"][draw].mean()),4),
                      peak_force_N=round(float(d["fn"].max()),4), contacts=other)
        if tag=="open_jaws":
            assert record["com_lift_min_mm"]<10 and record["draw_mark_ratio"]==0
        yield record


if __name__=="__main__":
    done = []
    for asset,cat in [("bottle","fish"),("ycb_apple","worm")]:
        for row in stress(asset,cat):
            done.append(row)
            print(asset,row["test"],row["com_lift_min_mm"],row["draw_mark_ratio"],flush=True)
            json_lines(OUT/"diagnostics/stress.jsonl",done)
