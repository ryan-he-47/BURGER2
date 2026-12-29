"""Counterfactual experts on the same scan, sketch, timing, servo and contact model."""
import json
import numpy as np
from bundle import write_json, SUBSTEPS
from observations import replay_targets
from paths import DRAW
from replay import execute
from robot import model, ik, rollout, F_MARK
from scan_metrics import measure, reasons
from scan_rig import Patch, RayProbe
from scan_run import OUT, load_episode

FIELDS = ("uv", "ref", "height", "normal", "phase", "stroke")


def compare():
    data = json.loads((OUT/"index.json").read_text(encoding="utf8"))
    out = OUT/"diagnostics"
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for key, check in data["ray_checks"].items():
        patch = Patch(key)
        probe = RayProbe(model(patch,"nominal"))
        for e in data["episodes"]:
            if key!=e["asset"]:
                continue
            eid = e["id"]
            with np.load(OUT/"targets"/(eid+".npz"),allow_pickle=False) as z:
                strokes = np.split(z["uv"], z["offsets"][1:-1])
            full = load_episode(OUT/"runs"/eid)
            row = dict(id=eid, span_mm=e["span_mm"], timing=e["selected"])
            n = full["normal"][0]
            np.testing.assert_allclose(full["ref"][0],0.,atol=1e-12)
            streams = {}
            for mode in ("tangent", "fixed_axis", "surface"):
                prog = {k:full[k].copy() for k in FIELDS}
                if mode == "tangent":
                    prog["ref"][:,2] = -prog["ref"][:,:2]@n[:2]/n[2]
                    prog["normal"][:] = n
                plan = ik(patch,prog,fixed_axis=n if mode=="fixed_axis" else None)
                r = rollout(patch,"nominal",prog,plan,True,sub=SUBSTEPS,action_dtype=np.float32)
                r.update(shape=key, metadata_json=str(full["metadata_json"]))
                np.testing.assert_allclose(r["qpos"][0],full["qpos"][0],atol=1e-10,rtol=0)
                replay_targets(r,r["action"],surface=patch)
                if mode=="surface":
                    np.testing.assert_array_equal(r["action"],full["action"])
                    np.testing.assert_allclose(r["fn"],full["fn"],atol=1e-8)
                else:
                    for field in ("action","fn","mark","contact_local"):
                        streams[mode+"_"+field] = r[field]
                s, _, _ = measure(probe, patch, strokes, r)
                draw = np.repeat(r["phase"] == DRAW, SUBSTEPS)
                cos = (-r["axis"][draw])@n
                s.update(failed=reasons(s,check), axis_excursion_deg=float(np.degrees(
                    np.arccos(np.clip(cos.min(),-1.,1.)))))
                row[mode] = s
            # Negative control: exact original 500 Hz controls, no replanning.
            lowered = model(patch,"lower6")
            force = np.asarray([f for _,_,_,f,_ in execute(lowered,full)])
            row.update(lowered_6mm_mark_steps=int((force>=F_MARK).sum()),
                       lowered_6mm_peak_N=float(force.max()))
            assert not row["lowered_6mm_mark_steps"]
            np.savez_compressed(out/(eid+".npz"), **streams)
            rows.append(row)
            print(eid,*[np.round([row[k][m] for m in ("coverage_075","coverage_015",
                "draw_in_band","peak_force_N","axis_excursion_deg")],3).tolist()
                for k in ("tangent","fixed_axis","surface")], flush=True)
        model.cache_clear()
    write_json(out/"comparison.json",rows)


if __name__=="__main__":
    compare()
