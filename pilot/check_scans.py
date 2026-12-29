"""Fast regression checks on adversarial geometry and on the saved v0.2 archive."""
import json
import tarfile
from io import BytesIO
import numpy as np
import trimesh as tm

from bundle import write_json
from grip_screen import screen
from scans import MANIFEST, NAMES, DEFAULT_OUT as OUT, load_bytes, geometry, project, find_patch
from texture_screen import evaluate_texture


def checks():
    for width,ok in [(.06, True),(.075,True),(.08,False),(.10,False)]:
        box = tm.creation.box(extents=(width,.12,.08))
        g = screen(box.vertices, box.faces)
        assert g["fits_opening"]==ok
        np.testing.assert_allclose(g["width_mm"],width*1000)
    assert not geometry(box.vertices,box.faces[:-1])["watertight"]
    tiny = tm.creation.box(extents=(.01,.01,.01))
    assert find_patch(tiny.vertices,tiny.faces)[0] is None
    assert not screen(tiny.vertices,tiny.faces)["fits_opening"]
    grid = np.linspace(-.02,.02,41)
    z,ids,w = project(box.vertices,box.faces,grid)
    assert (ids>=0).all()
    np.testing.assert_allclose(z,.04)
    np.testing.assert_allclose(w.sum(2),1.)
    # Axis labels are not interchangeable. Verify the projector on a tilted face.
    v = box.vertices.copy()
    v[:,2] += .1*v[:,0]-.25*v[:,1]
    z,_,_ = project(v,box.faces,grid)
    np.testing.assert_allclose(z,.04+.1*grid[None,:]-.25*grid[:,None])
    valid = np.ones((81,81),bool)
    for value,mode in [(248,"retain"),(20,"neutral")]:
        rgb = np.full((81,81,3),value,np.uint8)
        assert evaluate_texture(rgb,valid,mm_per_px=.25)["recommendation"]==mode
    stripes = np.broadcast_to(((np.arange(81)//4)%2*255)[None,:,None],(81,81,3)).astype(np.uint8)
    assert evaluate_texture(stripes,valid,mm_per_px=.25)["recommendation"]=="neutral"
    catalog = json.loads((OUT/"catalog.json").read_text(encoding="utf8"))
    meta = {}
    for key in MANIFEST:
        payload = load_bytes(key)
        if "Kubric" in MANIFEST[key]["source"]:
            with tarfile.open(fileobj=BytesIO(payload)) as tf:
                data = json.load(tf.extractfile(next(f for f in tf if f.name.endswith("data.json"))))
                assert data["license"]=="CC BY-SA 4.0"
                vol = catalog[key]["geometry"]["signed_volume_ml"] / 1e6
                meta[key]=dict(asset_license=data["license"],mass_field=data["kwargs"]["mass"],
                               measured_volume_m3=vol,
                               numeric_mass_over_volume=float(data["kwargs"]["mass"]/vol))
    report = json.loads((OUT/"index.json").read_text(encoding="utf8"))
    assert len(report["episodes"])==2*len(NAMES)
    for e in report["episodes"]:
        assert (e["role"]=="demonstration")== (not e["attempts"][-1]["failed"])
        assert e["status"]=="replayed"
    write_json(OUT/"audit.json",dict(checked_assets=len(NAMES),manifest_sha256="passed",
            open_mesh_and_tiny_box="passed",top_surface_and_orientation="passed",
            opening_width_boxes="passed",texture_solids_and_stripes="passed",
            kubric_mass_fields_not_used=meta))
    print("Screen regressions and archive checks passed.")


if __name__=="__main__":
    checks()
