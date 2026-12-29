"""Render only recorded MuJoCo states. Diagnostic views are never policy inputs."""
from registry import *
from observe import Session,CAMS,SUB
from scan_run import load_episode
from scan_camera import ScanView
from robot import model
from PIL import Image
from paths import DRAW, TOP
from view import guide,put_dots,CYAN
import mujoco as mj

ROOT_OUT=DEST/"photos"
def face(row,overwrite):
    rid=row["id"]
    home=DEST/row["rig"]
    directory=home/"episodes"/rid
    entry=read_json(directory/"entry.json")
    folder=ROOT_OUT/rid
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"proof.json").is_file() and not overwrite and read_json(folder/"proof.json").get("version")==3:
        return
    if "metrics" not in entry:
        return
    assert entry["replay"]["verified"]
    proof=dict(rig=row["rig"],episode=path_of(directory/"entry.json"),guide=True,version=3)
    if row["rig"]=="fixed":
        run=load_episode(directory)
        view=ScanView(run,Patch(entry["asset"]),width=480,height=360)
        with mj.Renderer(view.m,width=480,height=360,max_geom=6500) as renderer:
            view.advance(len(run["fn"])-1)
            for name in ("detail","object"):
                view.camera_rgb(renderer,view.camera(name),inspection=True)
                put_dots(renderer.scene,*guide(view.probe,view.patch.span),TOP,np.eye(3),.00031,CYAN)
                rgb=renderer.render()
                Image.fromarray(rgb).save(folder/(name+".png"))
        proof.update(final_step=len(run["fn"])-1,inspection=True)
    else:
        with Session(home,entry,480,360) as v:
            active=np.flatnonzero(v.plan["phase"]==DRAW)
            step=int(active[int(.8*len(active))])*SUB
            final=len(v.a["fn"])-1
            # The camera view is chosen after execution. It carries no future-path overlay.
            v.render(final,"close").save(folder/"detail.png")
            v.render(final,"head").save(folder/"object.png")
            proof.update(final_step=final,inspection=False,draw_step=step,initial={})
            for cam in CAMS:
                rgb=v.render(0,cam)
                proof["initial"][cam]=hash_bytes(rgb.tobytes())
                v.render(step,cam).save(folder/(cam+".png"))
    proof["detail"]=hash_file(folder/"detail.png")
    write_json(folder/"proof.json",proof)
    print(rid,flush=True)

def path_of(x):
    return x.relative_to(DEST).as_posix()

def render(overwrite=False):
    pairs=rows("contrasts/pairs")
    for item in rows("tasks")+[dict(id=r["id"],rig="contrasts") for r in pairs]:
        face(item,overwrite)
        model.cache_clear()
    result=[]
    for item in pairs:
        before,after=[read_json(ROOT_OUT/item[k]/"proof.json") for k in ("base","id")]
        assert before["initial"]==after["initial"]
        assert before["detail"]!=after["detail"]
        result.append(dict(id=item["id"],all_three_equal_at_reset=True,
                           initial_hashes=before["initial"],different_end_view=True))
    write_json(ROOT_OUT/"pairs.json",result)
    print(len(result),"pairs verified")

if __name__=="__main__":
    import sys
    render("--overwrite" in sys.argv)
