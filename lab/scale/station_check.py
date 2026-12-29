"""Comparative replay evidence for the station and the long-stroke teacher."""
from station import OUT
from rig import ROOT,SUB
from tasks import read_json,write_json
from observe import CAMS,q16
from paths import DRAW
import numpy as np
import sys
from PIL import Image
sys.path.insert(0,str(ROOT/"tmp/lr_av15"))
import av

def tilt(path):
    with np.load(path/"plan.npz") as p, np.load(path/"dynamics.npz") as d:
        draw=np.repeat(p["phase"]==DRAW,SUB)
        return float(np.rad2deg(np.arccos(np.clip(-d["axis_W"][draw,2],-1.,1.))).max())

def verify():
    summary={}
    for group in ("same","opposed","frozen"):
        episodes=[]
        for file in sorted((OUT/group/"episodes").glob("*/entry.json")):
            e=read_json(file)
            assert e["replay"]["verified"] and bool(e["failed"])!=e["accepted"]
            m=e["metrics"]
            episodes.append(dict(episode=e["id"],accepted=e["accepted"],failed=e["failed"],
                         span_error_mm=m["layout"]["span_error_mm"],peak_draw_deg=tilt(file.parent),
                         grip_x=e["cfg"]["grip_x"],**{k:m[k] for k in ("duration_s","coverage_075",
                         "excess_075","peak_shift_mm","interruptions","relative_shift_max_mm",
                         "marks_during_roll","peak_contact_tilt_deg","arm_speed_ratio","peak_force_N")}))
        assert len(episodes)==(5 if group=="frozen" else 12)
        summary[group]=episodes
    assert {s["grip_x"] for s in summary["frozen"]}=={.04}
    b=ROOT/"output/dual/band/selected/episodes/band_fish_120_between_0.52"
    e=read_json(b/"entry.json")
    baseline=dict(peak_draw_deg=tilt(b),duration_s=e["metrics"]["duration_s"])
    for group in ["opposed","same"]:
        path=OUT/group/"episodes/band_120"
        now=read_json(path/"entry.json")
        assert now["cfg"]==e["cfg"]
        with np.load(b/"target.npz") as old,np.load(path/"target.npz") as new:
            for k in ("uv","xyz_O","normal_O","offsets"):
                np.testing.assert_array_equal(old[k],new[k])
    summary["before"]=baseline
    print(baseline)
    summary["prefix"]=read_json(OUT/"frozen/prefix.json")
    case=read_json(OUT/"demo/between.json")
    e=read_json(OUT/"same/episodes/band_120/entry.json")
    assert e["replay"]==case["source"]
    with av.open(str(OUT/"demo/between.mp4")) as container:
        stream=container.streams.video[0]
        n=sum(1 for _ in container.decode(stream))
        assert n==case["frames"] and stream.average_rate==case["fps"]
        summary["video"]=dict(frames=n,width=stream.width,height=stream.height,fps=case["fps"])
    summary["observations"]=[]
    mosaic=Image.new("RGB",(3*320,2*240))
    for i,eid in enumerate(["bottle_fish","ycb_apple_worm"]):
        src=OUT/"same/episodes"/eid
        folder=OUT/"observations"/eid
        meta=read_json(folder/"meta.json")
        with np.load(folder/"sample.npz") as x,np.load(src/"dynamics.npz") as d,np.load(src/"plan.npz") as t:
            cmds=x["command16"]
            np.testing.assert_array_equal(np.c_[cmds[:,:7],cmds[:,8:15],cmds[:,15]/2],t["action"])
            q=q16(np.vstack([d["qpos"][::SUB],d["final_qpos"]]))
            np.testing.assert_array_equal(x["q16"],q[:-1])
            np.testing.assert_array_equal(x["next_q16"],q[1:])
            assert np.flatnonzero(~x["mask"]).tolist()==[7]
            frames=np.flatnonzero(t["phase"]==DRAW)
            k=frames[3*len(frames)//4]
            for c,cam in enumerate(CAMS):
                rgb=x[cam]
                assert rgb.shape==(len(cmds),240,320,3) and rgb.dtype==np.uint8
                assert (np.abs(rgb[k].astype(float)-rgb[0]).mean()>.5)
                mosaic.paste(Image.fromarray(rgb[k]),(320*c,240*i))
        summary["observations"].append(meta)
    mosaic.save(OUT/"observations/views.png")
    write_json(OUT/"station_check.json",summary)
    print(summary["video"],sum(m["n"] for m in summary["observations"]))

if __name__=="__main__":
    verify()
