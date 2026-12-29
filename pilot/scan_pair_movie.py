"""Synchronized MuJoCo replays of three planners attempting the same fish on the bottle."""
import argparse
import subprocess
import numpy as np
import mujoco as mj
from robot import ik, rollout, F_MAX
from scan_run import load_episode, Patch, OUT, SUBSTEPS, FPS
from scan_compare import FIELDS
from scan_media import AQUA, WHITE, GRAY, ORANGE, Image, ImageDraw, text, ScanView

DEST = OUT/"diagnostics"
EID = "bottle_fish"
LABELS = ("Tangent plane", "3D path, fixed pen axis", "3D path, turning pen")


def trials(patch):
    full = load_episode(OUT/"runs"/EID)
    with np.load(DEST/(EID+".npz"),allow_pickle=False) as alt:
        for mode in ("tangent","fixed_axis"):
            prog = {k:full[k].copy() for k in FIELDS}
            n = full["normal"][0]
            if mode=="tangent":
                prog["ref"][:,2] = -prog["ref"][:,:2]@n[:2]/n[2]
                prog["normal"][:] = n
            plan = ik(patch,prog,fixed_axis=n if mode=="fixed_axis" else None)
            r = rollout(patch,"nominal",prog,plan,True,sub=SUBSTEPS,action_dtype=np.float32)
            r["metadata_json"] = str(full["metadata_json"])
            for k in ("action","fn","mark","contact_local"):
                np.testing.assert_allclose(r[k],alt[mode+"_"+k],atol=1e-9,rtol=1e-8,equal_nan=True)
            yield r
    yield full


def main(ffmpeg):
    patch = Patch("bottle")
    runs = list(trials(patch))
    w,h = 494,412
    views = [ScanView(r,patch,width=w,height=h) for r in runs]
    writer = subprocess.Popen([ffmpeg,"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s","1540x866","-framerate",str(FPS),"-i","-","-an","-c:v","libx264","-preset","fast",
        "-crf","15","-pix_fmt","yuv420p","-movflags","+faststart",str(DEST/"bottle.mp4")],
        stdin=subprocess.PIPE)
    steps=len(runs[0]["action"])
    with mj.Renderer(views[0].m,width=w,height=h,max_geom=6000) as renderer:
        for j in range(steps):
            t=(j+1)*SUBSTEPS
            frame=Image.new("RGB",(1540,866),"#0f2130")
            d=ImageDraw.Draw(frame)
            text(d,24,34,"BURGER2    /    MUJOCO CONTROL EXPERIMENT",19,AQUA,True)
            text(d,23,86,"How much surface information does the pen need?",39,WHITE,True)
            text(d,1515,35,"Same bottle, sketch, timing and feedback law",20,GRAY,False,"rm")
            text(d,1515,85,f"{(j+1)/FPS:.2f}   /   {steps/FPS:.2f} s",23,WHITE,True,"rm")
            for k,(v,r) in enumerate(zip(views,runs)):
                x=21+k*502
                v.advance(t-1)
                text(d,x,154,LABELS[k],25,WHITE,True)
                cam=v.camera("work")
                cam.distance=.134
                img=v.camera_rgb(renderer,cam)
                frame.paste(Image.fromarray(img),(x,185))
                f=r["fn"][:t]
                color=ORANGE if max(f)>F_MAX else AQUA
                text(d,x,635,f"Peak  {max(f):.2f} N",23,color,True)
                text(d,x+w-4,635,f"Last 50 ms   {f[-SUBSTEPS:].mean():.2f} N",19,GRAY,False,"rm")
                base=790
                for level in (0.,.85,1.6):
                    d.line((x,base-level*53,x+w,base-level*53),fill="#3e5d6a" if level<1.6 else "#b97553",width=1)
                points=[(x+int(s*(w-2)/len(r["fn"])),base-int(53*a)) for s,a in enumerate(f)]
                d.line(points,fill=color,width=2)
            text(d,23,830,"Normal force at 500 Hz     /     Orange line at 1.60 N     /     Arm links hidden to show contact",19,GRAY)
            writer.stdin.write(frame.tobytes())
            if j==steps-1:
                for k,v in enumerate(views):
                    img=v.camera_rgb(renderer,cam,inspection=True)
                    frame.paste(Image.fromarray(img),(21+k*502,185))
                frame.save(DEST/"bottle.png")
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("ffmpeg failed")
    print(EID,steps,"frames verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ffmpeg",default="ffmpeg")
    main(parser.parse_args().ffmpeg)
