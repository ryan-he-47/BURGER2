"""Record the v0.2 control replay. Only the layouts and telemetry are drawn in 2D."""
import argparse
from functools import lru_cache
import json
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bundle import write_json
from paths import DT
from robot import model, F_STAR, F_MAX
from scan_run import OUT, load_episode, Patch, FPS
from scan_camera import ScanView, palette

ORDER = {"ycb_apple": ("Apple", "YCB"), "tall_mug": ("Patterned mug", "GSO"),
         "bottle": ("Bottle", "GSO"), "coffee_jar": ("Coffee jar", "GSO"),
         "bead_mug": ("Beaded mug", "GSO"), "yellow_mug": ("White mug", "GSO"),
         "omni_apple": ("Apple", "OmniObject3D")}
NAVY, TEAL, DARK, MUTED = "#142c3b", "#08786b", "#1a3340", "#516979"
WHITE, AQUA, GRAY, ORANGE = "#f4f8fb", "#59e5c6", "#aac1cd", "#f39153"


@lru_cache(maxsize=40)
def font(size,bold):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"),
                 ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(draw, x, y, label, size, color, bold=False, anchor="lm"):
    draw.text((x,y), label, font=font(size,bold), fill=color, anchor=anchor)


def render_sheet():
    w,h = 330,222
    board = Image.new("RGB",(1660,1940),"#f6f8f9")
    d = ImageDraw.Draw(board)
    text(d,38,42,"BURGER2     /     RIGID SURFACE DRAWING                                      02     ASSET STUDY",19,TEAL,True)
    text(d,36,99,"Same strokes, different surfaces",47,NAVY,True)
    text(d,38,157,"Each row uses two Quick, Draw! sketches on a fixed scan. The two fish views share the same measured contacts.",24,MUTED)
    for x,s in zip([36,295,633,971,1309],["Rigid carrier","Source appearance","Blue ink on source","Selected look   /   fish","Selected look   /   smile"]):
        text(d,x,218,s,21,NAVY,True)
    choices = {}
    for j,(key,(name,src)) in enumerate(ORDER.items()):
        patch = Patch(key)
        a = patch.entry
        look = choices[key] = palette(patch)
        y = 249+231*j
        d.line((36,y-5,1640,y-5),fill="#d4dfe4",width=1)
        text(d,37,y+34,name,26,DARK,True)
        text(d,37,y+71,src+"   /   "+str(a["span_mm"])+" mm",19,MUTED)
        style = ("Light ink" if look["light_ink"] else
                 {"retain":"Original texture","neutral":"Matte finish","attenuate":"Faded texture"}[look["mode"]])
        text(d,37,y+117,style,20,TEAL,True)
        g = a["opening_only"]
        text(d,37,y+155,f"Jaw span    {g['width_mm']:.1f} mm",18,MUTED)
        text(d,37,y+185,"Assumed scale" if not patch.tex else
             ("Within 76 mm" if g["fits_opening"] else "Above 76 mm"),18,MUTED)
        for k, (pattern,style) in enumerate([("fish",dict(mode="retain",light_ink=False)),
                                              ("fish",look), ("smile",look)]):
            run = load_episode(OUT/"runs"/f"{key}_{pattern}")
            view = ScanView(run,patch,style,width=w,height=h)
            with mj.Renderer(view.m,width=w,height=h,max_geom=6500) as renderer:
                view.advance(len(run["fn"])-1)
                if k==0:
                    shot = view.camera_rgb(renderer,view.camera("object"),inspection=True,show_ink=False)
                    board.paste(Image.fromarray(shot),(295,y))
                shot = view.camera_rgb(renderer,view.camera("detail"),inspection=True)
                board.paste(Image.fromarray(shot),(633+338*k,y))
        print("Rendered",key,flush=True)
        model.cache_clear()
    text(d,37,1903,"Jaw span is a geometric screen only. The OmniObject3D mesh has no texture and is scaled to 80 mm. Views are individually framed.",20,MUTED)
    board.save(OUT/"surface_sheet.png")
    write_json(OUT/"appearance.json",choices)


def label_frame(images, view, entry, j, run, number):
    panel = Image.new("RGB",(1560,880),"#0f2130")
    d = ImageDraw.Draw(panel)
    text(d,30,36,f"BURGER2    /    MUJOCO REPLAY      {number:02d}   OF   02",19,AQUA,True)
    text(d,30,90,entry["instruction"],43,WHITE,True)
    key = entry["asset"]
    source = ORDER[key][1]
    finish = "faded pattern" if key=="tall_mug" else "original texture, light ink"
    text(d,1527,42,f"{source}    /    {finish}",21,GRAY,False,"rm")
    text(d,1527,88,"Fixed rigid scan     /     36 mm sketch",23,WHITE,True,"rm")
    for x,frame,title in zip((27,531,1035),images,("Panda arm","Pen and surface","Ink on the object")):
        panel.paste(Image.fromarray(frame),(x,151))
        text(d,x+1,585,title,24,WHITE,True)
    text(d,1036,621,"Arm hidden for inspection",18,GRAY)
    text(d,28,621,"Seven joint targets at 20 Hz",18,GRAY)
    text(d,532,621,"Marks appear from 0.15 N",18,GRAY)
    n = (j+1)*int(run["sub"])
    force = run["fn"][:n]
    mean = float(force[-int(run["sub"]):].mean())
    peak = force.max()
    tilt = np.degrees(np.arccos(np.clip(-view.axis[2],-1.,1.)))
    phase = str(run["phase_names"][run["phase"][j]]).upper()
    text(d,29,694,phase,22,AQUA,True)
    text(d,29,741,f"{n*DT:05.2f}   /   {len(run['fn'])*DT:.2f} s",23,WHITE)
    text(d,29,798,f"Pen tilt    {tilt:4.1f}°",23,GRAY)
    x0,x1,y0 = 359,1528,824
    text(d,x0,685,"Normal force   /   500 Hz",20,WHITE,True)
    text(d,x1,685,f"Last 50 ms   {mean:.2f} N        Peak   {peak:.2f} N",20,GRAY,False,"rm")
    for f in [0.,F_STAR,F_MAX]:
        y = y0-int(65*f)
        d.line((x0,y,x1,y),fill="#385163",width=1)
        text(d,x0-12,y,f"{f:.2f}",16,GRAY,False,"rm")
    # Display min/max per horizontal pixel to retain short peaks without drawing future data.
    xs = x0+np.arange(n)*(x1-x0)//len(run["fn"])
    starts = np.r_[0,np.flatnonzero(np.diff(xs))+1]
    lo,hi = np.minimum.reduceat(force, starts),np.maximum.reduceat(force, starts)
    last = None
    for x,a,b in zip(xs[starts],lo,hi):
        point = (int(x), y0-int(65*(a+b)/2))
        if last:
            d.line([last,point],fill=AQUA,width=2)
        d.line([int(x),y0-int(65*a),int(x),y0-int(65*b)],fill=AQUA,width=2)
        last = point
    d.ellipse((last[0]-4,last[1]-4,last[0]+4,last[1]+4),fill=ORANGE)
    return panel


def movie(ffmpeg, test=False):
    rows = json.loads((OUT/"index.json").read_text(encoding="utf8"))["episodes"]
    selected = ["tall_mug_fish","ycb_apple_smile"]
    w,h = 498,408
    frames = 0
    if not test:
        writer = subprocess.Popen([ffmpeg,"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
            "-s","1560x880","-framerate",str(FPS),"-i","-","-an","-c:v","libx264","-preset","fast",
            "-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(OUT/"rigid_scans.mp4")],
            stdin=subprocess.PIPE)
    try:
        for number, eid in enumerate(selected,1):
            entry, = [e for e in rows if e["id"]==eid]
            patch = Patch(entry["asset"])
            r = load_episode(OUT/"runs"/eid)
            view = ScanView(r,patch,width=w,height=h)
            with mj.Renderer(view.m,width=w,height=h,max_geom=6500) as renderer:
                steps = entry["frames"]
                for j in ([steps//2,steps-1] if test else range(steps)):
                    view.advance((j+1)*int(r["sub"])-1)
                    images = [view.camera_rgb(renderer,view.camera(shot),shot=="wide",inspection=shot=="object")
                              for shot in ("wide","work","object")]
                    frame = label_frame(images,view,entry,j,r,number)
                    if not test:
                        writer.stdin.write(frame.tobytes())
                    if j in (steps//2,steps-1):
                        frame.save(OUT/f"{eid}_{'mid' if j==steps//2 else 'end'}.png")
                    frames += 1
            print("Rendered",eid,frames,flush=True)
    finally:
        if not test:
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("ffmpeg failed")
    if not test:
        write_json(OUT/"media.json",dict(episodes=selected, fps=FPS, frames=frames,
                   source="MuJoCo step replay of saved 500 Hz actuator controls",
                   views=["full arm","tool and object","object only"]))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["sheet","test","movie"])
    ap.add_argument("--ffmpeg",default="ffmpeg")
    args = ap.parse_args()
    if args.mode=="sheet":
        render_sheet()
    else:
        movie(args.ffmpeg,args.mode=="test")
