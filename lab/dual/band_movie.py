"""Instrumented wrap task. Displays measured signals and deposited ink only."""
import argparse
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from rig import OUT, SUB, DT
from band import AXIS, RADIUS, ROOT_BAND
from movie import (Monitor, STAGES, PHASE, PHASES, DRAW, BG, PANEL, MUTED, TEXT, AMBER,
                   AQUA, label, font, encode_cmd)
from view import find, load, ReplayView, set_cam
from tasks import write_json


class WrapView(ReplayView):
    """The second camera follows translation but never rotates with the bottle."""
    def render(self, i, camera, **kwargs):
        if camera=="close":
            pose = self.poses["T_WO"][i]
            center = pose[:3,3]+pose[:3,:3]@AXIS
            set_cam(self.m, "overview", center, [.102, -.022, .137], [0.,1.,0.], 31)
        return super().render(i,camera,show_guide=False)


class WrapDisplay(Monitor):
    def base(self):
        v = self.v
        self.phi = float(v.entry["metrics"]["command_arc_deg"])
        self.width = v.entry["width_mm"]
        im = Image.new("RGB",(1600,900),BG)
        d = ImageDraw.Draw(im)
        label(d,(38,30),"BURGER2    /    WRAPAROUND DRAWING",17,AQUA,"bold")
        label(d,(36,74),"Draw a fish around the bottle.",39,TEXT,"bold")
        label(d,(1562,31),f"MuJoCo    /    {self.speed}× playback",20,MUTED,"regular","rm")
        label(d,(1562,73),f"{self.width:g} mm of arc    ·    {self.phi:.0f}°",26,TEXT,"bold","rm")
        for box in ((36,635,555,852),(571,635,1142,852),(1158,635,1564,852)):
            d.rounded_rectangle(box,15,fill=PANEL)
        label(d,(56,658),"Recorded ink",18,TEXT,"bold")
        label(d,(532,658),"CYLINDRICAL UNWRAP",14,MUTED,"bold","rm")
        for x in np.arange(803,1106,75):
            d.line((x,663,x,814), fill="#31495a")
        for y in (708,778):
            d.line((800,y,1111,y),fill="#56727f")
        label(d,(597,673),"Pen force",19,MUTED,"bold")
        label(d,(597,756),"Object roll",19,MUTED,"bold")
        label(d,(800,830),"0 s",14,MUTED,"mono")
        label(d,(1111,830),f"{self.n*DT:.1f} s",14,MUTED,"mono","rm")
        label(d,(1182,663),"PHASE",15,MUTED,"bold")
        label(d,(1182,738),"FINGER FORCES",15,MUTED,"bold")
        label(d,(1416,738),"SIM TIME",15,MUTED,"bold")
        label(d,(37,874),"GSO bottle    /    Quick, Draw! fish    /    Contact sampled at 500 Hz",16,MUTED)
        label(d,(1560,874),"Joint-action replay verified",16,AQUA,"bold","rm")
        return im

    def __init__(self, v, speed):
        self.speed = speed
        super().__init__(v)
        self.ink = load(v.entry,"ink",v.dataset_root)
        # Metric scale along each axis of the unwrapped strip. Every dot is a force-gated stamp.
        self.markers = self.ink["uv"]*np.array([2760,-2760])+np.array([295.,760.])
        self.panel = Image.new("RGB",(2*488,2*160),"#ebefe7")
        self.plot = ImageDraw.Draw(self.panel)
        self.plotted = 0
        for u in range(-80,81,10):
            x=2*(244+u*2.76)
            self.plot.line((x,0,x,320), fill="#d6ded8",width=2)
        for v in range(-20,21,10):
            y=2*(80+v*2.76)
            self.plot.line((0,y,976,y), fill="#d6ded8",width=2)

    def make(self, i):
        v,a = self.v,self.v.a
        j = i//SUB
        stage = v.plan["stage"][j]
        status = STAGES.get(stage)
        if stage == "write":
            status = PHASE[PHASES[v.plan["phase"][j]]]+f'   ·   {int(v.plan["stroke"][j]+1)} / {self.nstrokes}'
        elif stage=="unwind":
            status="Return orientation"
        im=self.blank.copy()
        d=ImageDraw.Draw(im)
        right = "hands" if stage in ("rest","reach","close","clamp","raise","restore","lower","land","open","retreat","restored") else "close"
        for x,w,name,title in ((36,884,"wide","Scene camera"),
                               (936,628,right,"Grasp camera" if right=="hands" else "Surface camera")):
            snap=v.render(i,name)
            im.paste(ImageOps.fit(snap,(w,508),method=Image.Resampling.LANCZOS),(x,110))
            length=int(font(17,"bold").getlength(title))+30
            d.rounded_rectangle((x+14,124,x+14+length,158),8,fill=BG)
            label(d,(x+29,140),title,17,TEXT,"bold")
        m=np.searchsorted(self.ink["physics_step"],i,side="left")
        if m<self.plotted:
            raise ValueError("render frames in chronological order")
        for x,y in 2*(self.markers[self.plotted:m]-[51,680]):
            self.plot.ellipse((x-3,y-3,x+3,y+3),fill="#133369")
        self.plotted=m
        im.paste(self.panel.resize((488,160),Image.Resampling.LANCZOS),(51,680))
        label(d,(1182,697),status,22,AQUA,"bold")
        label(d,(1182,772),f"{a['pad_N'][i,0]:.1f} / {a['pad_N'][i,1]:.1f} N",22,TEXT,"mono")
        label(d,(1416,772),f"{i*DT:05.2f} s",22,TEXT,"mono")
        label(d,(1182,821),f"Lift    {self.lift[i]:.1f} mm",18,MUTED,"mono")
        label(d,(597,707),f"{a['fn'][i]:.2f} N",27,AMBER,"mono")
        label(d,(597,792),f"{self.roll[i]:+.1f}°",27,AQUA,"mono")
        idx=np.unique(np.r_[np.arange(0,i,max(1,self.n//900)),i])
        x=800+idx*310/self.n
        d.line((x[-1],655,x[-1],813), fill="#7f99aa",width=2)
        for seq,offset,factor,color in ((a["fn"],708,45,AMBER),(self.roll,778,.39,AQUA)):
            y=offset-seq[idx]*factor
            if len(idx)>1:
                d.line(list(zip(x,y)),width=3,fill=color)
            d.ellipse((x[-1]-4,y[-1]-4,x[-1]+4,y[-1]+4),fill=color)
        return im


def build(task, poster, speed, root=ROOT_BAND):
    entry = find(task, root)
    if not entry["accepted"]:
        raise ValueError("Rejected physical demonstration")
    dest = OUT/"demo"
    dest.mkdir(exist_ok=True)
    slug = f"wrap_fish_{entry['width_mm']:g}mm"
    fps = 25
    stride = int(speed/(fps*DT))
    with WrapView(entry, root, w=912, h=548) as v:
        v.dataset_root = root
        monitor = WrapDisplay(v,speed)
        ids = list(range(0,monitor.n,stride))
        # Report the image nearest to actual pen contact on the final stroke.
        stroke = v.plan["stroke"]
        last = np.flatnonzero((stroke==stroke.max())&(v.plan["phase"]==DRAW))
        draw = np.flatnonzero((stroke==0)&(v.plan["phase"]==DRAW))
        cover = round(last[len(last)//2]*SUB/stride)
        inspect = [round(draw[len(draw)//3]*SUB/stride),cover,len(ids)-1]
        proc = None
        tmp=dest/(slug+".part.mp4")
        if not poster:
            proc=subprocess.Popen(encode_cmd(tmp,1600,900,fps,crf=17),stdin=subprocess.PIPE)
        try:
            for k,i in enumerate(ids):
                if not proc and k not in inspect:
                    continue
                im=monitor.make(i)
                if k in inspect:
                    im.save(dest/(slug+("" if k==cover else "_"+str(k))+".png"))
                if proc:
                    proc.stdin.write(im.tobytes())
                if k%100==0:
                    print(k,len(ids),flush=True)
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("encode failed")
        if proc:
            tmp.replace(dest/(slug+".mp4"))
            write_json(dest/(slug+".json"),dict(id=entry["id"],fps=fps,stride=stride,
                     frames=len(ids),physics_dt_s=DT,display_speed=speed,
                     frame_to_physics_step="frame_index * stride",
                     ink="only stamps with time earlier than frame time",source_sha256=entry["replay"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task")
    cli.add_argument("--poster",action="store_true")
    cli.add_argument("--speed",type=int,default=3)
    cli.add_argument("--root",type=Path,default=ROOT_BAND)
    args=cli.parse_args()
    build(args.task,args.poster,args.speed,args.root)
