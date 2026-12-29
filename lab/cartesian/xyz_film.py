"""Silent films from verified variable-duration joint ramps. Every visible mark precedes the frame."""
import argparse,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from movie import BG,PANEL,AQUA,AMBER,MUTED,TEXT,label,encode_cmd,font,STAGES
from observe import Session
from rig import DT
from experiment import signal
from xyz_spec import OUT,CACHE,CASES,CUES,dump,read,digest
from xyz_audit import load

TITLES={"eight":"Infinity sign","peaks":"Mountain panorama","fish_left":"Fish facing left","fish_right":"Fish facing right",
        "train_left":"Steam train facing left","train_right":"Steam train facing right",
        "cue_01":"Signal A   /   Read the light","cue_02":"Signal B   /   Read the light"}
STEPS=dict(**STAGES,move="Pen motion",turn="Holder turn",safety_lift="Automatic lift",safety_settle="Safety hold")
PINK="#ff9687"

class CartFilm:
    def __init__(self,v,entry):
        self.v=v
        self.e=entry
        self.base=v.m.geom("plinth").rgba.copy()
        self.colour=CUES.get(entry["category"])
        self.cmd=np.repeat(np.arange(len(v.plan["action"])),v.plan["executed_steps"])
        self.total=len(self.cmd)
        self.trip_ids=np.array([r["step"] for r in entry["trips"]],int)
        self.force=v.a["fn"]
        t=v.poses["T_WO"]
        self.com=t[:,2,3]-entry["cfg"]["radius_m"]*t[:,2,2]
        self.holdroll=np.degrees(np.arctan2(t[:,2,1],t[:,2,2]))
        self.ink=load(OUT/entry["files"]["ink"])
        self.blank=Image.new("RGB",(1600,900),BG)
        d=ImageDraw.Draw(self.blank)
        tested=entry["source"]=="codex_chatgpt"
        label(d,(36,30),"BURGER2    /    "+("GPT-6.3 ASTRA" if tested else "ENGINEERING CHECK")+"    /    WORLD-SPACE CONTROL",17,AQUA,"bold")
        label(d,(36,73),"Task   ·   "+TITLES[entry["category"]] if tested else "Offline fixture   ·   Forced overload",37,TEXT,"bold")
        label(d,(1560,30),"MuJoCo   /   5× playback   /   500 Hz contacts",19,MUTED,"regular","rm")
        label(d,(1560,72),"Absolute XYZ   +   pen tilt",26,TEXT,"bold","rm")
        for rect in ((36,628,569,852),(585,628,1145,852),(1161,628,1564,852)):
            d.rounded_rectangle(rect,16,fill=PANEL)
        label(d,(55,654),"Measured ink",19,TEXT,"bold")
        label(d,(549,654),"OFFLINE UNWRAP",15,MUTED,"bold","rm")
        label(d,(607,654),"Tip normal force",19,TEXT,"bold")
        label(d,(605,697),"1.60 N",17,PINK,"mono")
        label(d,(605,793),"0.00 N",17,MUTED,"mono")
        label(d,(690,824),"0 s",15,MUTED,"mono")
        label(d,(1120,824),f"{self.total*DT:.1f} s",15,MUTED,"mono","rm")
        for a in np.arange(690,1120,71):d.line((a,681,a,795),fill="#354653")
        d.line((690,793,1120,793),fill="#6a808d")
        d.line((690,697,1120,697),fill="#975451",width=2)
        label(d,(1184,702),"Measured nib centre (mm)",16,MUTED,"bold")
        label(d,(1184,772),"Bottle roll",16,MUTED,"bold")
        label(d,(1387,772),"Sim time",16,MUTED,"bold")
        footer="Read the stand light    /    Green means right    ·    Red means left" if self.colour else "Target 112 × 34 mm    /    Explicit lifts and turns    /    No surface tracking"
        label(d,(36,876),footer,17,MUTED)
        label(d,(1562,876),"Verified joint replay    ·    Simulation only",17,AQUA,"bold","rm")
        self.surface=Image.new("RGB",(994,312),"#f4f5ec")
        self.plot=ImageDraw.Draw(self.surface);self.plotted=0
        extent=np.max(abs(self.ink["uv"]*1000),axis=0,initial=0.)
        self.scale=min(7.1,483/(extent[0]+3),147/(extent[1]+3))
        for x in range(-110,111,10):
            xx=497+x*self.scale
            self.plot.line((xx,0,xx,312),fill="#d9e1d9",width=2)
        for y in range(-70,71,10):
            yy=156+y*self.scale
            self.plot.line((0,yy,994,yy),fill="#d9e1d9",width=2)
        self.xy=self.ink["uv"]*1000*[self.scale,-self.scale]+[497,156]
        self.fmax=np.maximum.reduceat(self.force,np.arange(0,self.total,100))

    def frame(self,i):
        v=self.v
        j=self.cmd[i]
        stage=v.plan["stage"][j]
        signal(v.m,self.colour,self.com[i]-self.com[0]>.05,self.base)
        im=self.blank.copy()
        d=ImageDraw.Draw(im)
        in_work=stage in ("turn","move","safety_lift","safety_settle","withdraw")
        for name,text,x,w in [("wide","Scene",36,882),("close" if in_work else "hands","Bottle" if in_work else "Gripper",934,630)]:
            snap=v.render(i,name)
            im.paste(ImageOps.fit(snap,(w,502),method=Image.Resampling.LANCZOS),(x,108))
            d.rounded_rectangle((x+14,122,x+44+font(17,"bold").getlength(text),157),8,fill=BG)
            label(d,(x+29,139),text,17,TEXT,"bold")
        n=np.searchsorted(self.ink["physics_step"],i,side="left")
        for x,y in self.xy[self.plotted:n]:
            r=self.scale*.46
            self.plot.ellipse((x-r,y-r,x+r,y+r),fill="#133369")
        self.plotted=n
        im.paste(self.surface.resize((497,156),Image.Resampling.LANCZOS),(54,677))
        count=int(np.searchsorted(self.trip_ids,i,side="left"))
        recent=count and i-self.trip_ids[count-1]<1500
        if recent:
            d.rounded_rectangle((55,550,491,591),8,fill="#782d2b")
            label(d,(69,570),f"Trip {count}   /   Move interrupted, pen lifts",18,TEXT,"bold")
        label(d,(1120,654),f"{self.force[i]:.2f} N    /    Trips {count}",19,AMBER,"mono","rm")
        # Each plotted bin is a maximum over *completed* 200 ms. A short spike remains visible.
        done=i//100
        if done:
            xs=690+(np.arange(done)+1)*100*430/self.total
            ys=793-np.minimum(1.93,self.fmax[:done])*60
            pts=list(zip(xs,ys))
            if len(pts)>1:d.line(pts,width=3,fill=AMBER)
        for t in self.trip_ids[:count]:
            x=690+t*430/self.total
            d.ellipse((x-4,693,x+4,701),fill=PINK)
        x=690+i*430/self.total
        d.line((x,678,x,799),fill="#8eddd5",width=2)
        label(d,(1184,659),f'{int(v.plan["call"][j]):02}  /  '+str(STEPS.get(stage,stage)),22,
              PINK if stage.startswith("safety") else AQUA,"bold")
        label(d,(1184,734)," ".join(f"{v0:6.1f}" for v0 in v.a["tip_W"][i]*1000),20,TEXT,"mono")
        label(d,(1184,812),f"{self.holdroll[i]:+.1f}°",22,TEXT,"mono")
        label(d,(1387,812),f"{i*DT:.2f} s",22,TEXT,"mono")
        return im

def film(name,preview=False):
    entry=read(OUT/"episodes"/name/"entry.json")
    assert entry["source"]=="codex_chatgpt" and entry["mode"]=="world_xyz" and entry["replay"]["verified"]
    folder=OUT/"films";folder.mkdir(exist_ok=True,parents=True)
    with Session(OUT,entry,912,548) as v:
        a=CartFilm(v,entry)
        frames=np.arange(0,a.total,100)
        wet=a.ink["physics_step"]
        hero=min(len(frames)-1,round((wet[round(.76*(len(wet)-1))] if len(wet) else a.total*.6)/100))
        temp=folder/(name+".part.mp4")
        path=folder/(name+".mp4")
        p=None if preview else subprocess.Popen(encode_cmd(temp,1600,900,25,crf=18),stdin=subprocess.PIPE)
        try:
            for k,i in enumerate(frames):
                if preview and k not in [0,hero,len(frames)-1]:continue
                im=a.frame(i)
                if k==hero:im.save(folder/(name+".jpg"),quality=94,subsampling=0)
                if p:p.stdin.write(im.tobytes())
        finally:
            if p:
                p.stdin.close()
                if p.wait():raise RuntimeError("Video encoder failed")
        if p:
            temp.replace(path)
            dump(folder/(name+".json"),dict(episode=name,frames=len(frames),stride=100,fps=25,speed=5,dt_s=DT,
                 poster_frame=hero,sha256=digest(path),replay=entry["replay"]))
        print("Rendered",name,len(frames),"frames",flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names",nargs="+",choices=CASES)
    cli.add_argument("--preview",action="store_true")
    args=cli.parse_args()
    for name in args.names:film(name,args.preview)
