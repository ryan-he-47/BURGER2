"""Render verified joint-action replays. One frame every 100 physics steps, no answer overlay."""
import argparse,subprocess,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from experiment import DEST,CASES,CUES,signal,read,dump,digest
from observe import Session
from band_movie import WrapDisplay
from movie import BG,PANEL,TEXT,AQUA,MUTED,AMBER,label,font,encode_cmd
from rig import DT,SUB
from paths import DRAW

TITLES={"eight":"One crossing, two closed loops","fish_right":"A fish swimming right",
        "train_left":"A steam train facing left","peaks":"Three peaks, a sun and a fir",
        "fish_left":"A fish swimming left","train_right":"A steam train facing right",
        "cue_01":"Read the stand light and draw a fish","cue_02":"Read the stand light and draw a fish"}
class AgentDisplay(WrapDisplay):
    def base(self):
        im=super().base()
        d=ImageDraw.Draw(im)
        e=self.v.entry
        d.rectangle((0,0,1599,109),fill=BG)
        d.rectangle((0,855,1599,899),fill=BG)
        label(d,(38,30),"BURGER2    /    GPT-6.3 ASTRA    /    BIMANUAL DRAWING",17,AQUA,"bold")
        label(d,(36,74),TITLES[e["category"]],38,TEXT,"bold")
        label(d,(1562,31),f"MuJoCo    /    {self.speed}× playback",20,MUTED,"regular","rm")
        label(d,(1562,73),"Target    112 × 34 mm    /    194°",25,TEXT,"bold","rm")
        label(d,(37,875),"GSO bottle    /    Model-selected roll and pen paths    /    Calibrated grasp and surface servo",16,MUTED)
        label(d,(1560,875),"Joint actions verified    ·    Ink at 500 Hz",16,AQUA,"bold","rm")
        return im

    def __init__(self,v,speed):
        super().__init__(v,speed)
        self.neutral=v.m.geom("plinth").rgba.copy()
        self.colour=CUES.get(v.entry["category"])
        if self.colour:
            d=ImageDraw.Draw(self.blank)
            d.rectangle((37,857,1080,899),fill=BG)
            label(d,(37,875),"Stand light after pickup    /    Red means swim left    ·    Green means swim right",17,TEXT,"bold")
        # Chart uses equal units in both directions. No future ink.
        self.markers=self.ink["uv"]*np.array([3660,-3660])+np.array([295.,760.])
        self.panel=Image.new("RGB",(976,320),"#f2f4ec")
        self.plot=ImageDraw.Draw(self.panel)
        for u in range(-60,61,10):
            x=488+2*u*3.66
            self.plot.line((x,0,x,320),fill="#dfe5dd",width=2)
        for v in range(-20,21,10):
            y=160+2*v*3.66
            self.plot.line((0,y,976,y),fill="#dfe5dd",width=2)

    def make(self,i):
        signal(self.v.m,self.colour,self.lift[i]>50,self.neutral)
        frame=super().make(i)
        j=i//SUB
        plan=self.v.plan
        if plan["stage"][j]=="write":
            idx=int(plan["stroke"][j])
            if 0<=idx<len(self.v.entry["parts"]):
                r=self.v.entry["parts"][idx]
                msg=f'Call {r["paint_call"]:02d}     Roll target {np.degrees(r["roll_rad"]):+.1f}°'
                d=ImageDraw.Draw(frame)
                d.rounded_rectangle((1180,797,1557,848),radius=6,fill=PANEL)
                label(d,(1182,821),msg,18,MUTED,"mono")
        return frame

def run(name,preview=False,speed=5):
    root=DEST/"films"
    root.mkdir(exist_ok=True,parents=True)
    e=read(DEST/"episodes"/("manual_"+name)/"entry.json")
    assert e["mode"]=="manual" and e["replay"]["verified"]
    fps=25
    stride=round(speed/(fps*DT))
    assert abs(stride*fps*DT-speed)<1e-6
    with Session(DEST,e,912,548) as v:
        monitor=AgentDisplay(v,speed)
        n=len(v.a["fn"])
        ids=np.arange(0,n,stride)
        marks=np.flatnonzero(v.plan["phase"]==DRAW)
        hero=int(np.searchsorted(ids,marks[int(.81*len(marks))]*SUB))
        outfile=root/(name+".mp4")
        temp=root/(name+".part.mp4")
        print("Rendering",name,len(ids),"frames",flush=True)
        writer=None if preview else subprocess.Popen(encode_cmd(temp,1600,900,fps,crf=17),stdin=subprocess.PIPE)
        tic=time.monotonic()
        try:
            for k,i in enumerate(ids):
                if preview and k not in (0,hero,len(ids)-1):continue
                im=monitor.make(i)
                if k==hero:im.save(root/(name+".jpg"),quality=94,subsampling=0)
                if k==len(ids)-1:im.save(root/(name+"-end.png"))
                if writer:writer.stdin.write(im.tobytes())
        finally:
            if writer:
                writer.stdin.close()
                if writer.wait(): raise RuntimeError("Video encoder failed")
        if writer:
            temp.replace(outfile)
            dump(root/(name+".json"),dict(episode=e["id"],speed=speed,fps=fps,frames=len(ids),stride=stride,
                    physics_dt=DT,duration_s=n*DT,source=e["replay"],sha256=digest(outfile),
                    poster_frame=hero,rule="Contacts with physics_step < displayed state index only."))
        print(name,"wall s",round(time.monotonic()-tic,1),flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names",nargs="+",choices=CASES)
    cli.add_argument("--preview",action="store_true")
    cli.add_argument("--speed",type=int,default=5)
    args=cli.parse_args()
    for name in args.names:run(name,args.preview,args.speed)
