"""Silent verified physical replays. No interpolation of the recorded robot or apple poses."""
import argparse,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from movie import label,font,encode_cmd,BG,PANEL,AQUA,AMBER,TEXT,MUTED
from rig import Setup
from station import Layout
from view import deposits
from apple_spec import OUT,CACHE,TITLES,digest,dump,read
from apple_station import Apple
from apple_view import AppleView
from apple_verify import arrays,sha,grip_trace
PINK="#ff9da5"
CYAN="#94ccf9"

class Replay(AppleView):
    def __init__(self,uid):
        path=OUT/"episodes"/uid
        self.uid=uid
        self.e=e=read(path/"entry.json")
        assert e["source"]=="codex_chatgpt" and e["replay"]["verified"]
        self.a=a=arrays(path/"dynamics.npz")
        self.s=arrays(path/"sensors.npz")
        self.ink=arrays(path/"ink.npz")
        self.poses={"T_WO":a["T_WO"]}
        self.steps,self.xyz,self.mats=deposits(self.ink)
        self.plan=tr=arrays(CACHE/e["raw"]/"trace.npz")
        assert sha(a["qpos"])==e["replay"]["qpos_sha256"] and sha(tr["action"])==e["replay"]["action_sha256"]
        super().__init__(Setup(**e["cfg"]),Apple(),Layout(**e["layout"]),912,548,True)
        self.tags=np.repeat(tr["call"],tr["executed_steps"])
        self.stages=np.repeat(tr["stage"],tr["executed_steps"])
        self.rise,self.both,self.off,self.air,*_=grip_trace(self.s)
        self.n=len(self.tags)
        self.calls=read(CACHE/e["raw"]/"calls.json")
        self.task=e["task"]

def interval(v):
    if v.n<1:return [],[]
    # Record actual indices so any displayed frame can be linked to a physics sample.
    steps=[];rate=[]
    i=0
    while i<v.n:
        speed=1 if v.n<6500 else (5 if v.stages[i] in ("move","safety_lift","safety_settle") else 2)
        steps.append(i);rate.append(speed)
        i+=speed*20
    if steps[-1]!=v.n-1:steps.append(v.n-1);rate.append(rate[-1])
    # A one-second still at the terminal physical sample retains the outcome.
    steps.extend([v.n-1]*25);rate.extend([0]*25)
    return steps,rate

def mark_panel(uv,w=368,h=200):
    bg=Image.new("RGB",(w*2,h*2),"#f7f5ec")
    draw=ImageDraw.Draw(bg)
    centre=np.array([w,h])
    scale=min((w-12)/max(24.,abs(uv[:,0]).max(initial=0.)),(h-12)/max(21.,abs(uv[:,1]).max(initial=0.)))
    for axis in (0,1):
        for tick in range(-95,100,5):
            start=np.zeros(2);end=centre.astype(float)*2
            start[axis]=end[axis]=centre[axis]+tick*scale
            draw.line((*start,*end),fill="#e2e5dc",width=2)
    return bg,uv*[scale,-scale]+centre,.46*scale

def marks(ink,w=540,h=336,stop=None):
    idx=ink["physics_step"]
    bg,pts,r=mark_panel(ink["uv"]*1000,w,h)
    pen=ImageDraw.Draw(bg)
    for x,y in pts[:None if stop is None else np.searchsorted(idx,stop,side="right")]:
        pen.ellipse((x-r,y-r,x+r,y+r),fill="#113568")
    if not len(pts):pen.text((w,h),"No ink",font=font(54,"bold"),anchor="mm",fill="#637888")
    return bg.resize((w,h),Image.Resampling.LANCZOS)

class Display:
    def __init__(self,v):
        self.v=v
        self.bg=Image.new("RGB",(1600,900),BG)
        d=ImageDraw.Draw(self.bg)
        label(d,(36,29),"BURGER2     /     GPT-6.3 ASTRA     /     APPLE     /     MUJOCO",18,AQUA,"bold")
        title=TITLES[v.task]+("    ·    Separate continuation" if v.e["continuation"] else "    ·    First attempt")
        label(d,(35,72),title,35,TEXT,"bold")
        label(d,(1560,28),"Direct gripper and pen commands",21,TEXT,"bold","rm")
        for r in [(36,593,442,856),(458,593,1126,856),(1142,593,1564,856)]:
            d.rounded_rectangle(r,13,fill=PANEL)
        label(d,(56,622),"Measured ink",20,TEXT,"bold")
        label(d,(421,622),"5 mm grid",17,MUTED,"regular","rm")
        self.paper,self.points,self.radius=mark_panel(v.ink["uv"]*1000)
        self.pen=ImageDraw.Draw(self.paper);self.plotted=0
        self.series=[
            ("Apple rise",v.rise,CYAN,max(105,float(v.rise.max(initial=0.))*1.08),60,655,"mm"),
            ("Weaker pad",v.s["pad_N"].min(1),AQUA,max(14,float(v.s["pad_N"].max(initial=0.))*1.05),.5,733,"N"),
            ("Pen force",v.s["normal_N"],AMBER,max(2.,float(v.s["normal_N"].max(initial=0.))*1.05),1.6,811,"N")]
        self.plots=[]
        for title,values,col,limit,thresh,y,unit in self.series:
            label(d,(477,y-35),title,17,MUTED,"bold")
            d.line((621,y,1100,y),fill="#4b6275",width=2)
            h=y-50*thresh/limit
            for x in range(621,1099,9):d.line((x,h,x+4,h),fill="#b36870" if unit=="N" and thresh>1 else "#627881")
            # Max over completed 40 ms bins. The numeric readout uses the current sample.
            starts=np.arange(0,v.n,20)
            samples=np.maximum.reduceat(values,starts)
            points=np.c_[621+(starts+20)*479/v.n,y-50*np.clip(samples/limit,-.1,1.)]
            self.plots.append([tuple(p) for p in points])
        label(d,(621,833),"0 s",15,MUTED,"mono")
        label(d,(1101,833),f"{v.n*.002:.2f} s",15,MUTED,"mono","rm")
        for yy,txt in [(621,"Gripper centre XYZ, mm"),(695,"Jaw gap"),(695,"Pad loads"),(768,"Pen tip XYZ, mm")]:
            x=1314 if txt=="Pad loads" else 1163
            label(d,(x,yy),txt,17,MUTED,"bold")
        label(d,(37,879),"Rigid scan     /     No attachment     /     Live ink from past contacts only",17,MUTED)
        label(d,(1563,879),"Support line at 60 mm     ·     Pen guard at 1.60 N",17,MUTED,"regular","rm")
    def frame(self,i,speed):
        v=self.v
        im=self.bg.copy()
        d=ImageDraw.Draw(im)
        stage=v.stages[i]
        c=v.calls[int(v.tags[i])-1]
        state="Hand target" if c["name"]=="hand" else {"move":"Pen path","done":"Final hold","wait_still":"Hold"}.get(c["name"],c["name"])
        if stage.startswith("safety"):state="Pen safety lift"
        if speed==0:state="Terminal sample"
        label(d,(1562,72),f"Call {c['call']:02}   /   {state}   /   {i*.002:.2f} s"+(f"   /   {speed}×" if speed else ""),24,TEXT,"bold","rm")
        for cam,title,x,w in (("wide","Both arms",36,791),("detail","Apple and fingers",844,720)):
            shot=v.scene(i,cam)
            im.paste(ImageOps.fit(shot,(w,469),method=Image.Resampling.LANCZOS),(x,105))
            d.rounded_rectangle((x+12,117,x+41+font(17,"bold").getlength(title),152),8,fill=BG)
            label(d,(x+26,134),title,17,TEXT,"bold")
        status="On the stand" if not v.off[i] else "Below lift target"
        if v.air[i]:status="Both pads loaded   /   Clear of stand"
        elif v.both[i] and not v.off[i]:status="Both pads and stand loaded"
        elif not v.both[i] and v.off[i]:status="No two-pad grip"
        if speed==0:
            status="Stopped   /   "+v.e["metrics"]["stop"] if v.e["metrics"]["stop"] else (
                "Released and withdrawn" if v.e["metrics"]["withdrawn"] else "End of recorded motion")
        paused=v.e["continuation"] and i<v.e["resume"]["prefix_steps"]
        if paused:status="Recorded approach before the pause"
        elif v.e["continuation"] and i<v.e["resume"]["prefix_steps"]+650:status="New session from the paused state"
        if any(e["step"]<=i<e["step"]+600 for e in v.e["events"]):status="Force trip   /   Automatic pen lift"
        d.rounded_rectangle((49,523,83+font(19,"bold").getlength(status),561),8,fill="#702d35" if "Stopped" in status or "trip" in status else BG)
        label(d,(66,542),status,19,TEXT,"bold")
        end=int(np.searchsorted(v.ink["physics_step"],i,side="right"));r=self.radius
        for x,y in self.points[self.plotted:end]:
            self.pen.ellipse((x-r,y-r,x+r,y+r),fill="#123667")
        self.plotted=end
        im.paste(self.paper.resize((368,200),Image.Resampling.LANCZOS),(55,641))
        for j,(title,values,col,limit,th,y,unit) in enumerate(self.series):
            label(d,(477,y-7),f"{values[i]:.2f} {unit}",19,col,"mono")
            stop=(i+1)//20
            if stop>1:d.line(self.plots[j][:stop],fill=col,width=2)
        x=621+479*i/v.n
        d.line((x,605,x,813),fill="#e0f3f2",width=2)
        s=v.s
        for y,arr in [(656,s["hand_mm"][i]),(805,s["tip_W"][i]*1000)]:
            label(d,(1162,y),"  ".join(f"{a:6.1f}" for a in arr),23,TEXT,"mono")
        label(d,(1162,729),f"{s['gap_mm'][i]:.1f} mm",20,TEXT,"mono")
        label(d,(1314,729),f"{s['pad_N'][i,0]:.1f} / {s['pad_N'][i,1]:.1f} N",20,AQUA,"mono")
        return im

def film(uid,preview=False):
    dest=OUT/"films";dest.mkdir(exist_ok=True,parents=True)
    with Replay(uid) as v:
        viz=Display(v)
        ids,speeds=interval(v)
        if not ids:raise ValueError("No physical steps to render")
        wet=v.ink["physics_step"]
        hero=min(len(ids)-26,np.searchsorted(ids,int(wet[int(.79*len(wet))]) if len(wet) else ids[-1]))
        marks(v.ink).save(dest/(uid+"-ink.png"))
        temp=dest/(uid+".part.mp4")
        proc=None if preview else subprocess.Popen(encode_cmd(temp,1600,900,25,18),stdin=subprocess.PIPE)
        try:
            final=None
            for k,(i,rate) in enumerate(zip(ids,speeds)):
                if preview and k not in (0,hero,len(ids)-1):continue
                if not rate and final is not None:im=final
                else:im=viz.frame(i,rate)
                if rate==0:final=im
                if k==hero or k==0 or k==len(ids)-1:
                    tag="-start" if k==0 else "-end" if k==len(ids)-1 else ""
                    im.save(dest/(uid+tag+".jpg"),quality=94,subsampling=0)
                if proc:proc.stdin.write(im.tobytes())
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait():raise RuntimeError("Encoder failure")
        if proc:
            path=dest/(uid+".mp4");temp.replace(path)
            dump(dest/(uid+".json"),dict(id=uid,sha256=digest(path),fps=25,frames=len(ids),poster=int(hero),
                 physics_step=ids,rate=speeds,proof=v.e["replay"]))
        print("Rendered",uid,"frames",len(ids),"preview" if preview else "video",flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("names",nargs="+")
    cli.add_argument("--preview",action="store_true");args=cli.parse_args()
    for uid in args.names:film(uid,args.preview)
