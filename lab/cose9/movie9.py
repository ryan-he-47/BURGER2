"""Instrumented MuJoCo replay. Positions and deposits come only from the verified episode."""
from c9data import *
from station9 import RUN
from atlas9 import place_vec
from observe import Session
from movie import BG,TEXT,AQUA,PANEL,MUTED,AMBER,STAGES,PHASE,label,font,encode_cmd
from rig import DT,SUB
from paths import PHASES, DRAW
from view import ReplayView,set_cam
from PIL import Image, ImageDraw, ImageOps
import mujoco as mj
import subprocess

DEST=OUT/"film"
class Display:
    def __init__(self,v):
        self.v=v
        v.rendered=0
        v.isolated=mj.MjvOption()
        v.isolated.geomgroup[:]=0
        v.isolated.geomgroup[4]=1
        self.n=len(v.a["fn"])
        e=v.entry
        req=next(r for r in lines(RUN/"requests.jsonl") if r["id"]==e["id"])
        parent=meta(RUN/e["files"]["source"])
        row=lines(OUT/"samples.jsonl")[req["source_index"]]
        assert parent["key_id"]==row["id"]==req["source"]
        prompt=unpack(OUT/"prompts.npz")[row["prompt_index"]]
        xy=[np.array(s) for s in parent["xy"]]
        self.blank=im=Image.new("RGB",(1600,900),BG)
        d=ImageDraw.Draw(im)
        self.count=len(xy)
        label(d,(36,28),"BURGER2    /    FROM HANDWRITING TO CONTACT",17,AQUA,"bold")
        label(d,(35,71),req["instruction"],33,TEXT,"bold")
        label(d,(1560,28),"MuJoCo    /    3× playback",19,MUTED,"regular","rm")
        label(d,(1560,71),"Verified action replay",22,AQUA,"bold","rm")
        for a,b in [(36,258),(273,508),(523,774),(790,1564)]:
            d.rounded_rectangle((a,644,b,853),14,fill=PANEL)
        for x,y in [(147,"Handwritten cue"),(390,"Predicted sketch"),(648,"Ink so far")]:
            label(d,(x,676),y,20,TEXT,"bold","mm")
        place_vec(d,prompt,(64,725,166,68),AQUA,4)
        place_vec(d,xy,(301,701,178,127),TEXT,3)
        label(d,(820,678),"PHASE",15,MUTED,"bold")
        label(d,(1533,678),"SIM TIME",15,MUTED,"bold","rm")
        label(d,(820,777),"PEN FORCE",15,MUTED,"bold")
        t=row["temperature"]
        method=row["mode"].capitalize() if t is None else f"T = {t:.2f}"
        label(d,(38,875),f"ST checkpoint 270k    /    {method}    /    {len(xy)} strokes fixed by training median    /    Motion planner with force feedback",16,MUTED)
        label(d,(1560,875),"500 Hz physics    /    20 Hz targets",16,MUTED,"bold","rm")
        d.line((1004,826,1531,826),fill="#57707f",width=1)
        d.line((1004,777,1531,777),fill="#405766",width=1)

    def frame(self,i):
        v=self.v
        im=self.blank.copy()
        d=ImageDraw.Draw(im)
        j=i//SUB
        stage=v.plan["stage"][j]
        phase=STAGES.get(stage,str(stage).replace("_"," ").capitalize())
        if stage=="write":
            part=v.entry["parts"][v.plan["stroke"][j]]
            phase=PHASE[PHASES[v.plan["phase"][j]]]+f'   /   Stroke {part["source_stroke"]+1} of {self.count}'
        main=v.render(i,"wide")
        patch=ReplayView.render(v,i,"patch")
        macro=stage in {"write","unwind"}
        inspect=stage in {"restored","retreat","open","land"}
        if inspect:
            second=patch
            title="Surface inspection"
        elif macro:
            t=v.poses["T_WO"][i]
            set_cam(v.m,"overview",t[:3,3],t[:3,:3]@np.array([.107,0,.123]),t[:3,1],14)
            second=v.render(i,"tracking")
            title="Pen and surface"
        else:
            second=v.render(i,"hands")
            title="Grasp camera"
        for l,w,plot,txt in [(36,896,main,"Same-side station"),(949,615,second,title)]:
            im.paste(ImageOps.fit(plot,(w,513),method=Image.Resampling.LANCZOS),(l,111))
            d.rounded_rectangle((l+14,125,l+44+font(17,"bold").getlength(txt),159),8,fill=BG)
            label(d,(l+29,141),txt,17,TEXT,"bold")
        w,h=patch.size
        crop=patch.crop((w//2-195,h//2-140,w//2+195,h//2+140))
        im.paste(ImageOps.fit(crop,(192,138),method=Image.Resampling.LANCZOS),(552,698))
        label(d,(820,717),phase,26,AQUA,"bold")
        label(d,(1533,717),f"{i*DT:05.2f} s",25,TEXT,"mono","rm")
        label(d,(820,813),f'{v.a["fn"][i]:.2f} N',26,AMBER,"mono")
        t=np.unique(np.r_[np.arange(0,i,max(1,self.n//1800)),i])
        pts=np.c_[1004+t*527/self.n,826-49*np.minimum(1.45,v.a["fn"][t])]
        if len(t)>1:
            d.line([tuple(q) for q in pts],width=3,fill=AMBER)
        last=pts[-1]
        d.ellipse((*list(last-4),*list(last+4)),fill=AMBER)
        return im

def run(eid,preview):
    e=meta(RUN/"episodes"/eid/"entry.json")
    assert e["accepted"] and e["replay"]["verified"]
    DEST.mkdir(exist_ok=True)
    with Session(RUN,e,912,548) as view:
        panel=Display(view)
        frames=list(range(0,panel.n,60))
        draw=np.flatnonzero(view.plan["phase"]==DRAW)
        cover=round(draw[int(.94*len(draw))]*SUB/60)
        tmp=DEST/(eid+".part.mp4")
        proc=None if preview else subprocess.Popen(encode_cmd(tmp,1600,900,25,17),stdin=subprocess.PIPE)
        try:
            for k,i in enumerate(frames):
                if not proc and k not in (0,cover,len(frames)-1):
                    continue
                pic=panel.frame(i)
                if k in (0,cover,len(frames)-1):
                    pic.save(DEST/(eid+("_before" if k==0 else "" if k==cover else "_after")+".png"))
                if proc:
                    proc.stdin.write(pic.tobytes())
                if k%100==0:
                    print(eid,k,len(frames))
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("encode failed")
        if proc:
            tmp.replace(DEST/(eid+".mp4"))
            dump(DEST/(eid+".json"),dict(episode=eid,source_id=e["source_id"],frames=len(frames),
                fps=25,stride=60,dt_seconds=DT,speed=3,poster_frame=cover,proof=e["replay"],
                sha256=filehash(DEST/(eid+".mp4")),ink="Only contacts earlier than the displayed physics step.",
                display="Tracking and surface views use logged poses. Inspection hides the arms. Target and cue are annotations."))
if __name__=="__main__":
    run(sys.argv[1],"preview" in sys.argv)
