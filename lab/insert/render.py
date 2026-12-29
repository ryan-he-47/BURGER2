"""Instrumented real-time film of a checked 20 Hz command stream and 500 Hz contact log."""
from camera import *
from functools import lru_cache
from PIL import ImageDraw,ImageFont,ImageOps
import subprocess,shutil

BG="#101b26"; TXT="#f6f8f8"; LOW="#afc0cd"; TEAL="#69e6c9"
AMBER="#ffbd67"; GRID="#304558"; DIM="#1c2e3d"; RED="#ff7c73"
STAGE={"prefix":"Pick up the pack","stabilize":"Stabilize the grip","approach":"Bring the pen in",
       "align":"Align the tip","lower":"Lower the pen","touch":"Set the nib down",
       "contact":"Maintain contact","draw":"Draw on the pack","travel":"Move to the next stroke",
       "lift":"Lift the pen","retreat":"Withdraw the pen","park":"Prepare to resume",
       "suffix":"Resume the transfer","verify":"Check the basket"}
NAME={"heart":"heart","star":"star","generated-fish":"fish","st9-fish":"fish","st9-cat":"cat"}
LABELS=["Pick up","Draw","Place","Check"]
WIDTH,HEIGHT=1600,900

@lru_cache(None)
def font(n,w):
    fn=dict(regular="segoeui.ttf",bold="segoeuib.ttf",mono="CascadiaMono.ttf")[w]
    return ImageFont.truetype(str(Path(os.getenv("WINDIR","C:/Windows"))/"Fonts"/fn),n)

def text(draw,x,y,s,n=18,col=TXT,w="regular",anchor="lm"):
    draw.text((x,y),s,fill=col,font=font(n,w),anchor=anchor)

def cmd(out):
    exe=os.getenv("FFMPEG") or shutil.which("ffmpeg") or r"ffmpeg"
    return [exe,"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s",f"{WIDTH}x{HEIGHT}","-r","20","-i","pipe:0","-an","-c:v","libx264","-preset","veryfast",
        "-threads","3","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(out)]

class Compose:
    def __init__(self,v):
        self.v=v
        r,a,d=v.info,v.control,v.data
        self.n=len(a["phase"])
        self.times=np.array([0,r["cut"],r["cut"]+r["inserted"],self.n-v.c.finish,self.n])
        self.xp=lambda k:round(38+1524*k/self.n)
        self.contact=np.flatnonzero(d["n"]>=MIN_F)
        self.src=np.cumsum(a["source_index"]>=0)
        self.plot=d["n"].reshape(-1,SUB).max(1)
        self.marks=np.searchsorted(self.contact,np.arange(1,self.n+1)*SUB)
        self.ash=np.flatnonzero(a["phase"]=="align")[0]
        self.penend=np.flatnonzero(a["phase"]=="retreat")[0]
        self.blank=im=Image.new("RGB",(WIDTH,HEIGHT),BG)
        bar=ImageDraw.Draw(im)
        source_name={"heart":"SVG","star":"QUICK, DRAW!","generated-fish":"SAMPLED SKETCH",
                     "st9-cat":"ST 270K   /   T = 0.35","st9-fish":"ST 270K   /   GREEDY"}[r["category"]]
        text(bar,37,32,"BURGER2    /    CONTROLLER DEMONSTRATION    /    "+source_name,17,TEAL,"bold")
        text(bar,1563,32,f'LIBERO-Object   /   Demo {r["source_demo"]:02}     •     MuJoCo   1×',18,LOW,"regular","rm")
        label=NAME.get(r["category"],r["category"])
        text(bar,35,79,f"Pick up the cream cheese, draw a {label} on the pack, then put it in the basket.",33,TXT,"bold")
        bar.rectangle((1014,467,1563,717),fill=DIM)
        text(bar,1036,498,"PEN FORCE   ·   PEAK",15,LOW,"bold")
        text(bar,1461,498,"CONTACT MAP",15,LOW,"bold","mm")
        bar.line((1361,486,1361,696),fill=GRID,width=1)
        for y in (543,578,613):
            bar.line((1036,y,1338,y),fill=GRID,width=1)
        text(bar,1036,642,"OBJECT HEIGHT",14,LOW,"bold")
        text(bar,1214,642,"GRIP",14,LOW,"bold")
        text(bar,1364+96,692,f"{1000*v.c.width:g} mm target",15,LOW,"regular","mm")
        for i,lab in enumerate(LABELS):
            x0=self.xp(self.times[i])
            x1=self.xp(self.times[i+1])
            bar.rectangle((x0,810,x1-5,819),fill=GRID)
            text(bar,x0,849,lab,18,LOW,"bold")
        text(bar,1560,880,"Recorded contacts only    /    20 Hz commands    /    500 Hz physics",15,LOW,"regular","rm")

    def make(self,k):
        v=self.v
        a,d=v.control,v.data
        frame=(k+1)*SUB-1
        v.at(frame)
        phase=str(a["phase"][k])
        im=self.blank.copy()
        draw=ImageDraw.Draw(im)
        im.paste(v.photo("room"),(36,118))
        close=self.ash<=k<self.penend
        # The added wrist crosses the pack camera as it withdraws in the ST examples.
        # Hold the object-following view until the original carrying arm resumes.
        if v.info["category"].startswith("st9-") and self.ash<=k<self.times[2]:
            close=True
        # The close-up follows the simulated object. It does not replace or move any object.
        basket=(phase=="suffix" and a["action"][k,6]<0) or phase=="verify"
        detail=v.photo("basket",5 if v.c.side<0 else 0) if basket else v.photo("tool",0) if close else v.photo("hand")
        im.paste(detail.resize((550,344),Image.Resampling.LANCZOS),(1014,118))
        offset=1031
        draw.rounded_rectangle((offset,133,offset+(152 if close or basket else 137),164),radius=5,fill=BG)
        text(draw,offset+11,148,"BASKET VIEW" if basket else "TIP CLOSE-UP" if close else "PACK VIEW",15,TEAL,"bold")
        force=self.plot[k]
        text(draw,1339,499,f"{force:.3f} N",21,TEAL,"mono","rm")
        # Causal peak trace, one maximum per displayed control interval.
        points=[(1036+302*t/self.n,613-69*min(x/.55,1.)) for t,x in enumerate(self.plot[:k+1])]
        if len(points)>1:draw.line(points,fill=TEAL,width=3)
        x,y=points[-1]
        draw.ellipse((x-4,y-4,x+4,y+4),fill=TEAL)
        height=d["p"][frame,2]
        text(draw,1036,678,f"{height*1e3:.0f} mm",24,TXT,"mono")
        grip=(d["pad"][frame]>.002).sum()
        text(draw,1214,678,["No load","1 pad","2 pads"][grip],23,TEAL if grip==2 else LOW,"bold")
        # The contact map is made from unprojected simulation contact coordinates.
        chip=Image.new("RGB",(444,444),BG)
        g=ImageDraw.Draw(chip)
        for y0 in [74,222,370]:
            g.line((0,y0,444,y0),fill=DIM,width=2)
            g.line((y0,0,y0,444),fill=DIM,width=2)
        if self.marks[k]:
            actual=d["touch"][self.contact[:self.marks[k]],:2]
            xx,yy=actual.T
            xy=np.stack((v.c.center-xx,v.c.side*yy),axis=1)
            for p,q in np.round(222+xy*(343/v.c.width)).astype(int):
                g.ellipse((p-7,q-7,p+7,q+7),fill=AMBER)
        im.paste(chip.resize((148,148),Image.Resampling.LANCZOS),(1387,520))
        i=np.searchsorted(self.times,k,side="right")-1
        col=[TXT,TEAL,TXT,AMBER][i]
        main=STAGE[phase]
        if phase=="verify":main="Pack in basket" if a["inside"][k] else "Pack outside basket"
        text(draw,36,764,main,28,col,"bold")
        text(draw,775,764,f'Original commands   {self.src[k]} / {v.info["source_frames"]}',20,LOW,"regular","rm")
        text(draw,1030,764,f"Inserted   {min(max(k-v.info['cut']+1,0),v.info['inserted'])} / {v.info['inserted']}",20,LOW,"regular","rm")
        text(draw,1561,764,f"{(k+1)*H:05.2f} s   /   {self.n*H:.2f} s",21,TXT,"mono","rm")
        for j in range(i+1):
            x0=self.xp(self.times[j])
            x1=min(self.xp(k+1),self.xp(self.times[j+1])-5)
            if x1>x0:draw.rectangle((x0,810,x1,819),fill=[TXT,TEAL,TXT,AMBER][j])
        text(draw,self.xp(self.times[i]),849,LABELS[i],18,col,"bold")
        return im

def render(folder,name,proof=False):
    p=OUT/folder
    if not proof:
        verified=load(p/"replay.json")
        assert verified["peak_error"]<2e-7 and verified["sustained_all"]
        assert load(p/"entry.json")["metrics"]["pass_place"]
    dest=DIR/"review" if proof else OUT/"film"
    dest.mkdir(parents=True,exist_ok=True)
    film=Film(p)
    try:
        scene=Compose(film)
        phase=film.control["phase"]
        last=int(np.flatnonzero(phase=="draw")[-1])
        samples={0:"start",last:"draw",scene.penend+4:"detail",scene.n-1:"place"}
        out=dest/(name+".mp4")
        if proof:
            for k,v in samples.items():
                scene.make(k).save(dest/f"{name}_{v}.png")
            return
        tmp=dest/(name+".writing.mp4")
        with subprocess.Popen(cmd(tmp),stdin=subprocess.PIPE) as encoder:
            for k in range(scene.n):
                im=scene.make(k)
                if k in samples:im.save(dest/f"{name}_{samples[k]}.png")
                encoder.stdin.write(im.tobytes())
                if (k+1)%60==0:print("rendered",k+1,"/",scene.n,flush=True)
            encoder.stdin.close()
            if encoder.wait():raise RuntimeError("encoding failed")
        tmp.replace(out)
        np.savez_compressed(dest/(name+"_events.npz"),sample=np.arange(1,scene.n+1)*SUB-1,
                 deposits=film.ink,contacts_through_frame=scene.marks,force_peak=scene.plot)
        dump(dest/(name+".json"),dict(run=folder,fps=20,frames=scene.n,playback=1,
                 start_contact=int(scene.contact[0]),end_contact=int(scene.contact[-1]),
                 display_marks=len(film.ink),display_z_mm=[float(x*1e3) for x in [film.ink[:,3].min(),film.ink[:,3].max()]],
                 data_sha256=fingerprint(p/"actual.npz"),digest=fingerprint(out),
                 category=NAME[film.info["category"]],samples={v:int(k) for k,v in samples.items()}))
        print("saved",out,flush=True)
    finally:film.close()

if __name__=="__main__":render(sys.argv[1],sys.argv[2],"--proof" in sys.argv)
