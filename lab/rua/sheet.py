"""Static alternative to the explorer. Every pixel of the traces comes from measured contacts."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from experiment import DEST,CASES,read
from movie import font

NAMES={"eight":"Infinity sign","fish_right":"Fish swimming right","fish_left":"Fish swimming left",
       "train_left":"Steam train facing left","train_right":"Steam train facing right","peaks":"Mountain panorama",
       "cue_01":"Green light  /  swim right","cue_02":"Red light  /  swim left"}
ORDER=["eight","peaks","fish_right","fish_left","train_left","train_right","cue_01","cue_02"]

def panel(name,mode="manual",width=810):
    folder=DEST/"episodes"/(mode+"_"+name)
    entry=read(folder/"entry.json")
    with np.load(folder/"ink.npz") as f:points=f["uv"]*1000
    scale=3
    size=(width,round(width/3.08))
    bg=Image.new("RGB",tuple(s*scale for s in size),"#f6f5ef")
    draw=ImageDraw.Draw(bg)
    pt=width/128*scale
    where=np.array(bg.size)/2
    for pos in range(-60,61,10):
        x=where[0]+pos*pt
        draw.line((x,0,x,bg.height),fill="#e7e8df",width=scale)
    for pos in range(-20,21,10):
        y=where[1]+pos*pt
        draw.line((0,y,bg.width,y),fill="#e7e8df",width=scale)
    radius=pt*.46
    for x,y in points*np.array([pt,-pt])+where:
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill="#133467")
    return bg.resize(size,Image.Resampling.LANCZOS)

def sheet(folder=DEST,mode="manual"):
    names=[n for n in ORDER if (DEST/"episodes"/(mode+"_"+n)/"entry.json").exists()]
    imgs=[panel(n,mode) for n in names]
    w,h=imgs[0].size
    width=2*w+108
    step=85+h
    im=Image.new("RGB",(width,197+step*((len(imgs)+1)//2)+100),"#0f2231")
    draw=ImageDraw.Draw(im)
    def text(x,y,m,size,color="#f6f5ef",weight="regular",anchor="lm"):
        draw.text((x,y),m,fill=color,font=font(size,weight),anchor=anchor)
    text(40,40,"BURGER2     /     GPT-6.3 ASTRA     /     BIMANUAL SIMULATION",21,"#8ae1ce","bold")
    text(38,104,"What the pen left on the bottle",49,weight="bold")
    text(40,162,"One independent session per instruction. Ink samples are unwrapped at equal scale. The grid spacing is 10 mm.",24,"#bed1da")
    for i,(n,snap) in enumerate(zip(names,imgs)):
        mx=40+(w+28)*(i%2)
        my=200+step*(i//2)
        e=read(DEST/"episodes"/(mode+"_"+n)/"entry.json")
        b=e["metrics"]["ink_box"]
        text(mx,my+30,NAMES[n],26,weight="bold")
        text(mx+w,my+31,f'{b["width_mm"]:.1f} × {b["height_mm"]:.1f} mm' if b else "No marks",21,"#b6c9d0","mono","rm")
        im.paste(snap,(mx,my+60))
    text(40,im.height-64,"Ink records contacts at or above 0.15 N. A readable drawing can still fail a physical check.",24,"#b9ccd6")
    text(40,im.height-26,"Target 112 × 34 mm     /     Rigid GSO bottle     /     500 Hz contact log     /     Simulation only",21,"#8ae1ce","bold")
    folder.mkdir(exist_ok=True,parents=True)
    im.save(folder/"contact-sheet.png",optimize=True)

def signals():
    frame=Image.new("RGB",(1536,814),"#0f2231")
    d=ImageDraw.Draw(frame)
    def txt(x,y,v,size=21,color="#e7f3f5",weight="regular"):
        d.text((x,y),v,font=font(size,weight),fill=color,anchor="lm")
    txt(38,38,"BURGER2    /    GPT-6.3 ASTRA    /    MATCHED VISUAL TRIALS",19,"#8ae1ce","bold")
    txt(36,92,"The same instruction, two different signals",44,weight="bold")
    txt(38,143,"After pickup, draw a fish facing right for green or left for red. Both sessions start from the same three camera images.",23,"#c0d2db")
    for x,title in [(38,"Before pickup"),(374,"After pickup"),(710,"Final ink in bottle coordinates")]:
        txt(x,193,title,23,weight="bold")
    for i,name in enumerate(("cue_01","cue_02")):
        y=221+i*275
        f=DEST/"evidence"/("manual_"+name)
        for x,call in [(38,1),(374,2)]:
            shot=Image.open(f/f"obs_{call:02d}_head.png")
            assert shot.size==(320,240)
            frame.paste(shot,(x,y))
        frame.paste(panel(name,width=740),(710,y))
    txt(38,779,"Original scene camera frames  /  10 mm grid  /  Independent sessions  /  Physical checks are reported separately.",21,"#a4cec9")
    frame.save(DEST/"signal-pair.png",optimize=True)

if __name__=="__main__":sheet()
