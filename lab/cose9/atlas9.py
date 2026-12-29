"""Draw the stored curves. Never infer missing strokes or smooth the paths."""
from c9data import *
from PIL import Image,ImageDraw,ImageFont

FONT=Path("C:/Windows/Fonts")
def face(n,bold=False):
    name="segoeuib.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype(str(FONT/name if (FONT/name).exists() else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),n)

def place_vec(draw,d,rect,color="#143440",w=4):
    x,y,width,height=rect
    xy=np.concatenate(d)
    ctr=(xy.max(0)+xy.min(0))/2
    scale=min(np.array([width,height])/np.maximum(1e-6,np.ptp(xy,axis=0)))
    for s in d:
        coords=(s-ctr)*scale+[x+width/2,y+height/2]
        draw.line([tuple(p) for p in coords],fill=color,width=w,joint="curve")

def matrix():
    rows=lines(OUT/"samples.jsonl")
    samples=unpack(OUT/"samples.npz")
    prompts=unpack(OUT/"prompts.npz")
    ink="#143440"
    w=2400; h=2620
    im=Image.new("RGB",(w,h),"#f8f7f3")
    p=ImageDraw.Draw(im)
    p.text((70,40),"One handwritten cue, six decoders",font=face(62,True),fill=ink)
    p.text((70,130),"First sample per class   /   Training median sets the stroke count   /   270,000 steps",font=face(33),fill="#466169")
    names=["Prompt","Greedy","Density mode","T = 0.35","T = 0.50","T = 0.75","T = 1.00"]
    for j,name in enumerate(names):
        p.text((217+328*j,227),name,font=face(34,True),fill=ink,anchor="mm")
    for i,c in enumerate(CATS):
        y=270+i*252
        r=next(x for x in rows if x["category"]==c)
        x=217
        p.text((x,y+54),c.capitalize(),font=face(36,True),fill=ink,anchor="mm")
        place_vec(p,prompts[r["prompt_index"]],(x-119,y+90,238,64),"#047c76",5)
        p.text((x,y+189),f'{r["stroke_budget"]} strokes',font=face(26),fill="#466169",anchor="mm")
        for j,mode in enumerate(MODES):
            r=next(x for x in rows if x["category"]==c and x["mode"]==mode and x["sample_in_class"]==0)
            x=217+328*(j+1)
            p.rounded_rectangle((x-157,y,x+157,y+238),radius=10,fill="white")
            place_vec(p,samples[r["index"]],(x-125,y+25,250,185),ink,5)
    p.text((70,h-54),"BURGER2    /    Predicted stroke vectors only. The prompt stays outside the drawing.",font=face(26),fill="#466169")
    im.save(OUT/"decoders.png",optimize=True)

if __name__=="__main__":
    matrix()
