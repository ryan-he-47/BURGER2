"""Orthographic readout of actual deposited contact dots. No sketch or target overlay."""
import argparse, json, hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import mujoco as mj
from paths import TOP
from scan_camera import ScanView
from scan_run import load_episode
from build import OUT,OBJECTS,SIZES,POS,Patch,write_json,model
N=352
FOV=.044

def view_rgb(view,renderer,ink=True):
    cam=view.camera("detail")
    cam.elevation=-90
    cam.lookat[:]=TOP
    view.camera_rgb(renderer,cam,inspection=True,show_ink=ink)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
    for eye in renderer.scene.camera:
        eye.orthographic=1
        eye.frustum_bottom,eye.frustum_top=-FOV/2,FOV/2
        eye.frustum_center=0
        eye.frustum_width=0
        eye.pos[:]=TOP+[0.,0.,cam.distance]
    return renderer.render().copy()

def framed(rgb,p):
    a=Image.fromarray(rgb)
    d=ImageDraw.Draw(a)
    lo=int(round(N*(1-p.span/FOV)/2))
    hi=N-1-lo
    d.rectangle((lo,lo,hi,hi),outline="#178585",width=2)
    for x in (lo,hi):
        for y in (lo,hi):
            d.line((x+(18 if x==lo else -18),y,x,y,x,y+(18 if y==lo else -18)),fill="#045363",width=4)
    return a

def render(root,asset,limit):
    p=Patch(asset)
    rows=json.loads((root/f"{asset}.json").read_text(encoding="utf8"))["episodes"]
    v=ScanView(load_episode(root/"episodes"/rows[0]["id"]),p,width=N,height=N)
    v.m.geom_group[v.m.geom_group==1]=2
    v.m.geom_group[v.skin]=1
    v.m.site_rgba[:,3]=0
    v.d=mj.MjData(v.m)
    v.d.qpos[:]=load_episode(root/"episodes"/rows[0]["id"])["qpos"][0]
    mj.mj_forward(v.m,v.d)
    measurements=[]
    with mj.Renderer(v.m,height=N,width=N,max_geom=12000) as r:
        blank=view_rgb(v,r,False)
        framed(blank,p).save(root/f"guide_{asset}.png")
        for row in rows[:limit]:
            folder=root/"episodes"/row["id"]
            run=load_episode(folder)
            v.dots.clear()
            v.d.qpos[:]=run["final_qpos"]
            mj.mj_forward(v.m,v.d)
            for pt in run["contact_world"][run["mark"]]: v.deposit(pt)
            rgb=view_rgb(v,r)
            framed(rgb,p).save(folder/"readout.png")
            mask=np.max(np.abs(rgb.astype(int)-blank),axis=-1)>50
            y,x=np.where(mask)
            mm=1000*FOV/N
            mid=np.array([(x.min()+x.max()+1-N)/2,(N-1-y.min()-y.max())/2])*mm
            span=(max(np.ptp(x),np.ptp(y))+1)*mm
            pos=min(POS,key=lambda k:np.linalg.norm(mid-POS[k]*p.span*1000))
            # Dot diameter is 1.04 mm in the renderer. Raw width retained too.
            size=min(SIZES,key=lambda k:abs(span-1.04-SIZES[k]*p.span*1000))
            actual=row["layout"]
            err=np.linalg.norm(mid-[actual["cx_mm"],actual["cy_mm"]])
            measurements.append(dict(id=row["id"],pos=pos,size=size,center_mm=mid.tolist(),
                center_delta_mm=float(err),visible_width_mm=float(span),ink_pixels=len(y),
                span_delta_mm=abs(float(span)-1.04-actual["long_side_mm"]),
                hit=bool(pos==row["position"] and size==row["size"])))
        np.testing.assert_array_equal(blank,view_rgb(v,r,False))
    model.cache_clear()
    return measurements

def plate(root):
    W=238
    sheet=Image.new("RGB",(6*W+7*12,2*3*W+240),"#f8f7f3")
    d=ImageDraw.Draw(sheet)
    def caption(x,y,s,size,bold=False):
        font=ImageFont.truetype("C:/Windows/Fonts/"+("segoeuib" if bold else "segoeui")+".ttf",size)
        d.text((x,y),s,font=font,fill="#113e45")
    caption(18,9,"Surface drawing   /   Same object and stroke source, different instructions",32,True)
    caption(18,60,"Position changes across the top half.   Size changes along each row in the bottom half.   Frames indicate the same 36 mm workspace.",20)
    for col,(a,cat) in enumerate((("bottle","fish"),("ycb_apple","smiley"))):
        left=12+3*col*(W+12)
        caption(left,101,("Bottle    /    fish","Apple    /    smiley face")[col],24,True)
        for half in (0,1):
            for i in range(9):
                x,y=i%3,i//3
                pos=6-3*y+x if not half else [6,4,2][y]
                size="medium" if not half else tuple(SIZES)[x]
                src=root/"episodes"/f"{a}_{cat}_{size}_{pos}"/"readout.png"
                px=left+x*(W+12)
                py=145+half*(W*3+67)+y*(W+8)
                if half and y==0:caption(px,py-36,size,22,True)
                with Image.open(src) as im:sheet.paste(im.resize((W,W),Image.Resampling.LANCZOS),(px,py))
    sheet.save(root/"layout.png")
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--profile",choices=("initial","slow"),default="slow")
    ap.add_argument("--limit",type=int,default=54)
    args=ap.parse_args()
    root=OUT if args.profile=="initial" else OUT/args.profile
    samples=sum([render(root,a,args.limit) for a in OBJECTS],[])
    stat=dict(n=len(samples),hit=sum(a["hit"] for a in samples),
              max_center_delta_mm=max(a["center_delta_mm"] for a in samples),
              max_span_delta_mm=max(a["span_delta_mm"] for a in samples))
    print(stat)
    if args.limit==54:
        write_json(root/"visual.json",dict(**stat,samples=samples))
        plate(root)
    else:print(samples[:1])
