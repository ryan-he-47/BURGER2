"""Grip and force evidence. Downsampling affects only the browser graphics."""
import numpy as np
from PIL import Image,ImageDraw
from experiment import DEST, read
from movie import font
from sheet import ORDER,NAMES

def load_curves(tag):
    with np.load(DEST/"episodes"/tag/"grip.npz",allow_pickle=False) as f:return dict(f)

def trace_stats(f,field,threshold):
    a=f[field]
    t0=int(f["first_step"])
    bad=np.flatnonzero(a>threshold)
    dt=float(f["dt_s"])
    return dict(threshold=threshold,max_value=float(a.max()),
                peak_s=(t0+int(np.argmax(a)))*dt,
                first_s=(t0+int(bad[0]))*dt if len(bad) else None,above_ms=round(len(bad)*dt*1000))

def display_curves(f):
    fields=["shift_mm","parked_shift_mm","grip_mm","angle_deg","parked_angle_deg","tip_N","com_mm"]
    limits=dict(shift_mm=3.,angle_deg=4.,tip_N=1.6,parked_shift_mm=3.,parked_angle_deg=4.)
    dt=float(f["dt_s"])
    ids=np.arange(0,len(f["tip_N"]),25)
    stats={k:trace_stats(f,k,v) for k,v in limits.items()}
    return dict(start_s=int(f["first_step"])*dt,stop_s=int(f["stop_step"])*dt,
                write_s=[int(f[k])*dt for k in ("write_begin_step","write_stop_step")],
                stride_s=25*dt,fields=fields,stats=stats,
                values={k:np.maximum.reduceat(f[k],ids).round(4).tolist() for k in fields})

def draw_summary():
    # Shared time and displacement axes. The line ends at the last sample before opening.
    im=Image.new("RGB",(1730,1540),"#f5f6f3")
    d=ImageDraw.Draw(im)
    ink="#0f465a";orange="#ce6e21";muted="#476271";red="#b0364a";grey="#96a4a3";dark="#112b3b"
    def txt(x,y,value,size=20,colour=dark,weight="regular",anchor="lm"):
        d.text((x,y),value,font=font(size,weight),fill=colour,anchor=anchor)
    txt(50,40,"BURGER2     /     GPT-6.3 ASTRA     /     HOLDER DIAGNOSTIC",19,"#137268","bold")
    txt(48,95,"Bottle motion relative to the gripper",44,dark,"bold")
    txt(50,148,"Each pair uses the same timed holder commands. The pen stays in its initial pose during the control replay.",23,muted)
    for x,colour,title in [(50,ink,"Drawing"),(243,orange,"Pen parked"),(481,red,"3 mm shift limit"),(764,grey,"Nominal grasp point while drawing")]:
        d.line((x,194,x+42,194),fill=colour,width=5)
        txt(x+54,194,title,20,muted,"bold")
    txt(1676,194,"Shared axes    /    mm and simulation seconds",18,muted,anchor="rm")
    for i,name in enumerate(ORDER):
        f=load_curves("manual_"+name)
        dt=float(f["dt_s"])
        top=228+305*(i//2);left=50+829*(i%2)
        d.rounded_rectangle((left,top,left+799,top+284),14,fill="white",outline="#d6e2df",width=2)
        txt(left+20,top+31,NAMES[name],23,dark,"bold")
        peak=float(f["shift_mm"].max());rest=float(f["parked_shift_mm"].max())
        txt(left+778,top+31,f"Peaks   {peak:.2f} / {rest:.2f} mm",18,muted,"mono","rm")
        x=lambda t:left+57+706*t/145
        y=lambda v:top+241-25.7*v
        for sec in (0,30,60,90,120,145):
            d.line((x(sec),y(0),x(sec),y(7)),fill="#e5edec",width=2)
            txt(x(sec),top+260,str(sec),16,muted,"mono","mm")
        for val in (0,3,6):
            d.line((x(0),y(val),x(145),y(val)),fill="#d4dedc",width=2)
            txt(left+37,y(val),str(val),17,red if val==3 else muted,"mono","rm")
        for j in range(0,706,13):
            d.line((x(0)+j,y(3),x(0)+j+7,y(3)),fill=red,width=2)
        for field,c,w in [("grip_mm",grey,3),("parked_shift_mm",orange,4),("shift_mm",ink,4)]:
            values=f[field]
            # Keep extrema in time order. Neither trajectory continues beyond hand opening.
            samples=np.arange(0,len(values),40)
            indices=[0]
            for j in samples:
                lo=j+np.argmin(values[j:j+40]);hi=j+np.argmax(values[j:j+40])
                indices.extend([min(lo,hi),max(lo,hi)])
            indices.append(len(values)-1)
            k=np.array(indices)
            points=list(zip(x((k+int(f["first_step"]))*dt),y(values[k])))
            d.line(points,fill=c,width=w,joint="curve")
            if field=="shift_mm":
                past=np.flatnonzero(values>3.)
                if len(past):
                    t=(int(f["first_step"])+past[0])*dt
                    xx=x(t)
                    d.ellipse((xx-6,y(3)-6,xx+6,y(3)+6),fill=red,outline="white",width=1)
    txt(50,1470,"Shift tracks the bottle chart origin from the last clamp sample until the gripper opens. A dot marks the first 3 mm violation while drawing or returning.",19,muted)
    txt(50,1505,"The grey trace follows a different point on the same rigid body. Rotation around the grip can move the chart origin considerably farther.",19,muted)
    im.save(DEST/"grip-motion.png",optimize=True)

if __name__=="__main__":draw_summary()
