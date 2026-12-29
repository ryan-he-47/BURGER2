"""Measure the first resumed contact burst for every interruption. Post-hoc analysis."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from movie import font
from verify import arrays,read
from xyz_spec import OUT,dump

def measurements(folder,e):
    z=arrays(folder/"ink.npz")
    f=arrays(folder/"sensors.npz")["normal_N"]
    tags=arrays(folder/"trace.npz")
    phases=np.repeat(tags["stage"],tags["executed_steps"])
    ids=z["physics_step"]
    p=z["contact_O"]*1000
    s=e["step"]
    k=int(np.searchsorted(ids,s))
    assert ids[k]==s
    c=read(folder/"calls.json")
    first=e["first_ink_later_step"]
    info=dict(id=folder.name,call=e["call"],step=s,trigger_N=float(f[s]),peak_N=float(f[s:e["end_step"]].max()),
        peak_lag_ms=2*int(np.argmax(f[s:e["end_step"]])),time_above_limit_ms=e["duration_above_ms"],
        first_ink_gap_mm=e["first_ink_gap_mm"],first_ink_later_call=e["first_ink_later_move_call"],
        safety_ink_ms=int((f[s+1:e["end_step"]]>=.15).sum()*2),free=e["free"])
    seq=c[e["call"]-1]
    if seq["name"]=="move":
        info.update(vertices=len(seq["arguments"]["points"]),interrupted_waypoint=e["waypoint"],speed_mm_s=seq["arguments"]["speed_mm_s"])
    before=k
    while before>0 and ids[before-1]+1==ids[before] and phases[ids[before-1]]=="move":before-=1
    info.update(prior_burst_ms=(k+1-before)*2,
        max_displacement_before_mm=float(np.linalg.norm(p[before:k+1]-p[k],axis=1).max()))
    if first is None:return info
    b=int(np.searchsorted(ids,first))
    assert ids[b]==first
    end=b+1
    while end<len(ids) and ids[end]==ids[end-1]+1 and phases[ids[end]]=="move":end+=1
    distance=np.linalg.norm(p[b:end]-p[k],axis=1)
    nearest=b+int(np.argmin(distance))
    post=c[e["first_ink_later_move_call"]-1]
    info.update(recontact_delay_s=.002*(first-s),next_speed_mm_s=post["arguments"]["speed_mm_s"],
                next_burst_ms=(end-b)*2,nearest_step=int(ids[nearest]),
                closest_in_first_burst_mm=float(distance.min()),max_displacement_after_mm=float(distance.max()))
    # Local secant directions. Walk backwards or forwards in contiguous time
    # until the 3D displacement first reaches the chosen comparison radius.
    secants=[]
    for d in [1,2,3]:
        left=np.flatnonzero(np.linalg.norm(p[before:k]-p[k],axis=1)>=d)
        right=np.flatnonzero(np.linalg.norm(p[b:end]-p[b],axis=1)>=d)
        if not len(left) or not len(right):continue
        i=before+left[-1];j=b+right[0]
        v,w=p[k]-p[i],p[j]-p[b]
        angle=float(np.degrees(np.arccos(np.clip(v@w/np.linalg.norm(v)/np.linalg.norm(w),-1,1))))
        secants.append(dict(chord_mm=d,prior_step=int(ids[i]),later_step=int(ids[j]),angle_deg=angle))
    info["local_secants"]=secants
    return info

def figure(folder,r,out):
    z=arrays(folder/"ink.npz")
    f=arrays(folder/"sensors.npz")["normal_N"]
    c=read(folder/"calls.json")
    idx=z["physics_step"];uv=z["uv"]*1000
    s=r["step"];i=c[14];j=c[15]
    assert r["id"]=="peaks" and r["call"]==15 and r["first_ink_later_call"]==16
    assert i["call"]==15 and j["call"]==16
    a=i["begin_step"];b=i["end_step"];end=j["end_step"]
    first=int(idx[np.flatnonzero(idx>=b)[0]])
    assert first==read(folder/"entry.json")["trips"][1]["first_ink_later_step"]
    navy="#152f43";mint="#007565";brick="#a53832";orange="#c0551a";paper="#f2f5f3";grey="#4b6473"
    im=Image.new("RGB",(1600,1130),paper);d=ImageDraw.Draw(im)
    def label(x,y,t,size=23,color=navy,face="regular",anchor="lm"):
        d.text((x,y),t,font=font(size,face),fill=color,anchor=anchor)
    d.rectangle((0,0,1600,147),fill=navy)
    label(52,34,"BURGER2     /     SIMULATION     /     WORLD XYZ     /     MOUNTAINS     /     CALLS 15–16",19,"#8ce4cf","bold")
    label(49,93,"Astra resumed the right slope after an automatic lift",45,"white","bold")
    for box in [(42,176,828,624),(847,176,1558,624),(42,645,1558,1044)]:
        d.rounded_rectangle(box,16,fill="white",outline="#d9e5e4",width=2)
    label(70,215,"Ink on the bottle",27,navy,"bold")
    label(70,254,"All strokes unwrapped after the trial",21,grey)
    label(873,215,"At the interruption",27,navy,"bold")
    label(873,254,"Detail of the same ink centre lines",21,grey)
    k=np.searchsorted(idx,s);q=np.searchsorted(idx,first)
    def crosshair(point,colour):
        x,y=point;d.ellipse((x-8,y-8,x+8,y+8),fill="white",outline=colour,width=4)
    for box,scale,mid,detail in [((66,277,804,546),6.12,np.array([0.,0.]),False),
                                  ((879,281,1529,546),74.,np.array([54.,-8.9]),True)]:
        w=box[2]-box[0];h=box[3]-box[1]
        origin=np.array([w/2,h/2])
        coords=(uv-mid)*[scale,-scale]+origin
        tile=Image.new("RGB",(w,h),"#f8f9f5");pen=ImageDraw.Draw(tile)
        grid=1 if detail else 10
        for x in np.arange((origin[0]-mid[0]*scale)%(grid*scale),w,grid*scale):
            pen.line((x,0,x,h),fill="#e2e9e5")
        for y in np.arange((origin[1]+mid[1]*scale)%(grid*scale),h,grid*scale):
            pen.line((0,y,w,y),fill="#e2e9e5")
        for mask,col in [((idx<a)|(idx>=end),"#7b8c99"),((idx>=a)&(idx<=s),navy),((idx>s)&(idx<b),orange),((idx>=b)&(idx<end),mint)]:
            sl=np.flatnonzero(mask)
            for part in np.split(sl,np.flatnonzero(np.diff(idx[sl])>1)+1):
                if len(part)>1:pen.line([tuple(v) for v in coords[part]],fill=col,width=5 if detail else 4,joint="curve")
        im.paste(tile,box[:2])
        if detail:
            x,y=coords[q]+box[:2]
            d.line((x-8,y-6,x-73,y-25,x-194,y-25),fill=mint,width=2)
            label(x-133,y-43,"First new ink",19,mint,"bold","mm")
            crosshair((x,y),mint)
            x,y=coords[k]+box[:2]
            d.line((x+7,y-7,x+54,y-47,x+190,y-47),fill=brick,width=2)
            label(x+113,y-67,"Trip point",19,brick,"bold","mm")
            crosshair((x,y),brick)
            label(901,520,"1 mm grid",17,grey)
        else:
            x,y=coords[k]+box[:2]
            d.rectangle((x-30,y-16,x+30,y+21),outline=brick,width=3)
    label(68,582,"Call 15 before the trip",20,navy,"bold")
    label(333,582,"Call 16 after replanning",20,mint,"bold")
    label(873,582,f'New ink began {r["first_ink_gap_mm"]:.2f} mm away and passed within {r["closest_in_first_burst_mm"]:.2f} mm.',21,navy,"bold")
    label(70,687,"Measured normal force",27,navy,"bold")
    label(1529,687,"500 Hz record   /   model received 5 Hz means and peaks",20,grey,"regular","rm")
    x0,x1=151,1510;y0,y1=743,922
    X=lambda n:x0+(x1-x0)*(n-a)/(end-a)
    Y=lambda force:y1-(y1-y0)*force/2.1
    d.rectangle((X(s),y0,X(b),y1),fill="#fce6da")
    for val in [0,.8,1.6]:
        col=brick if val==1.6 else grey
        label(131,Y(val),f"{val:.1f} N",18,col,"mono","rm")
        d.line((x0,Y(val),x1,Y(val)),fill="#c36862" if val==1.6 else "#d9e5e4",width=2)
    for start,stop,col in [(a,s+1,navy),(s,b,orange),(b,end,mint)]:
        d.line([(X(n),Y(f[n])) for n in range(start,stop)],fill=col,width=4)
    for n,t in [(a,"0 s"),(s,""),(b,""),(end,f"{(end-a)*.002:.2f} s")]:
        d.line((X(n),y0,X(n),y1+6),fill=grey,width=2)
        if t:label(X(n),950,t,18,grey,"mono","mm")
    label((X(s)+X(b))/2,949,"Lift",18,orange,"bold","mm")
    label((x0+X(s))/2,949,"Call 15    /    12 mm/s",18,navy,"bold","mm")
    label((X(b)+x1)/2,949,"Call 16    /    7 mm/s",18,mint,"bold","mm")
    label(X(s)+22,722,f'Peak {r["peak_N"]:.3f} N',18,brick,"bold")
    label(72,1001,"The guard stopped the 12th of 14 targets. The next call submitted five new positions after the 12 mm lift.",22,navy)
    label(51,1081,"Distances use 3D contacts in the bottle frame. The replay diagrams were unavailable to the agent.",21,grey)
    im.save(out/"recovery.png",optimize=True)

def main():
    rows=[]
    for t in read(OUT/"interruptions.json"):
        folder=OUT/"evidence"/t["id"]
        s=measurements(folder,t)
        rows.append(s)
        if t["id"]=="peaks" and t["call"]==15:figure(folder,s,OUT)
    dump(OUT/"audit/recovery.json",dict(note="Additional descriptive measurements. Direction uses contiguous ink before the trigger and after first later commanded ink, measured in the object frame. Secant comparisons are omitted when either burst is too short.",events=rows))
    print("Measured",len(rows),"interruptions.")
if __name__=="__main__":main()
