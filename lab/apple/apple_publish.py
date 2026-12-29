"""Export an English offline record. Camera inputs and films stay visibly distinct."""
import csv,json,shutil,argparse
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
import numpy as np
from scipy.spatial import ConvexHull
from movie import font,label
from apple_spec import OUT,HERE,CACHE,CASES,TITLES,PLACES,read,dump
from apple_station import Apple
from apple_verify import arrays

def record(uid):
    src=OUT/"episodes"/uid;e=read(src/"entry.json")
    raw=CACHE/e["raw"]
    dest=OUT/"evidence"/uid;dest.mkdir(exist_ok=True,parents=True)
    calls=read(raw/"calls.json")
    skip=e.get("resume",{}).get("prefix_calls",0)
    assert e["replay"]["verified"] and e["source"]=="codex_chatgpt"
    for filename in ["prompt.txt","schema.json","params.json","calls.json","trace.npz","state.json","client.json"]+(["resume.json"] if skip else []):
        shutil.copyfile(raw/filename,dest/filename)
    for c in calls:
        for path in c["images"]:
            assert Path(path).name==path
            shutil.copyfile(raw/path,dest/path)
    for filename in ["sensors.npz","ink.npz","entry.json"]:shutil.copyfile(src/filename,dest/filename)
    m=e["metrics"]
    row=dict(id=uid,continuation=bool(skip),new_calls=len(calls)-skip,prefix_calls=skip,task=e["task"])
    row.update({k:v for k,v in m.items() if k!="collisions"})
    row.update(collision_pairs=" | ".join(m["collisions"]),**e["additional"])
    data=arrays(dest/"sensors.npz")
    n=len(data["normal_N"]);wet=data["normal_N"]>=.15
    change=np.flatnonzero(wet[1:]!=wet[:-1])+1
    steps=np.unique(np.r_[np.arange(0,n,10),change,change-1,[ev["step"] for ev in e["events"]],
                    [c["end_step"]-1 for c in calls if c["end_step"]],n-1].astype(int))
    def signal(a):return np.round(a[steps],3).tolist()
    frame=read(OUT/"films"/(uid+".json"))
    assert frame["proof"]==e["replay"]
    v=dict(id=uid,title=TITLES[e["task"]],row=row,instruction=e["instruction"],calls=calls,steps=steps.tolist(),
           rise=signal(data["com_mm"][:,2]-data["initial_com_mm"][2]),gap=signal(data["gap_mm"]),
           weak=signal(data["pad_N"].min(1)),force=signal(data["normal_N"]),stand=signal(data["base_N"]),
           frames=frame["physics_step"],statement=e["client"].get("final",""),events=e["events"])
    return row,v

def hand_panel(uid,verts):
    folder=OUT/"evidence"/uid
    s=arrays(folder/"sensors.npz")
    start=s["initial_com_mm"]
    calls=read(folder/"calls.json")
    stop=next((c["begin_step"] for c in calls if c["name"]=="move" and not c["error"]),len(s["hand_mm"]))
    paper=Image.new("RGB",(720,440),"#f5f6f3");d=ImageDraw.Draw(paper)
    def coord(v):
        return np.c_[360+2.23*(v[:,0]-481),222-2.23*(v[:,2]-201)]
    for z in [125,150,175,200,225,250,275]:
        y=222-2.23*(z-201)
        d.line((65,y,706,y),fill="#dce4e4",width=2)
        if z in [150,200,250]:label(d,(58,y),str(z),22,"#586d7c","mono","rm")
    for x in [400,425,450,475,500,525,550,575,600]:
        u=360+2.23*(x-481)
        d.line((u,9,u,422),fill="#dce4e4",width=2)
    hull=coord(verts+start)
    d.polygon([tuple(v) for v in hull],fill="#f5d6d1",outline="#ba6259",width=3)
    path=coord(s["hand_mm"][:stop])
    d.line([tuple(v) for v in path],fill="#116b72",width=6,joint="curve")
    for c in calls:
        if c["name"]=="hand" and not c["error"] and c["end_step"]<=stop:
            x,y=path[c["end_step"]-1]
            d.ellipse((x-6,y-6,x+6,y+6),fill="#075059",outline="#ffffff",width=1)
    x,y=path[0]
    label(d,(x,y-24),"Start",24,"#18394c","bold","mm")
    x,y=path[-1]
    d.ellipse((x-8,y-8,x+8,y+8),fill="#116b72" if s["com_mm"][stop-1,2]>start[2]+60 else "#b64036",outline="#fff",width=2)
    label(d,(694,409),"X →",23,"#4c6171","bold","rm")
    label(d,(17,25),"Z ↑",22,"#4c6171","bold")
    return paper.resize((360,220),Image.Resampling.LANCZOS)

def overview(records):
    p=Apple()
    verts=p.v*1000+np.array([0,0,37.])
    vertices=verts[ConvexHull(verts[:,[0,2]]).vertices]
    w,h=1680,284+266*len(records)
    im=Image.new("RGB",(w,h),"#f0f4f3")
    d=ImageDraw.Draw(im)
    def text(x,y,t,size=22,color="#123245",weight="regular"):
        label(d,(x,y),t,size,color,weight)
    d.rectangle((0,0,w,158),fill="#112537")
    text(45,35,"BURGER2     /     GPT-6.3 ASTRA     /     TWO PANDA ARMS     /     MUJOCO SIMULATION",19,"#91e8d6","bold")
    text(43,95,"Could the agent pick up the apple and draw on it?",44,"#f5fafb","bold")
    for x,t in [(44,"Trial"),(323,"Measured hand path"),(708,"Front camera"),(1044,"Contact map"),(1396,"Outcome")]:
        text(x,192,t,23,"#24546a","bold")
    for j,v in enumerate(records):
        uid=v["id"];r=v["row"]
        y=221+266*j
        d.rounded_rectangle((25,y,1654,y+249),14,fill="white",outline="#d4dee1",width=1)
        text(47,y+42,v["title"],25,weight="bold")
        text(48,y+82,"Continuation" if r["continuation"] else "First attempt",21,"#66569b" if r["continuation"] else "#426374","bold")
        text(48,y+133,f"{r['hand_commands']} hand commands",20)
        text(48,y+169,f"{r['pen_commands']} pen paths",20)
        text(48,y+205,f"{r['duration_s']:.2f} robot seconds",20)
        im.paste(hand_panel(uid,vertices),(320,y+14))
        rows=v["calls"]
        img_call=next((c for c in rows if c["name"]=="move" and not c["error"]),rows[-1])
        frame=Image.open(OUT/"evidence"/uid/img_call["images"][1]).convert("RGB")
        im.paste(frame.resize((300,225),Image.Resampling.LANCZOS),(710,y+12))
        marks=Image.open(OUT/"films"/(uid+"-ink.png"))
        im.paste(marks.resize((332,207),Image.Resampling.LANCZOS),(1040,y+21))
        text(1397,y+47,f"Lift {r['peak_lift_mm']:.1f} mm",22,weight="bold")
        if r["ink_samples"]:
            text(1397,y+90,f"Ink {r['ink_time_s']:.2f} s",20)
            text(1397,y+124,f"{r['ink_span_x_mm']:.1f} × {r['ink_span_y_mm']:.1f} mm",20)
            text(1397,y+163,"All ink aloft" if r["all_ink_held"] else "Check support",19,"#0a6c60" if r["all_ink_held"] else "#a7483c","bold")
        else:
            text(1397,y+98,"Palm contact" if r["stop"] else "No drawing",21,"#a7483c","bold")
            text(1397,y+137,"No ink deposited",20)
        text(1397,y+203,"Returned and clear" if r["withdrawn"] else "No full return",20,"#086a5e" if r["withdrawn"] else "#a7483c","bold")
    text(45,h-32,"Paths show the pad midpoint through first approach and lift, projected onto X–Z in mm. The pale shape is the initial scan. The continuation reuses the paused prefix.",19,"#395566")
    im.save(OUT/"apple-results.png",optimize=True)

def camera_strip(records):
    im=Image.new("RGB",(1472,1004),"#f3f6f4")
    pen=ImageDraw.Draw(im)
    def txt(x,y,t,size=21,color="#123245",style="regular"):
        label(pen,(x,y),t,size,color,style)
    pen.rectangle((0,0,1472,110),fill="#102637")
    txt(36,27,"BURGER2    /    GPT-6.3 ASTRA    /    YCB APPLE    /    SIMULATED RGB OBSERVATIONS",18,"#9be8d5","bold")
    txt(34,74,"From finger contact to release",39,"white","bold")
    for x,caption in [(32,"Trial"),(276,"Close"),(611,"Lift"),(946,"Draw while held"),(1210,"After release")]:
        txt(x,145,caption,22,"#235564","bold")
    for i,v in enumerate(c for c in records if c["row"]["lift"]):
        r=v["row"];calls=v["calls"];root=OUT/"evidence"/v["id"]
        y=171+258*i
        pen.rounded_rectangle((17,y,1454,y+247),12,fill="white",outline="#d4dee1")
        lift=r["confirmation_call"]
        txt(33,y+38,v["title"],24,style="bold")
        txt(34,y+74,"Continuation" if r["continuation"] else "First attempt",19,"#674783" if r["continuation"] else "#087365","bold")
        txt(34,y+128,f"Lift {r['peak_lift_mm']:.1f} mm")
        txt(34,y+166,f"Ink {r['ink_time_s']:.2f} s")
        txt(34,y+204,f"Return {r['final_error_mm']:.2f} mm",20)
        for j in range(2):
            obs=calls[lift-2+j]
            cam=Image.open(root/obs["images"][1]).convert("RGB")
            im.paste(cam.resize((316,237),Image.Resampling.LANCZOS),(276+335*j,y+5))
        lowering=next(c for c in calls if c["name"]=="hand" and c["call"]>lift)
        for j,c in enumerate([calls[lowering["call"]-2],calls[-1]]):
            top=Image.open(root/c["images"][0]).convert("RGB")
            x,b=PLACES[r["task"]]
            depth=860-158-(r["peak_lift_mm"] if j==0 else 0)
            u=round(240+1200*(x-490)/depth);v0=round(180-1200*b/depth)
            top=top.crop((u-118,v0-118,u+118,v0+118)).transpose(Image.Transpose.ROTATE_270)
            im.paste(top,(946+j*264,y+5))
    txt(33,968,"Front views at closure and lift. Overhead crops rotated 90° clockwise. The first smile attempt stopped before closure. Return is centre error.",18,"#3f6171")
    im.save(OUT/"camera-strip.png",optimize=True)

def publish():
    items=[*CASES,*[c+"_resume" for c in CASES if (OUT/"episodes"/(c+"_resume")/"entry.json").exists()]]
    table,records=zip(*[record(n) for n in items])
    cols=list(dict.fromkeys(k for row in table for k in row))
    for row in table:
        for col in cols:row.setdefault(col,None)
    dump(OUT/"scores.json",table)
    with (OUT/"scores.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,cols);w.writeheader();w.writerows(table)
    (OUT/"data.js").write_text("window.appleTrials="+json.dumps(records,allow_nan=False,ensure_ascii=False,separators=(",",":"))+";\n",encoding="utf8")
    overview(records)
    camera_strip(records)
    for n in ["index.html","apple.js","style.css","RESUME.md","PROTOCOL.md","REPORT.md","apple_verify.py"]:
        if (HERE/n).exists():shutil.copyfile(HERE/n,OUT/n)
    print("Exported",len(table),"records with",sum(i["new_calls"] for i in table),"distinct calls.")
if __name__=="__main__":publish()
