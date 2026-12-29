"""English data export. Surface coordinates are constructed after the sessions, never sent to the agent."""
import argparse,csv,json,shutil
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from sheet import ORDER,NAMES
from movie import font
from experiment import DEST as LEGACY,convert
from xyz_spec import OUT,CACHE,CASES,CUES,read,dump,digest,task
from xyz_audit import load
HERE=Path(__file__).resolve().parent

def marks(folder):
    with np.load(folder/"ink.npz") as z:return z["uv"]*1000.

def ink_image(points,scale,width=704):
    h=round(width/3.06)
    ratio=2
    im=Image.new("RGB",(ratio*width,ratio*h),"#f7f6ef")
    d=ImageDraw.Draw(im);m=ratio*scale*width/704
    mid=np.array(im.size)/2
    for axis in [0,1]:
        for t in range(-200,201,10):
            start=np.zeros(2);end=np.array(im.size,dtype=float)
            start[axis]=end[axis]=mid[axis]+t*m
            d.line((*start,*end),fill="#e4e7de",width=ratio)
    for x,y in points*[m,-m]+mid:
        r=.46*m
        d.ellipse((x-r,y-r,x+r,y+r),fill="#103067")
    if not len(points):d.text(tuple(mid),"No ink",font=font(36,"bold"),fill="#687884",anchor="mm")
    return im.resize((width,h),Image.Resampling.LANCZOS)

def picture_set(names):
    data={n:[marks(base) for base in [LEGACY/"episodes"/("manual_"+n),OUT/"episodes"/n]] for n in names}
    all_xy=np.vstack([p for pair in data.values() for p in pair])
    w,h=np.maximum([62,20],np.abs(all_xy).max(axis=0,initial=0))
    scale=min(346/(w+2),114/(h+1.5))
    dest=OUT/"assets";dest.mkdir(parents=True,exist_ok=True)
    tiles=[]
    for j,subset in enumerate((names[:4],names[4:])):
        if not subset:continue
        im=Image.new("RGB",(1536,236+305*len(subset)+55),"#112537")
        d=ImageDraw.Draw(im)
        def text(x,y,t,size=21,c="#eff8fb",k="regular",anchor="lm"):
            d.text((x,y),t,font=font(size,k),fill=c,anchor=anchor)
        text(45,39,"BURGER2     /     GPT-6.3 ASTRA     /     MUJOCO SIMULATION",19,"#8ae1ce","bold")
        text(43,92,"What changed when the pen had to find the surface?",42,k="bold")
        text(45,145,"Measured ink on the same 10 mm grid. Different sessions received the same drawing goals. No earlier drawing was shown.",22,"#ccdde3")
        text(45,209,"Surface chart + contact servo",25,"#9fe8d6","bold")
        text(785,209,"World XYZ + force feedback",25,"#ffcc83","bold")
        for i,name in enumerate(subset):
            y=242+i*305
            e=read(OUT/"episodes"/name/"entry.json");s=e["metrics"]
            text(46,y+20,NAMES[name],23,k="bold")
            text(1489,y+20,f'{s["ink_time_s"]:.2f} s of ink    /    {s["trip_count"]} trips',20,"#c3d8de","mono","rm")
            for x,tag,pts in zip((45,785),("chart","xyz"),data[name]):
                img=ink_image(pts,scale)
                img.save(dest/f"{name}-{tag}.png")
                im.paste(img,(x,y+47))
        text(46,im.height-39,"Target bounds 112 × 34 mm    /    0.15 N ink threshold    /    1.60 N safety trip on the XYZ interface",19,"#a8c6d4")
        im.save(OUT/f"comparison-{j+1}.png",optimize=True)
        tiles.append(im.resize((960,round(im.height*960/im.width)),Image.Resampling.LANCZOS))
    if len(tiles)==2:
        merged=Image.new("RGB",(1920,tiles[0].height),"#112537")
        merged.paste(tiles[0],(0,0));merged.paste(tiles[1],(960,0))
        merged.save(OUT/"assets/both.png")

def world_paths(calls,tip,force):
    """Build review-only geometry. Retain both sides of ink transitions and the trip sample."""
    paths={}
    last=None
    for c in calls:
        u=c["obs"]
        if c["name"]=="move" and not c["error"] and last is not None:
            a,b=c["begin_step"],c["end_step"]
            i=np.arange(a,b)
            if len(i):
                wet=force[i]>=.15
                cut=i[1:][wet[1:]!=wet[:-1]]
                event=u.get("interrupted")
                extra=[event["step"]] if event else []
                steps=np.unique(np.r_[i[::10],b-1,cut,cut-1,np.array(extra,int)])
                path=dict(start=last[:3],sample_step=steps.tolist(),
                    tip_mm=np.round(tip[steps]*1000,3).tolist(),wet=(force[steps]>=.15).astype(int).tolist())
                assert steps[0]==a and steps[-1]==b-1
                if event:assert event["step"] in steps
                paths[str(c["call"])]=path
        if "goal" in u:last=u["goal"]
    return paths

def signal_panel():
    names=("cue_01","cue_02")
    shots=[]
    for n in names:
        d=OUT/"evidence"/n
        calls=read(d/"calls.json")
        assert [c["name"] for c in calls[:2]]==["observe","pick_up"]
        shots.append([Image.open(d/c["images"][0]).convert("RGB") for c in calls[:2]])
    assert np.array_equal(shots[0][0],shots[1][0]) and not np.array_equal(shots[0][1],shots[1][1])
    im=Image.new("RGB",(1536,845),"#112537")
    draw=ImageDraw.Draw(im)
    def label(x,y,s,k=20,col="#edf6ff",weight="regular"):
        draw.text((x,y),s,font=font(k,weight),fill=col,anchor="lm")
    label(45,38,"BURGER2     /     WORLD XYZ     /     TWO INDEPENDENT SIMULATIONS",19,"#8ae1ce","bold")
    label(43,94,"Same instruction, different signal after pickup",42,weight="bold")
    label(45,145,"The prompt assigns green to a right-facing fish and red to a left-facing fish. Both sessions begin with a grey stand.",22,"#ccdde3")
    for x,s in [(45,"Before pickup"),(405,"After pickup"),(774,"Measured ink on the bottle")]:
        label(x,202,s,23,"#9fe8d6","bold")
    for j,name in enumerate(names):
        y=230+277*j
        for x,snap in zip((45,405),shots[j]):im.paste(snap,(x,y))
        im.paste(Image.open(OUT/"assets"/(name+"-xyz.png")),(774,y+5))
    label(45,802,"Scene camera at native resolution    /    Same 10 mm grid for both traces    /    The agent never received the unwrapped map",20,"#c2dcdf")
    im.save(OUT/"assets/signal-pair.png",optimize=True)

def pack_case(name):
    src=OUT/"episodes"/name
    e=read(src/"entry.json")
    assert e["source"]=="codex_chatgpt" and e["replay"]["verified"]
    raw=CACHE/e["raw"]
    dest=OUT/"evidence"/name;dest.mkdir(exist_ok=True,parents=True)
    calls=read(raw/"calls.json")
    s=e["metrics"]
    prior=read(LEGACY/"episodes"/("manual_"+name)/"entry.json")
    for filename in ["params.json","calls.json","client.json","prompt.txt","schema.json","trace.npz","state.json"]:
        shutil.copyfile(raw/filename,dest/filename)
    for call in calls:
        for img in call["images"]:
            assert Path(img).name==img
            shutil.copyfile(raw/img,dest/img)
    shutil.copyfile(src/"ink.npz",dest/"ink.npz")
    with np.load(src/"dynamics.npz") as z:
        raw_f=z["fn"]
        paths=world_paths(calls,z["tip_W"],raw_f)
        np.savez_compressed(dest/"sensors.npz",normal_N=raw_f,tip_W=z["tip_W"],axis_W=z["axis_W"],
                            pad_N=z["pad_N"],compression_m=z["qpos"][:,7],dt_s=.002)
    p={k:v for k,v in e.items() if k not in ("raw","files")}
    p["files"]={n:n+".npz" for n in ["trace","sensors","ink"]}
    dump(dest/"entry.json",p)
    b=s["ink_box"] or {}
    row=dict(id=name,instruction=task(name),source=e["source"],verified=e["replay"]["verified"],
             tools=s["tool_calls"],stop=s["stop"] or "")
    for k in ("moves","points","turns","force_reads","rejections","finished","release_ok",
              "duration_s","ink_time_s","longest_ink_s","contact_bursts","contact_travel_mm","layout_pass",
              "peak_force_N","above_limit_ms","trip_count","subsequent_contacts","nearby_contacts",
              "auto_lift_ink_ms","ink_on_return_ms","marks_during_turn","mesh_angle_p95_deg",
              "peak_shift_mm","peak_slip_deg","first_drift_stage","arm_speed_ratio","clipped_steps"):
        row[k]=s[k]
    for k in ("width_mm","height_mm","angle_deg","center_error_mm"):row[k]=b.get(k)
    row.update(prior_ink_width_mm=prior["metrics"]["ink_box"]["width_mm"],
               prior_ink_height_mm=prior["metrics"]["ink_box"]["height_mm"],
               prior_duration_s=prior["metrics"]["duration_s"],prior_peak_N=prior["metrics"]["peak_force_N"])
    compact=dict(id=name,title=NAMES[name],row=row,calls=calls,trips=e["trips"],motion=paths,force_mN=np.round(raw_f*1000).astype(int).tolist(),
                 final=e["client"].get("final","No final statement."))
    return row,compact

def build(partial=False):
    names=[n for n in ORDER if (OUT/"episodes"/n/"entry.json").is_file()]
    if not partial:assert set(names)==set(CASES)
    rows,views=zip(*[pack_case(n) for n in names])
    picture_set(names)
    dump(OUT/"scores.json",rows)
    with (OUT/"scores.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    interrupted=[]
    for v in views:
        for event in v["trips"]:
            interrupted.append(dict(id=v["id"],**event))
    dump(OUT/"interruptions.json",interrupted)
    if (HERE/"readings.json").exists():shutil.copyfile(HERE/"readings.json",OUT/"readings.json")
    notes=read(HERE/"readings.json") if (HERE/"readings.json").exists() else {}
    (OUT/"assets/data.js").write_text("window.xyzRuns="+json.dumps(views,default=convert,ensure_ascii=False,allow_nan=False,
        separators=(",",":"))+";\nwindow.inspection="+json.dumps(notes)+";\n",encoding="utf8")
    for file in ["index.html","style.css","plot.js","path.js","PROTOCOL.md","verify.py","REPORT.md"]:
        if (HERE/file).is_file():shutil.copyfile(HERE/file,OUT/file)
    if not partial:
        report=[]
        for first,second in [("fish_right","fish_left"),("train_left","train_right"),tuple(CUES)]:
            a,b=[OUT/"evidence"/n for n in (first,second)]
            records=[read(d/"calls.json") for d in (a,b)]
            agree=digest(a/"prompt.txt")==digest(b/"prompt.txt")
            assert agree==(first in CUES)
            assert digest(a/"schema.json")==digest(b/"schema.json")
            x=dict(pair=[first,second],prompt_equal=agree)
            for k in ["observe","pick_up"]:
                groups=[next((c for c in calls if c["name"]==k and not c["error"]),None) for calls in records]
                if not all(groups):continue
                imgs=[[digest(folder/f) for f in c["images"]] for folder,c in zip([a,b],groups)]
                counts=[]
                for i,j in zip(groups[0]["images"],groups[1]["images"]):
                    im1=np.asarray(Image.open(a/i).convert("RGB"))
                    im2=np.asarray(Image.open(b/j).convert("RGB"))
                    counts.append(int(np.any(im1!=im2,axis=2).sum()))
                x[k]=dict(camera_equal=[i==j for i,j in zip(*imgs)],changed_rgb_pixels=counts,
                          telemetry_equal=groups[0]["obs"]==groups[1]["obs"])
            report.append(x)
        dump(OUT/"checks/pairs.json",report)
        signal_panel()
    print("Exported",len(rows),"sessions and",len(interrupted),"force trips")

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--partial",action="store_true")
    build(cli.parse_args().partial)
