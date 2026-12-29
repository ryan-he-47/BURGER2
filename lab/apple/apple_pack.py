"""Decode all frames and bundle the local review kit. The original dynamics remain in the workspace."""
import argparse,shutil,zipfile
from pathlib import Path
import av
import numpy as np
from PIL import Image
from apple_spec import OUT,CACHE,HERE,CASES,dump,read,digest
from apple_verify import verify
from apple_lock import validate

ROOT_NAME="BURGER2-Astra-Apple"
KIT=OUT.parent/(ROOT_NAME+".zip")

def videos(ids):
    result={}
    for name in ids:
        p=OUT/"films"/(name+".mp4")
        meta=read(p.with_suffix(".json"))
        codes=np.array(meta["physics_step"])
        rates=np.array(meta["rate"])
        assert len(codes)==len(rates)==meta["frames"]
        assert codes[0]==0 and (rates[-25:]==0).all() and (rates[:-25]>0).all()
        assert np.all(codes[1:]==np.minimum(codes[-1],codes[:-1]+20*rates[:-1]))
        refs={0:"-start",meta["poster"]:"",len(codes)-1:"-end"}
        errs={}
        with av.open(str(p)) as f:
            assert len(f.streams.video)==1 and len(f.streams.audio)==0
            v=f.streams.video[0]
            assert (v.width,v.height)==(1600,900) and float(v.average_rate)==meta["fps"]==25
            count=0
            for i,frame in enumerate(f.decode(v)):
                assert abs(frame.time-i/25)<1.e-5
                if i in refs:
                    ref=np.asarray(Image.open(p.parent/(name+refs[i]+".jpg")).convert("RGB"),dtype=float)
                    errs[str(i)]=float(np.abs(frame.to_ndarray(format="rgb24")-ref).mean())
                count+=1
            assert count==len(codes) and len(errs)==3 and max(errs.values())<6
            result[name]=dict(frames=count,width=v.width,height=v.height,fps=25,codec=v.codec_context.name,
                seconds=count/25,reference_frame_mae=errs,sha256=digest(p))
    dump(OUT/"checks/videos.json",result)
    print("Decoded",sum(v["frames"] for v in result.values()),"video frames.",flush=True)

def files(ids):
    for n in ["index.html","apple.js","style.css","data.js","apple_verify.py","apple-results.png",
              "scores.json","scores.csv","camera-strip.png","REPORT.md","PROTOCOL.md","RESUME.md"]:
        p=OUT/n
        if (HERE/n).exists():assert digest(p)==digest(HERE/n),n
        yield p
    for n in ["fixture","empty_grip","contract","browser","videos"]:
        yield OUT/"checks"/(n+".json")
    for name in ids:
        for ext in [".mp4",".json",".jpg","-start.jpg","-end.jpg","-ink.png"]:yield OUT/"films"/(name+ext)
        src=OUT/"evidence"/name
        for n in ["calls.json","entry.json","state.json","client.json","params.json","schema.json","prompt.txt",
                  "trace.npz","sensors.npz","ink.npz"]+(["resume.json"] if name.endswith("_resume") else []):
            yield src/n
        for c in read(src/"calls.json"):
            for name0 in c["images"]:yield src/name0

def pack():
    validate()
    ids=[c["id"] for c in read(OUT/"scores.json")]
    assert ids==[*CASES,"smile_resume"]
    web=read(CACHE/"web-check.json")
    assert web["offline"] and not web["errors"] and {(v["width"],v["id"]) for v in web["checks"]}=={(w,k) for w in [1380,390] for k in ids}
    shutil.copyfile(CACHE/"web-check.json",OUT/"checks/browser.json")
    videos(ids)
    pages=list(files(ids));assert len(set(pages))==len(pages)
    checks=[]
    for f in pages:
        assert f.is_file() and f.stat().st_size and f.resolve().is_relative_to(OUT.resolve())
        if f.suffix in (".json",".csv",".js",".html",".txt",".md",".py",".css"):
            data=f.read_text("utf8")
            for marker in ("BURGER2_MCP_TOKEN","OPENAI_API_KEY","Bearer ","E:\\","C:\\","localhost:","127.0.0.1:"):
                assert marker not in data,(f,marker)
        checks.append(digest(f)+"  "+f.relative_to(OUT).as_posix())
    sha=OUT/"SHA256SUMS.txt"
    sha.write_text("\n".join(checks)+"\n",encoding="utf8",newline="\n")
    verify(OUT)
    tmp=KIT.with_suffix(".part.zip")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in pages+[sha]:
            z.write(f,ROOT_NAME+"/"+f.relative_to(OUT).as_posix())
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and len(z.infolist())==len(pages)+1
        z.extractall(CACHE/"portable")
    tmp.replace(KIT)
    print(KIT.name, KIT.stat().st_size,"bytes",len(pages)+1,"files",digest(KIT))

if __name__=="__main__":pack()
