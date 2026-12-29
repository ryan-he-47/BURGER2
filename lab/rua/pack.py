"""Build a self-contained viewing and audit pack separately from the earlier project snapshot."""
import argparse,zipfile,shutil,sys
from pathlib import Path
import av,numpy as np
from PIL import Image
from experiment import DEST,CACHE,CASES,digest,read,dump
from check_data import main as check
HERE=Path(__file__).resolve().parent

def films():
    summary={}
    for n in CASES:
        p=DEST/"films"/(n+".mp4")
        meta=read(p.with_suffix(".json"))
        poster=np.asarray(Image.open(p.with_suffix(".jpg"))).astype(float)
        last=np.asarray(Image.open(p.with_name(n+"-end.png"))).astype(float)
        with av.open(str(p)) as c:
            assert len(c.streams.audio)==0 and len(c.streams.video)==1
            v=c.streams.video[0]
            assert (v.width,v.height)==(1600,900) and v.average_rate==meta["fps"]
            nframes=0
            for i,frame in enumerate(c.decode(v)):
                assert abs(frame.time-i/meta["fps"])<.00001
                if i==meta["poster_frame"]:hero=np.abs(frame.to_ndarray(format="rgb24")-poster).mean()
                nframes=i+1
            end=np.abs(frame.to_ndarray(format="rgb24")-last).mean()
            assert nframes==meta["frames"] and hero<6 and end<6
            assert 0<=nframes/meta["fps"]-meta["duration_s"]/meta["speed"]+.000001<=1/meta["fps"]+.00001
            summary[n]=dict(count=nframes,fps=float(v.average_rate),width=v.width,height=v.height,
                            codec=v.codec_context.name,poster_mae=float(hero),last_frame_mae=float(end))
    dump(DEST/"audit/videos.json",summary)
    print("Decoded",sum(x["count"] for x in summary.values()),"frames from",len(summary),"video files")

def files():
    for name in ["index.html","read.html","viewer.js","charts.js","style.css","REPORT.md","PROTOCOL.md","contact-sheet.png","signal-pair.png","grip-motion.png",
                 "runs.csv","runs.json","annotations.json","check_data.py"]:
        yield DEST/name
    for name in ["assets","evidence","audit","films"]:
        yield from sorted(p for p in (DEST/name).rglob("*") if p.is_file())

def pack():
    shutil.copyfile(HERE/"check_data.py",DEST/"check_data.py")
    shutil.copyfile(CACHE/"web-check.json",DEST/"audit/browser.json")
    paths=list(files())
    sums=DEST/"SHA256SUMS.txt"
    for path in paths:
        assert path.is_file() and ".part." not in path.name
        if path.suffix in (".json",".txt",".md",".html",".js",".csv"):
            text=path.read_text("utf8")
            assert not any("\u4e00"<=ch<="\u9fff" for ch in text),path
            for word in ["BURGER2_MCP_TOKEN","OPENAI_API_KEY","Bearer ","E:\\","C:\\","localhost:","127.0.0.1:"]:
                assert word not in text,(path,word)
    sums.write_text("".join(digest(p)+"  "+p.relative_to(DEST).as_posix()+"\n" for p in paths),encoding="utf8")
    check(DEST)
    archive=DEST.parent/"BURGER2-Astra-bimanual.zip"
    part=archive.with_suffix(".part.zip")
    with zipfile.ZipFile(part,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in [*paths,sums]:z.write(p,"BURGER2-Astra/"+p.relative_to(DEST).as_posix())
    with zipfile.ZipFile(part) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==len(paths)+1
    part.replace(archive)
    archive.with_suffix(".sha256").write_text(digest(archive)+"  "+archive.name+"\n",encoding="ascii")
    print(archive.name,archive.stat().st_size,digest(archive))

if __name__=="__main__":
    if not __debug__:raise SystemExit("Checks require Python without -O")
    cli=argparse.ArgumentParser()
    cli.add_argument("--videos",action="store_true")
    if cli.parse_args().videos:films()
    else:pack()
