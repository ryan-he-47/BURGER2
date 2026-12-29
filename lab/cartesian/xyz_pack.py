"""Build a portable release with measured force logs, original views and verified videos."""
import argparse,shutil,zipfile
from pathlib import Path
import av,numpy as np
from PIL import Image
from xyz_spec import OUT,CACHE,CASES,digest,read,dump
from verify import check

def films():
    result={}
    for name in CASES:
        p=OUT/"films"/(name+".mp4")
        meta=read(p.with_suffix(".json"))
        poster=np.asarray(Image.open(p.with_suffix(".jpg")),dtype=float)
        expected=read(OUT/"episodes"/name/"entry.json")["metrics"]["duration_s"]
        with av.open(str(p)) as film:
            assert len(film.streams.audio)==0 and len(film.streams.video)==1
            v=film.streams.video[0]
            assert (v.width,v.height)==(1600,900) and float(v.average_rate)==meta["fps"]
            err=None
            for i,frame in enumerate(film.decode(v)):
                if i==meta["poster_frame"]:err=np.abs(frame.to_ndarray(format="rgb24")-poster).mean()
                assert abs(frame.time-i/meta["fps"])<1.e-5
            count=i+1
            assert err is not None and err<6 and count==meta["frames"]
            assert -.00001<=count/meta["fps"]-expected/meta["speed"]<=1/meta["fps"]+.00001
            result[name]=dict(frames=count,fps=float(v.average_rate),width=v.width,height=v.height,
                              codec=v.codec_context.name,poster_mae=float(err))
    dump(OUT/"audit/videos.json",result)
    print("Decoded",sum(r["frames"] for r in result.values()),"video frames.")

def files():
    for file in ("index.html","plot.js","path.js","style.css","verify.py","REPORT.md","PROTOCOL.md","scores.json","scores.csv",
                 "readings.json","interruptions.json","comparison-1.png","comparison-2.png","recovery.png"):
        yield OUT/file
    for folder in ("assets","audit","checks","evidence","films"):
        yield from sorted(p for p in (OUT/folder).rglob("*") if p.is_file())

def pack():
    shutil.copyfile(CACHE/"web-check.json",OUT/"audit/browser.json")
    assert len(read(OUT/"audit/videos.json"))==8
    assert len(read(OUT/"audit/browser.json")["checks"])==16
    assert set(read(OUT/"audit/observations.json")["cases"])==set(CASES)
    assert set(read(OUT/"audit/command_path.json")["cases"])==set(CASES)
    assert len(read(OUT/"audit/recovery.json")["events"])==len(read(OUT/"interruptions.json"))
    paths=list(files())
    for p in paths:
        assert p.is_file() and ".part." not in p.name and p.stat().st_size,p
        if p.suffix in (".json",".csv",".js",".html",".txt",".md",".py"):
            t=p.read_text("utf8")
            for x in ["BURGER2_MCP_TOKEN","OPENAI_API_KEY","Bearer ","E:\\","C:\\","localhost:","127.0.0.1:"]:
                assert x not in t,(p,x)
            if "evidence" not in p.parts and p.name!="data.js":
                assert not any("\u4e00"<=ch<="\u9fff" for ch in t),p
    sums=OUT/"SHA256SUMS.txt"
    sums.write_text("".join(digest(p)+"  "+p.relative_to(OUT).as_posix()+"\n" for p in paths),encoding="utf8")
    check(OUT)
    archive=OUT.parent/"BURGER2-Astra-XYZ.zip"
    part=archive.with_suffix(".part.zip")
    with zipfile.ZipFile(part,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in [*paths,sums]:z.write(p,"BURGER2-Astra-XYZ/"+p.relative_to(OUT).as_posix())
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
