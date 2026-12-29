"""Strict importer for the M/L-only subset of BURGER's sample SVG release.
No external resources, grouping, styles, transforms or automatic ordering. Local research only.
"""
from pathlib import Path
from xml.etree import ElementTree as etree
import hashlib,json,re,sys
import numpy as np
from build import OUT,OBJECTS,Patch,place,condition,RayProbe,model,measure,reasons,record,attempt,score,write_json
from scan_run import load_episode
from observations import replay_targets
from bundle import FPS
from paths import arclength
ROOT=OUT.parents[1]
CACHE=ROOT/"tmp/id/drawing/svg_samples"
DEST=OUT/"burger_svg"
ORIGIN="https://huggingface.co/datasets/Zhaosying66/BURGER/tree/98ca7f88225faa7048769664db160c7d8af672e6/svg_samples"
NS="{http://www.w3.org/2000/svg}"
NUM=r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
COMMAND=re.compile(rf"([ML])\s*({NUM})(?:\s*,\s*|\s+)({NUM})")
def parse(payload):
    if len(payload)>1000000 or b"<!" in payload or b"<?" in payload:
        raise ValueError("Only plain bounded SVG")
    root=etree.fromstring(payload)
    if root.tag!=NS+"svg" or set(root.attrib)-{"width","height","viewBox"}:
        raise ValueError("This adapter accepts only a flat SVG")
    paths=[]
    for child in root:
        if child.tag!=NS+"path" or len(child) or child.get("fill")!="none" or set(child.attrib)-{
            "d","stroke","fill","stroke-width","stroke-linecap","stroke-linejoin"}:
            raise ValueError("Unsupported geometry, style or transform")
        s=child.attrib["d"].strip()
        pos=0;xy=[]
        while pos<len(s):
            cmd=COMMAND.match(s,pos)
            if not cmd or cmd[1]!=("L" if xy else "M"):raise ValueError("Use one absolute M followed by L segments")
            xy.append([float(cmd[2]),float(cmd[3])]);pos=cmd.end()
            while pos<len(s) and s[pos].isspace():pos+=1
        if len(xy)<2 or not np.isfinite(xy).all() or not arclength(np.asarray(xy))[-1]>0:raise ValueError("degenerate path")
        paths.append(xy)
    if not paths:raise ValueError("empty source")
    return paths

def read(svg_class):
    manifest=json.loads((CACHE/"manifest.json").read_text(encoding="utf8"))
    item,=[x for x in manifest["files"] if x["class"]==svg_class]
    src=(CACHE/item["path"]).resolve()
    assert CACHE.resolve() in src.parents
    b=src.read_bytes()
    code=hashlib.sha256(b).hexdigest()
    assert code==item["sha256"]
    return dict(origin="burger-svg",source_url=ORIGIN,license="CC-BY-NC-4.0",key_id=code,
                path=item["path"],category=svg_class.replace("_"," "),xy=parse(b),time_ms=None,y_down=True)
def verify():
    item=read("fish")
    assert len(item["xy"])==6
    b=(CACHE/item["path"]).read_bytes()
    for broken in (b.replace(b" L ",b" C ",1),b.replace(b"<path",b'<path transform="scale(2)"',1),b.replace(b"<path",b"<style",1)):
        assert b!=broken
        try:parse(broken)
        except ValueError:pass
        else:raise AssertionError("unsupported data accepted")
def build():
    verify()
    rows=[]
    for asset in OBJECTS:
        patch=Patch(asset)
        probe=RayProbe(model(patch,"nominal"))
        check=probe.check(patch.span)
        for sc in ("fish","smiley_face","apple"):
            source=read(sc)
            spec=condition(asset,source["category"],"medium","center")
            eid=asset+"_"+sc
            folder=DEST/eid
            folder.mkdir(exist_ok=True,parents=True)
            target=place(patch,source,spec)
            np.savez_compressed(folder/"target.npz",**target)
            strokes=np.split(target["uv"],target["offsets"][1:-1])
            raw=attempt(patch,strokes,.36)
            stat,points,_=measure(probe,patch,strokes,raw)
            bad=reasons(stat,check)
            saved=record(folder,patch,raw,points,stat)
            layout=score(saved["ink_uv"][saved["mark"]],patch,spec)
            duration=len(saved["action"])/FPS
            if not layout["clean_layout"]:bad.append("layout")
            if duration>36:bad.append("horizon_36s")
            info=dict(id=eid,**spec,provenance={k:v for k,v in source.items() if k!="xy"},
              paths=len(strokes),vertices=sum(map(len,strokes)),speed=.36,seconds=duration,layout=layout,
              stroke_length_mm=stat["target_length_mm"],peak_force_N=stat["peak_force_N"],
              joint_replay=True,failed=bad,passed=not bad)
            write_json(folder/"entry.json",info)
            rows.append(info)
            print(eid,len(strokes),duration,bad,round(layout["span_error_mm"],3),flush=True)
        model.cache_clear()
    write_json(DEST/"report.json",dict(n=len(rows),passed=sum(int(r["passed"]) for r in rows),runs=rows))
if __name__=="__main__":build()
