"""Generate a portable offline review page from completed evidence."""
import json,html
import numpy as np
from registry import DEST,rows,read_json,hash_file
from station import OUT
from pathlib import Path

def collect():
    orig=rows("joined")
    variants=rows("contrasts/pairs")
    assert len(read_json(DEST/"photos/pairs.json"))==len(variants)
    for entry in orig+variants:
        rid=entry["id"]
        folder=DEST/"photos"/rid
        proof=read_json(folder/"proof.json")
        assert proof["detail"]==hash_file(folder/"detail.png") and proof["guide"]
        if "base" in entry:
            entry["text"]={l:entry[l] for l in ("zh","en")}
            entry["rig"]="contrasts"
            entry["episode"]=proof["episode"]
        assert proof["episode"]==entry["episode"]
        root=(DEST/entry["episode"]).parent
        with np.load(root/"ink.npz") as dots,np.load(root/"target.npz") as tgt:
            x=dots["uv"]/float(tgt["patch_span_m"])*300.
            v=np.unique(np.floor(x/.80),axis=0,return_index=True)[1]
            entry["ink"]=np.round(x[v]*[1,-1]+150,1).tolist()
            points=tgt["uv"]/float(tgt["patch_span_m"])*[300.,-300.]+150.
            entry["goal"]=[np.round(seg,1).tolist() for seg in np.split(points,tgt["offsets"][1:-1])]
        assert len(entry["ink"])>0
        for name in (["detail","object"] if entry["rig"]=="fixed" else ["detail","object","head","wrist","support_wrist"]):
            assert (folder/(name+".png")).is_file()
    return dict(orig=orig,variants=variants,report=read_json(DEST/"summary.json"))

def build_page():
    payload=collect()
    raw=Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    assert raw.count("/*PAYLOAD*/")==1
    page=raw.replace("/*PAYLOAD*/",json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("</","<\\/"))
    (OUT/"inspect.html").write_text(page,encoding="utf-8")
    print(len(page),"characters")
if __name__=="__main__":
    build_page()
