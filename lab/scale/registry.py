"""Build a small predeclared execution panel and a light 7 × vocabulary eligibility table."""
import sys, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from rig import ROOT,DEFAULTS,Patch
from tasks import load_source,curves,read_json,write_json,json_lines,DATA
from build import POS,SIZES,score
from station import OUT
sys.path.insert(0,str(ROOT/"lab/labels"))
import scalelex as lex

DEST=OUT/"pilot"
ALIAS=dict(bead_mug="white_mug",coffee_jar="jar")
# Two shared concepts, two distinct ones per carrier, then a few matched layout counterfactuals.
PANEL=dict(bottle=["wine bottle","whale"],ycb_apple=["apple","bee"],
    yellow_mug=["coffee cup","cactus"],tall_mug=["crown","strawberry"],
    bead_mug=["rabbit","umbrella"],coffee_jar=["coffee cup","cake"],omni_apple=["apple","leaf"])
EXTRA=[("bottle","whale","large","upper right"),("bottle","square","small","top center"),
       ("ycb_apple","bee","small","bottom center"),("ycb_apple","square","large","lower left")]
POS_LIST=list(POS)
SIZE_LIST=list(SIZES)
assert POS_LIST==list(lex.POSITIONS) and SIZE_LIST==list(lex.SIZES)

def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()

def hash_file(f):
    return hash_bytes(f.read_bytes())

def instructions(asset,category,size,position):
    return dict(asset=ALIAS.get(asset,asset),category=category,size=size,position=position)

def intent(asset,category,size,position):
    return dict(asset=asset,category=category,size=size,position=position,
                score_size=True,score_position=True,frame="upright_patch_v1")

def panel():
    tasks=[]
    for i,(asset,extra) in enumerate(PANEL.items()):
        for j,cat in enumerate(["square","butterfly"]+extra):
            tasks.append((asset,cat,SIZE_LIST[(i+j+1)%3],POS_LIST[(i*4+j)%9]))
    tasks+=EXTRA
    assert len(tasks)==len(set(tasks))
    return tasks

def rows(name):
    path=DEST/(name+".jsonl")
    return [__import__("json").loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]

def flags(spec,src,strokes):
    f=[]
    a,c=spec["asset"],spec["category"]
    if (("apple" in a and c=="apple") or (a.endswith("mug") and c=="coffee cup")
           or (a=="bottle" and c=="wine bottle")):
        f.append("similar_carrier_and_pattern")
    if c=="square":
        f.append("square_frame_and_pattern")
    length=sum(np.linalg.norm(np.diff(x,axis=0),axis=1).sum() for x in strokes)
    if any(len(x)==1 or np.ptp(x,axis=0).max()<.0005 for x in strokes):
        f.append("point_or_submillimetre_stroke")
    if len(strokes)>10 or length>.12:
        f.append("dense_at_physical_scale")
    if src["origin"]=="quickdraw" and not src["provenance"].get("recognized"):
        f.append("unrecognized")
    return sorted(f)

def prepare():
    DEST.mkdir(parents=True,exist_ok=True)
    manifest=read_json(DATA/"manifest.json")["files"]
    catalog=read_json(ROOT/"assets/scans/manifest.json")
    sources={}
    missing=[]
    for cat in lex.CATEGORIES:
        if cat not in manifest and not (ROOT/"lab/dual/motifs"/(cat+".svg")).is_file():
            missing.append(cat)
            continue
        src=sources[cat]=load_source(cat)
        write_json(DEST/"sources"/(src["key_id"]+".json"),src)
    inventory=[]
    selected=[]
    assets={}
    for a in PANEL:
        p=Patch(a)
        dims=np.ptp(p.v,axis=0)*1e3
        attrs=assets[a]=dict(sha256=catalog[a]["sha256"],license=catalog[a].get("license"),
            extents_mm=dims.round(3).tolist(),span_mm=p.span*1e3,dual_profile=a in DEFAULTS,
            support_note="calibrated_dual" if a in DEFAULTS else
              ("global_y_extent_over_80mm" if dims[1]>80 else "no_dual_profile"))
        for c,src in sources.items():
            row=dict(asset=a,category=c,source_id=src["key_id"],source=src["origin"],
                size="medium",position="center",dual_profile=a in DEFAULTS,placed=False)
            try:
                spec=intent(a,c,"medium","center")
                tgt,strokes=curves(p,src,spec)
                assert score(tgt["uv"],p,spec)["clean_layout"]
                row.update(placed=True,n_strokes=len(strokes),flags=flags(spec,src,strokes))
            except ValueError as ex:
                row.update(error=str(ex))
            inventory.append(row)
        for asset,c,s,pos in panel():
            if a!=asset:
                continue
            src=sources[c]
            task=intent(a,c,s,pos)
            tgt,strokes=curves(p,src,task)
            assert score(tgt["uv"],p,task)["clean_layout"]
            key=f"{a}__{c}__{s}__{pos}".replace(" ","-")
            selected.append(dict(id=key,source_id=src["key_id"],spec=task,lex=instructions(a,c,s,pos),
                rig="same" if a in DEFAULTS else "fixed",origin=src["origin"],
                flags=flags(task,src,strokes),asset_sha256=attrs["sha256"]))
        print(a,len(selected),flush=True)
    assert len(selected)==len(panel())
    ordered=sorted(selected,key=lambda row:panel().index(tuple(row["spec"][k] for k in ("asset","category","size","position"))))
    json_lines(DEST/"index.jsonl",inventory)
    json_lines(DEST/"tasks.jsonl",ordered)
    manifest=dict(assets=assets,words=len(lex.CATEGORIES),unavailable=missing,
        categories=len(sources),origins=dict(Counter(v["origin"] for v in sources.values())),
        candidates=len(inventory),placed=sum(r["placed"] for r in inventory),
        screened=dict(Counter(f for r in inventory for f in r.get("flags",[]))),
        selected=len(selected),selected_categories=len({r["spec"]["category"] for r in selected}),
        selected_pairs=len({(r["spec"]["asset"],r["spec"]["category"]) for r in selected}),
        modes=dict(Counter(r["rig"] for r in ordered)),
        lexicon_hash=hash_file(ROOT/"lab/labels/scalelex/catalog.json"),panel_hash=hash_file(DEST/"tasks.jsonl"))
    write_json(DEST/"manifest.json",manifest)
    print({k:v for k,v in manifest.items() if k!="assets"})

if __name__=="__main__":
    prepare()
