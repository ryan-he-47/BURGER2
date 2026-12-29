"""Materialize a reusable source or inspect a new raw Quick, Draw! row."""
from c9data import *
import argparse,re

def export(category,mode,rep):
    from station9 import generated_source
    r=next(q for q in lines(OUT/"samples.jsonl") if (q["category"],q["mode"],q["sample_in_class"])==(category,mode,rep))
    g=meta(OUT/"generation.json")
    assert g["sha256"]["samples.npz"]==filehash(OUT/"samples.npz")
    return dict(source=generated_source(r,unpack(OUT/"samples.npz")[r["index"]]),metadata=r)

def draw(category,mode,count,seed,strokes):
    from c9model import FrozenST
    budget=strokes or meta(OUT/"generation.json")["budgets"][category]
    assert 1<=budget<=32 and 1<=count<=64 and 0<=seed<(2**32-count)
    keys=[(category,seed+j) for j in range(count)]
    net=FrozenST()
    ds,_,_=net.generate(keys,[budget]*len(keys),mode,seed)
    for j,d in enumerate(ds):
        assert np.ptp(np.concatenate(d),axis=0).max()>1e-6
        h=sha(np.concatenate(d).astype("<f4").tobytes())
        yield dict(source=dict(category=category,origin="st_uni_dc",key_id=sha(f"{CHECKSUM}:{mode}:{seed}:{j}:{h}".encode()),
            xy=[s.tolist() for s in d],time_ms=None,y_down=True,order="predicted",
            provenance=dict(checkpoint=CHECKSUM,step=270000,glyph_seed=seed+j,batch_seed=seed,
                batch_size=count,batch_index=j,stroke_budget=budget,decoder=mode,temperature=MODES[mode],
                vector_sha256=h,budget_origin="explicit" if strokes else "class median from historical training split")))

def inspect_input(path,line):
    from src.precache import size_normalization,resample_stroke,resample_stroke_to_cap,diagram_to_strokes
    from curate9 import FrozenST,score,route
    from review9 import review
    if line<1:
        raise ValueError("line numbers start at 1")
    with path.open(encoding="utf-8") as stream:
        item=json.loads(next(r for i,r in enumerate(stream,1) if i==line))
    category=item.get("word",item.get("category"))
    if category not in CATS:
        raise ValueError(f"Unknown category {category!r}")
    a=size_normalization(item["drawing"])
    xy,l=diagram_to_strokes([resample_stroke_to_cap(resample_stroke(s,20.),76) for s in a])
    keep=l>4
    d=legacy_xy(xy[keep],l[keep])
    r=dict(index=0,key_id=str(item["key_id"]),category=category,recognized=item.get("recognized",True),
        scored_strokes=len(d),raw_strokes=len(l),short_indices=np.flatnonzero(~keep).tolist(),
        nll=None,order_mixture_nll=None,glyph_nll=[],stroke_nll=[])
    cal=meta(OUT/"calibration.json")
    if d:
        net=FrozenST()
        a,avg,mix=score(net,net.encode([d]),[category])[0]
        r.update(nll=avg,order_mixture_nll=mix,glyph_nll=a.mean(1).tolist(),stroke_nll=a.mean(0).tolist())
    route(r,cal["bins"],cal["sorted_z"])
    if r["z"] is not None:
        r["lift_review"]=review(net,[r],[d])[0]
    return r

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["export","sample","score"])
    p.add_argument("--category",choices=CATS,default="cat")
    p.add_argument("--mode",choices=MODES,default="t035")
    p.add_argument("--rep",type=int,choices=range(REPS),default=0)
    p.add_argument("--seed",type=int,default=123456)
    p.add_argument("--count",type=int,default=4)
    p.add_argument("--strokes",type=int)
    p.add_argument("--input",type=Path)
    p.add_argument("--line",type=int,default=1)
    p.add_argument("--name",required=True)
    o=p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",o.name):
        p.error("Use a simple output stem.")
    if o.action=="score":
        rows=[inspect_input(o.input or RAW/f"full_raw_{o.category}.ndjson",o.line)]
    elif o.action=="export":
        rows=[export(o.category,o.mode,o.rep)]
    else:
        rows=list(draw(o.category,o.mode,o.count,o.seed,o.strokes))
    dest=OUT/"requests"/(o.name+".jsonl")
    emit(dest,rows)
    print(dest.relative_to(ROOT),len(rows))
