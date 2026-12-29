"""Interventions on condition labels. Never use the guide's contents to select a goal."""
import csv,json
import numpy as np
from build import OUT,POS,SIZES,OBJECTS,SAMPLES,score,condition,write_json,Patch

def evaluate(uv,p,spec):
    uv=np.asarray(uv,float).reshape(-1,2)
    if not np.isfinite(uv).all():raise ValueError("Only deposited points may enter the evaluator")
    m=score(uv,p,spec)
    # A missing instruction field is not a commanded value. An empty episode still fails.
    result={"ink_inside":m["ink_inside"],"has_marks":len(uv)>0}
    for key,field in (("position","pos"),("size","size")):
        enabled=spec["score_"+key]
        result["correct_"+field]=m["correct_"+field] if enabled else None
        error="center_error_mm" if field=="pos" else "span_error_mm"
        result[error]=m[error] if enabled else None
    result["layout_hit"]=bool(len(uv) and m["ink_inside"] and
                              all(result[k] is not False for k in ("correct_size","correct_pos")))
    return result

def run():
    root=OUT/"slow"
    variants=["given","always_center_medium","ignore_position","ignore_scale","swap_lr","swap_ud","cycle_size"]
    rows=[]
    by_source={}
    for asset in OBJECTS:
        p=Patch(asset)
        entries=json.loads((root/f"{asset}.json").read_text(encoding="utf8"))["episodes"]
        points={}
        for e in entries:
            with np.load(root/"episodes"/e["id"]/"ink.npz") as f: points[e["category"],e["position"],e["size"]]=f["uv"]
        for e in entries:
            c,l,s=e["category"],e["position"],e["size"]
            by_source.setdefault(e["uid"],set()).add((asset,l,s))
            i=list(POS).index(l)
            variants_at=[(l,s),("center","medium"),("center",s),(l,"medium"),
                         (list(POS)[i//3*3+2-i%3],s),(list(POS)[(2-i//3)*3+i%3],s),
                         (l,list(SIZES)[(list(SIZES).index(s)+1)%3])]
            for tag,(a,b) in zip(variants,variants_at,strict=True):
                rows.append(dict(id=e["id"],intervention=tag,**evaluate(points[c,a,b],p,e)))
            for v in e["aliases"]:
                out=evaluate(points[c,l,s],p,v)
                assert out["layout_hit"] and (out["correct_size"] is None)==(not v["score_size"])
                assert (out["correct_pos"] is None)==(not v["score_position"])
                assert not evaluate([],p,v)["layout_hit"]
        # Proof that the validator alone cannot check content.
        fake=np.array([[-.0072,0.],[.0072,0.]])
        assert evaluate(fake,p,condition(asset,"fish","medium","center"))["layout_hit"]
        shifted=points[c,"lower left","small"]
        assert evaluate(shifted,p,condition(asset,c))["layout_hit"]
        assert not evaluate(shifted,p,condition(asset,c,"large"))["layout_hit"]
        assert not evaluate(shifted,p,condition(asset,c,position="center"))["layout_hit"]
    assert len(by_source)==2 and all(len(v)==54 for v in by_source.values())
    summary={t:{m:sum(int(r[m]) for r in rows if r["intervention"]==t) for m in ["correct_pos","correct_size","layout_hit"]} for t in variants}
    assert [x["layout_hit"] for x in summary.values()]==[108,4,12,36,36,36,0]
    write_json(root/"negative_controls.json",dict(n=108,correct_counts=summary,unit="reassigned executions, no policy"))
    with (root/"negative_controls.csv").open("w",newline="",encoding="utf8") as f:
        z=csv.DictWriter(f,fieldnames=list(rows[0]))
        z.writeheader()
        z.writerows(rows)
    print([x["layout_hit"] for x in summary.values()])
if __name__=="__main__":run()
