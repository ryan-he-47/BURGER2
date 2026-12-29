"""Non-destructive ranking. Lower density can signal novelty or a recognisable variant."""
from c9model import *
from probe9 import load_probe,infer,load_raster,rasterize
from scipy.stats import rankdata,spearmanr
from scipy.special import logsumexp

def pool(losses):
    # Each list contains G x S first. Average the G handwriting-specific per-stroke NLLs.
    # For the optional order check, mix two full path densities before length normalization.
    a,b=losses
    both=np.stack([a.sum(1),b.sum(1)])
    return float(a.mean()),float(-(logsumexp(-both,axis=0)-np.log(2)).mean()/a.shape[1])

def score(m,gs,cs):
    x=m.nll(gs,cs)
    y=m.nll([d[::-1] for d in gs],cs)
    return [(a,*pool((a,b))) for a,b in zip(x,y)]

def calib(rows):
    by={}
    for c in CATS:
        v=[r for r in rows if r["category"]==c]
        counts=np.array([r["scored_strokes"] for r in v])
        a=np.array([r["nll"] for r in v])
        by[c]={}
        for n in range(4,int(counts.max())+1):
            delta=np.abs(counts-n)
            rad=int(np.partition(delta,63)[63])
            sub=np.sort(a[delta<=rad])
            med=float(np.median(sub));mad=float(np.median(np.abs(sub-med)))
            by[c][str(n)]=dict(radius=rad,n=len(sub),median=med,mad=mad)
    return by

def reference(c,n,table):
    bins=table[c]
    k=max(4,min(int(n),max(map(int,bins))))
    return bins[str(k)]

def route(r,table,sorted_z):
    if r["nll"] is None:
        r.update(route="no_usable_stroke",z=None,percentile=None)
        return
    c,n=r["category"],r["scored_strokes"]
    if n<4 or not r.get("recognized",True):
        r.update(route="outside_training_filter",z=None,percentile=None)
        return
    b=reference(c,n,table)
    z=(r["nll"]-b["median"])/max(.05,1.4826*b["mad"])
    p=float(np.searchsorted(sorted_z[c],z,side="right")/len(sorted_z[c]))
    lane="typical" if p<=.25 else ("review" if p>=.90 else "variation")
    r.update(route=lane,z=z,percentile=p)

def table9(valid):
    table=calib(valid)
    zs={c:[] for c in CATS}
    for r in valid:
        b=reference(r["category"],r["scored_strokes"],table)
        zs[r["category"]].append((r["nll"]-b["median"])/max(.05,1.4826*b["mad"]))
    return table,{c:sorted(x) for c,x in zs.items()}

def summarize(rows):
    s=[r for r in rows if r["z"] is not None]
    agg={}
    for lane in sorted(set(r["route"] for r in rows)):
        q=[r for r in rows if r["route"]==lane]
        agg[lane]=dict(n=len(q),probe=sum(x["probe_match"] for x in q),
            shortened=sum(bool(x.get("short_indices")) for x in q),
            mean_strokes=float(np.mean([x["scored_strokes"] for x in q])))
    n=[r["scored_strokes"] for r in s]
    result=dict(n=len(rows),scored=sum(r["nll"] is not None for r in rows),calibrated=len(s),
        nll_mean=float(np.mean([r["nll"] for r in s])),probe=sum(x["probe_match"] for x in rows),
        glyph_sd_median=float(np.median([r["glyph_sd"] for r in s])),by_route=agg)
    for k in ("total_nll","nll","z"):
        result["spearman_"+k+"_strokes"]=float(spearmanr(n,[r[k] for r in s]).statistic)
    return result

def run():
    m=FrozenST()
    p=load_probe()
    report={}
    for split in ["valid","test","raw"]:
        rows,ds=unpack_split(split)
        ok=[i for i,d in enumerate(ds) if d]
        embs=m.encode([ds[i] for i in ok])
        cs=[rows[i]["category"] for i in ok]
        print(split,len(rows),"encoded",len(embs))
        vals=score(m,embs,cs)
        np.savez_compressed(TMP/(split+"_emb.npz"),values=np.concatenate(embs),ptr=np.cumsum([0]+list(map(len,ds))))
        if split=="raw":
            # Probe the original, unmasked human drawing. Only the density view drops short strokes.
            parents={c:lines(RAW/f"full_raw_{c}.ndjson") for c in CATS}
            source=[parents[r["category"]][r["line"]-1] for r in rows]
            assert all(str(a["key_id"])==b["key_id"] for a,b in zip(source,rows))
            imgs=rasterize([[np.array([x,y],np.float32).T for x,y,_ in a["drawing"]] for a in source])
        else:
            imgs=load_raster(split)[1]
        pred=infer(p,imgs)
        for i,(r,v) in enumerate(zip(rows,pred)):
            r.update(scored_strokes=len(ds[i]),probe_match=bool(CATS[v.argmax()]==r["category"]),
                probe_label=CATS[v.argmax()],probe_probability=float(v[CATS.index(r["category"])]),
                nll=None,total_nll=None,order_mixture_nll=None,glyph_sd=None,stroke_nll=[],glyph_nll=[])
        for i,(loss,avg,mix) in zip(ok,vals):
            g=loss.mean(1)
            rows[i].update(nll=avg,total_nll=float(loss.sum(1).mean()),order_mixture_nll=mix,
                glyph_sd=float(g.std()),stroke_nll=loss.mean(0).tolist(),glyph_nll=g.tolist())
        if split=="valid":
            table,sorted_z=table9(rows)
            dump(OUT/"calibration.json",dict(bins=table,sorted_z=sorted_z,glyph_seeds=GLYPHS))
        for r in rows:
            route(r,table,sorted_z)
        emit(OUT/(split+".jsonl"),rows)
        report[split]=summarize(rows)
        print(split,report[split]["by_route"])
        dump(OUT/"curation.json",report)

if __name__=="__main__":
    run()
