"""Synthetic controls on the historical held-out panel. Keep pairs together when resampling."""
from curate9 import *
from scipy.stats import rankdata
from scipy.special import ndtri

def auc(a,b):
    n,m=len(a),len(b)
    rank=rankdata(np.r_[a,b])
    return float((rank[n:].sum()-m*(m+1)/2)/(n*m))

def compare(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return dict(auc=auc(a,b),median_delta=float(np.median(b-a)),
                paired_higher=float(np.mean(b>a)),n=len(b))

def panel(name,n):
    rows,ds=unpack_split(name)
    ids=sorted([i for c in CATS for i in [r["index"] for r in rows if r["category"]==c][:n]])
    return [rows[i] for i in ids],[ds[i] for i in ids]

def corrupt(d,mode,rng):
    if mode=="noise":
        sigma=.03*float(np.ptp(np.concatenate(d),axis=0).max())
        return [s+rng.normal(size=s.shape,scale=sigma).astype(np.float32) for s in d]
    if mode=="shuffle_points":
        return [rng.permutation(s) for s in d]
    if mode=="reverse_direction":
        return [s[::-1] for s in d]
    if mode=="reverse_order":
        return d[::-1]
    if mode=="wrong_label":
        return d
    raise ValueError(mode)

def controls(m):
    rows,ds=panel("test",256)
    ref=lines(OUT/"test.jsonl")
    a=np.array([[ref[r["index"]][k] for r in rows] for k in ("nll","order_mixture_nll")])
    result={}
    rng=np.random.default_rng(SEED+3)
    for mode in ("wrong_label","noise","shuffle_points","reverse_direction","reverse_order"):
        cs=[r['category'] for r in rows]
        if mode=="wrong_label":
            cs=[CATS[(CATS.index(c)+rng.integers(1,len(CATS)))%len(CATS)] for c in cs]
        ds2=[corrupt(d,mode,rng) for d in ds]
        emb=m.encode(ds2)
        b=np.array([[v,w] for g,v,w in score(m,emb,cs)]).T
        if mode=="reverse_order":
            assert np.max(np.abs(a[1]-b[1]))<.002
            b[1]=a[1] # Exactly the same mixture. Remove floating-point noise on ties.
        result[mode]=dict(nll=compare(a[0],b[0]),order_mixture=compare(a[1],b[1]))
        print(mode,result[mode]["nll"]["auc"],result[mode]["order_mixture"]["auc"])
        dump(OUT/"perturbations.json",result)

def candidates(d):
    # Boundary j denotes the first point of the right stroke. Compare only lossless, admissible splits.
    span=max(float(np.ptp(np.concatenate(d),axis=0).max()),1e-8)
    points=[]
    for i,s in enumerate(d):
        if len(s)<10:
            continue
        gap=np.linalg.norm(np.diff(s,axis=0),axis=1)/span
        points.extend((float(gap[j-1]),i,j) for j in range(5,len(s)-4))
    return sorted(points,reverse=True)[:5]

def loss(m,ds,cs):
    result=[]
    for k in chunks(len(ds),2048):
        emb=m.encode(ds[k])
        result.extend([float(x.mean()) for x in m.nll(emb,cs[k],seeds=[GLYPHS[0]])])
    return np.array(result)

def missed_lifts(m):
    # Same fixed per-class subset for each split. Candidates and thresholds see no test labels.
    rows=[]; ds=[]; queries=[]; cs=[]
    rng=np.random.default_rng(SEED+7)
    for name in ("valid","test"):
        items,diagrams=panel(name,128)
        for r,d in zip(items,diagrams):
            possible=[i for i in range(len(d)-1) if len(d[i])+len(d[i+1])<=CAP]
            truth=None
            seqs=[d]
            if name=="test" and possible:
                i=int(rng.choice(possible))
                truth=(i,len(d[i]))
                seqs.append(d[:i]+[np.vstack(d[i:i+2])]+d[i+2:])
            for corrupt,dg in enumerate(seqs):
                real=truth if corrupt else None
                row=dict(split=name,index=r["index"],category=r["category"],corrupt=bool(corrupt),
                    eligible=bool(possible),truth=real,candidates=[],loss_index=len(queries))
                queries.append(dg)
                cs.append(r["category"])
                for gap,i,j in candidates(dg):
                    row["candidates"].append(dict(index=len(queries),at=(i,j),jump=gap))
                    queries.append(dg[:i]+[dg[i][:j],dg[i][j:]]+dg[i+1:])
                    cs.append(r["category"])
                rows.append(row)
    print("lift cases",len(rows),"queries",len(queries))
    nll=loss(m,queries,cs)
    for r in rows:
        r["nll"]=float(nll[r.pop("loss_index")])
        for q in r["candidates"]:
            q["gain"]=r["nll"]-float(nll[q.pop("index")])
    val=[r for r in rows if r["split"]=="valid"]
    refs={k:np.sort([q[k] for x in val for q in x["candidates"]]) for k in ("gain","jump")}
    for r in rows:
        for q in r["candidates"]:
            # Equal-weight sum of two normal scores, using only original validation candidate ranks.
            q["combined"]=float(sum(ndtri((np.searchsorted(v,q[k])+.5)/(len(v)+1)) for k,v in refs.items()))
        for k in ("gain","jump","combined"):
            best=max(r["candidates"],key=lambda x:x[k],default=None)
            r[k]=best[k] if best else -1e8
            r[k+"_location"]=best["at"] if best else None
    test=[r for r in rows if r["split"]=="test" and not r["corrupt"]]
    clean=[r for r in test if r["eligible"]]
    dirty=[r for r in rows if r["corrupt"]]
    assert [x["index"] for x in clean]==[x["index"] for x in dirty]
    report=dict(valid=len(val),test=len(test),pairs=len(dirty),dropped=len(test)-len(dirty),
        k=5,seed=SEED+7,glyph_seed=GLYPHS[0],no_candidates=sum(not q["candidates"] for q in rows),
        oracle_recall=float(np.mean([any(q['at']==r["truth"] for q in r["candidates"]) for r in dirty])))
    for k in ("nll","jump","gain","combined"):
        t=float(np.quantile([x[k] for x in val],.95))
        pred=np.array([x[k]>t for x in dirty])
        item=dict(threshold=t,clean_fpr=float(np.mean([x[k]>t for x in test])),sensitivity=float(pred.mean()),
            **compare([x[k] for x in clean],[x[k] for x in dirty]))
        if k!="nll":
            hit=np.array([x[k+"_location"]==x["truth"] for x in dirty])
            item.update(localized=float(hit.mean()),detected_and_localized=float((pred&hit).mean()))
        report[k]=item
        print("lift",k,item)
    dump(OUT/"lift.json",report)
    emit(OUT/"lift_cases.jsonl",rows)

if __name__=="__main__":
    net=FrozenST()
    if "lift" not in sys.argv:
        controls(net)
    missed_lifts(net)
