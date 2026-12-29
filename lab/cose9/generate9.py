"""Paired prompt / stroke-count controlled sampling. Preserve every output."""
from c9model import *
from probe9 import load_probe,load_raster,infer,rasterize
from sketch_data import decode

def descriptors(x):
    v=x.astype(np.float32).reshape(len(x),24,2,24,2).mean((2,4)).reshape(len(x),-1)
    return v/np.maximum(1e-6,np.linalg.norm(v,axis=1,keepdims=True))

def stats(rows):
    return dict(n=len(rows),valid=sum(x["valid"] for x in rows),
        correct=sum(bool(x["valid"] and x["probe_match"]) for x in rows),
        agreement=float(np.mean([bool(x["valid"] and x["probe_match"]) for x in rows])),
        unique_rasters=len(set(x["raster_id"] for x in rows)),
        canvas_excursions=sum(x["outside_unit_box"] for x in rows),
        nearest_train=float(np.mean([x["nn_train"] for x in rows])),
        within_class_distance=float(np.mean([x["distance"] for x in rows])))

def legacy(p):
    folder=ROOT/"output/scale/sketch"
    if not (folder/"samples.jsonl").exists():
        return {}
    old=lines(folder/"samples.jsonl")
    abc=np.load(folder/"samples.npz",allow_pickle=False)["tokens"]
    data=[r for r in old if r["category"] in {"cat","fish"}]
    valid=[r for r in data if r["valid"]]
    prob=infer(p,rasterize([decode(abc[r["index"]]) for r in valid]))
    for r,t in zip(valid,prob):
        r["new_match"]=CATS[t.argmax()]==r["category"]
    d={}
    for k in sorted(set(r["temperature"] for r in data)):
        rows=[r for r in data if r["temperature"]==k]
        d[str(k)]=dict(n=len(rows),valid=sum(r["valid"] for r in rows),correct=sum(r.get("new_match",False) for r in rows))
    return d

def generate():
    info=meta(OUT/"inventory.json")
    assert meta(OUT/"checkpoint.json")["sha256"]==CHECKSUM
    budgets={c:round(info["splits"]["train"]["by_class"][c]["p10_p50_p90"][1]) for c in CATS}
    m=FrozenST()
    keys=[(c,SEED+1000+j) for c in CATS for j in range(REPS)]
    sizes=[budgets[c] for c,s in keys]
    m.prompts(keys)
    glyphs=[m.hand[k] for k in keys]
    pack(OUT/"prompts.npz",glyphs)
    emit(OUT/"prompts.jsonl",[dict(prompt_index=i,category=c,glyph_seed=s,stroke_budget=sizes[i],
        label_strokes=len(glyphs[i])) for i,(c,s) in enumerate(keys)])
    rows=[];diags=[];latents=[]
    t0=time.perf_counter()
    for i,mode in enumerate(MODES):
        seed=SEED+2000+i
        diagrams,lam,conf=m.generate(keys,sizes,mode,seed)
        for j,((c,s),d,probs) in enumerate(zip(keys,diagrams,conf)):
            xy=np.concatenate(d)
            span=float(np.ptp(xy,axis=0).max())
            length=float(sum(np.linalg.norm(np.diff(v,axis=0),axis=1).sum() for v in d))
            fingerprint=sha(xy.astype("<f4").tobytes())
            sample_id=sha(f"{CHECKSUM}:{mode}:{j}:{seed}:{fingerprint}".encode())
            rows.append(dict(index=len(rows),id=sample_id,category=c,mode=mode,temperature=MODES[mode],
                sample_in_class=j%REPS,prompt_index=j,glyph_seed=s,batch_seed=seed,stroke_budget=len(d),
                valid=bool(span>1e-6 and length>1e-6),outside_unit_box=bool((xy<0).any() or (xy>1).any()),
                span=span,arc=length,xy_sha256=fingerprint,max_component_weights=probs.tolist()))
        diags.extend(diagrams)
        latents.extend(lam)
        print(mode,len(rows),round(time.perf_counter()-t0,2))
        pack(TMP/(mode+".npz"),diagrams)
    pack(OUT/"samples.npz",diags)
    np.savez_compressed(OUT/"latents.npz",values=np.concatenate(latents),stroke_ptr=np.cumsum([0]+list(map(len,latents))))
    p=load_probe()
    ims=rasterize(diags)
    resp=infer(p,ims)
    train_y,train_x=load_raster("train")
    train=descriptors(train_x)
    human_y,human_x=load_raster("test")
    human=descriptors(human_x)
    features=descriptors(ims)
    labels=np.array([CATS.index(r["category"]) for r in rows])
    for r,x,z in zip(rows,ims,resp):
        r.update(raster_id=sha(x.tobytes()),probe_label=CATS[z.argmax()],probe_match=CATS[z.argmax()]==r["category"],
                 probe_probability=float(z[CATS.index(r["category"])]))
    ref=[]
    for i,c in enumerate(CATS):
        ids=np.where(labels==i)[0]
        train_i=train[train_y==i]
        near=(features[ids]@train_i.T).max(1)
        for j,val in zip(ids,near):
            rows[j]["nn_train"]=float(val)
        for mode in MODES:
            ix=[j for j in ids if rows[j]["mode"]==mode]
            sim=features[ix]@features[ix].T
            dist=1-(sim.sum(1)-1)/(len(ix)-1)
            for j,val in zip(ix,dist):
                rows[j]["distance"]=float(val)
        q=human[human_y==i]
        ref.append(dict(category=c,within_class_distance=float(1-((q@q.T).sum(1)-1).mean()/(len(q)-1)),
                        nearest_train=float((q@train_i.T).max(1).mean())))
    emit(OUT/"samples.jsonl",rows)
    result=dict(budgets=budgets,n=len(rows),checkpoint=CHECKSUM,methods=MODES,prompts=len(keys),
        by_mode={mode:stats([r for r in rows if r["mode"]==mode]) for mode in MODES},
        by_category={c:{k:stats([r for r in rows if r["category"]==c and r["mode"]==k]) for k in MODES} for c in CATS},
        human=ref,shared_classes=["cat","fish"],point_baseline=legacy(p),
        shared={mode:stats([r for r in rows if r["mode"]==mode and r["category"] in {"cat","fish"}]) for mode in MODES},
        sha256={name:filehash(OUT/name) for name in ("samples.jsonl","samples.npz","latents.npz","prompts.npz","prompts.jsonl")})
    dump(OUT/"generation.json",result)
    for k,r in result["by_mode"].items():
        print(k,r["valid"],r["correct"],round(r["within_class_distance"],3))
    print("old",result["point_baseline"])

if __name__=="__main__":
    generate()
