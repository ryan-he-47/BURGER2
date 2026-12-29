"""Run with Python 3.10+ and NumPy. The archive is self-contained for this check."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json, re, sys, gzip
import numpy as np

def digest(p):
    h=sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_text("utf-8"))

def records(p):
    return [json.loads(s) for s in p.read_text("utf-8").splitlines() if s]

def safe(p,root):
    assert p.resolve().is_relative_to(root.resolve()) and p.is_file(),p
    return p

def check_english(text):
    assert not re.search(r"[\u3400-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]|[A-Z]:[\\/]|file[:]/[/]|\"zh\"\s*:",text)

def policy(p,n,d,a):
    with np.load(p,allow_pickle=False) as x:
        assert set(x.files)=={"action","observation_state","next_state","timestamp"}
        assert x["observation_state"].shape==(n,d) and x["action"].shape==(n,a)
        for k in x:
            assert np.isfinite(x[k]).all()
        np.testing.assert_array_equal(x["next_state"][:-1],x["observation_state"][1:])
        np.testing.assert_allclose(x["timestamp"],np.arange(n)/20,atol=1e-10,rtol=0)
        return x["action"],x["observation_state"][0]

def check_surface(root):
    rows=records(root/"index.jsonl")
    assert len(rows)==len({r["id"] for r in rows})==119
    report=read(root/"summary.json")
    for panel,counts in report.items():
        sub=[r for r in rows if r["panel"]==panel]
        assert (len(sub),sum(x["accepted"] for x in sub),sum(x["frames"] for x in sub))==(counts["episodes"],counts["accepted"],counts["frames"])
    assert sum(r["accepted"] for r in rows)==112
    table={}
    for r in rows:
        files={k:safe(root/path,root) for k,path in r["files"].items()}
        source=read(files["source"])
        assert source["key_id"]==r["source_id"] and source["category"]==r["spec"]["category"]
        assert r["proof"]["verified"] and r["accepted"]==(not r["failed"])
        n=r["frames"]
        d,a=(8,7) if r["layout"]=="fixed" else (17,15)
        act,first=policy(files["policy"],n,d,a)
        if "action_sha256" in r["proof"]:
            assert sha256(act.tobytes()).hexdigest()==r["proof"]["action_sha256"]
        table[r["id"]]=(first,act,r)
        with np.load(files["target"]) as t,np.load(files["ink"]) as m,np.load(files["truth"]) as y:
            assert len(t["offsets"])==len(source["xy"])+1 and t["offsets"][-1]==len(t["uv"])
            assert t["xyz_O"].shape==t["normal_O"].shape==(len(t["uv"]),3)
            assert m["xyz_O"].shape==(len(m["physics_step"]),3) and len(m["uv"])>0
            assert (np.diff(m["physics_step"])>=0).all() and 0<=min(m["physics_step"])<=max(m["physics_step"])<25*n
            assert y["normal_force_N"].shape==(n,25) and y["T_world_object"].shape==(n,4,4)
            if "force_sha256" in r["proof"]:
                assert sha256(y["normal_force_N"].tobytes()).hexdigest()==r["proof"]["force_sha256"]
            np.testing.assert_array_equal(y["initial_qpos"][:d],first)
            np.testing.assert_allclose(y["normal_force_N"].max(),r["metrics"]["peak_force_N"],atol=1e-5)
            np.testing.assert_allclose(y["T_world_object"][:,3],np.tile([0,0,0,1],(n,1)),atol=1e-7)
            assert abs(float(t["span_m"])-r["geometry"]["span_m"])<1e-7
    pairs=records(root/"pairs.jsonl")
    assert len(pairs)==6 and len(records(root/"eligibility.jsonl"))==616 and len(records(root/"text_only.jsonl"))==128
    for r in pairs:
        a,b=table[r["base"]],table[r["id"]]
        np.testing.assert_array_equal(a[0],b[0])
        assert not np.array_equal(a[1],b[1])
        assert [k for k in a[2]["spec"] if a[2]["spec"][k]!=b[2]["spec"][k]]==[r["axis"]]
    for r in records(root/"annotations.jsonl"):
        assert table[r["id"]][2]["instruction"]==r["instruction"] and r["audit"]["accepted"] and not r["audit"]["false_accept_axes"]
    print("Surface",len(rows),"replayed,",sum(r["frames"] for r in rows),"commands")

def check_libero(root):
    rows=records(root/"index.jsonl")
    assert len(rows)==18 and len({r["source_demo"] for r in rows})==8
    states=0
    for r in rows:
        n=r["frames"]
        files={k:safe(root/v,root) for k,v in r["files"].items()}
        for k,p in files.items():
            assert digest(p)==r["checksums"][k]
        act,_=policy(files["policy.npz"],n,17,14)
        with np.load(files["truth.npz"]) as t:
            ix=t["source_index"]
            c=r["cut"]
            np.testing.assert_array_equal(ix,np.r_[np.arange(c),np.full(r["inserted"],-1),np.arange(c,r["source_frames"])])
            assert sha256(act[ix>=0,:7].tobytes()).hexdigest()==r["source_sha256"]
            np.testing.assert_array_equal(np.flatnonzero(t["normal_force_N"].ravel()>=.035),t["ink_step"])
            assert t["inside_after"][-1] and (ix[t["ink_step"]//25]==-1).all()
            assert read(files["art.json"])["category"]==r["spec"]["pattern"]
        if "rgb" in r:
            p=root/r["rgb"]
            assert digest(p)==read(p.with_suffix(".json"))["sha256"]
            with np.load(p) as q:
                assert q["rgb"].shape==(n,3,128,128,3)
                states+=n
    assert states==1511 and sum(r["frames"] for r in rows)==6966
    folder=root/"additional"
    assert read(folder/"parquet.json")["parquet_sha256"]==digest(folder/"episode_925.parquet")
    with np.load(folder/"episode_925.npz") as q:
        ix=q["source_frame_index"]
        assert len(ix)==502
        np.testing.assert_array_equal(ix[ix>=0],np.arange(157))
    extra=records(root/"reuse/index.jsonl")
    assert len(extra)==8
    for r in extra:
        src=next(x for x in rows if x["source_demo"]==r["source_demo"])
        act,_=policy(root/"reuse"/r["files"]["policy"],r["frames"],17,14)
        with np.load(root/"reuse"/r["files"]["truth"]) as a:
            ids=a["source_index"]
            assert sha256(act[ids>=0,:7].tobytes()).hexdigest()==src["source_sha256"]
            np.testing.assert_array_equal(ids[ids>=0],np.arange(r["source_frames"]))
            assert bool(len(a["ink_step"]))==(r["mode"]=="draw")
            assert r["replay_max"]<=2e-7
        assert read(root.parent/"surface/strokes"/(r["source_id"]+".json"))["category"]==r["category"]
    print("LIBERO",len(rows),"episodes,",states,"three-view steps, a separate Parquet sample and",len(extra),"crossover controls")

def check_sketches(root):
    raw=records(root/"raw.jsonl")
    manifest=records(root/"manifest.jsonl")
    advice=records(root/"review_lifts.jsonl")
    with gzip.open(root/"human.jsonl.gz","rt",encoding="utf8") as f:
        ids=[str(json.loads(s)["key_id"]) for s in f]
    assert len(raw)==len(manifest)==len(advice)==len(set(ids))==len(ids)==9000
    matched=set()
    for i,r in enumerate(raw):
        assert r["key_id"]==manifest[i]["key_id"]==ids[i]==advice[i]["key_id"]
        assert len(r["short_indices"])+r["scored_strokes"]==r["raw_strokes"]
        assert len(r["stroke_nll"])==r["scored_strokes"]
        assert (r["nll"] is None)==(r["scored_strokes"]==0)
        assert (r["z"] is not None)==r["eligible_cache"]
        assert bool(r["matched"])==r["eligible_cache"]
        matched.update((q["split"],q["index"]) for q in r["matched"])
    assert len(matched)==5647
    sam=records(root/"samples.jsonl")
    prompts=records(root/"prompts.jsonl")
    assert len(sam)==len({r["id"] for r in sam})==1728 and len(prompts)==288
    for f,h in read(root/"generation.json")["sha256"].items():
        assert digest(root/f)==h
    for name in ("raw","valid","test","samples","prompts"):
        rows=records(root/(name+".jsonl"))
        if name in ("test","valid"):
            assert len(rows)==9216 and not any((name,r["cache_index"]) in matched for r in rows)
        with np.load(root/(name+("_view" if name in ("test","valid","raw") else "")+".npz")) as d:
            x,s,a=d["xy"],d["stroke_ptr"],d["diagram_ptr"]
            assert len(a)==len(rows)+1 and a[0]==s[0]==0 and a[-1]==len(s)-1 and s[-1]==len(x)
            assert np.isfinite(x).all() and (np.diff(s)>0).all()
            for i,r in enumerate(rows):
                count=r["label_strokes"] if name=="prompts" else r.get("scored_strokes",r.get("stroke_budget"))
                assert a[i+1]-a[i]==count
                if name=="samples":
                    q=prompts[r["prompt_index"]]
                    assert q["category"]==r["category"] and q["stroke_budget"]==count and q["glyph_seed"]==r["glyph_seed"]
                    assert sha256(x[s[a[i]]:s[a[i+1]]].tobytes()).hexdigest()==r["xy_sha256"]
    print("Sketches",len(raw),"raw,",len(sam),"generated,",len(prompts),"handwritten prompts")

def main(root):
    if not __debug__:
        raise RuntimeError("Run without optimization to enable all assertions.")
    hashes=root/"files.sha256"
    if hashes.exists():
        entries=[r.split("  ",1) for r in hashes.read_text("utf-8").splitlines()]
        for h,k in entries:
            assert digest(safe(root/k,root))==h,k
    for p in root.rglob("*"):
        if p.suffix in (".md",".json",".jsonl",".txt",".csv",".py"):
            check_english(p.read_text("utf-8"))
        if p.suffix==".npz":
            with np.load(p,allow_pickle=False) as q:
                for k in q.files:
                    if q[k].dtype.kind in ("U","S"):
                        check_english(str(q[k].tolist()))
    check_surface(root/"surface")
    check_libero(root/"libero")
    check_sketches(root/"cose9")
    print("PASS")

if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
