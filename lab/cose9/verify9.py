"""Audit cross-links, novel outputs, model interfaces and detailed simulation traces."""
from c9data import *
from station9 import RUN
from quality import sha_array
from physics import replay
from station import Layout,build
from rig import DEFAULTS,Patch

def run():
    assert filehash(CKPT)==CHECKSUM==meta(OUT/"checkpoint.json")["sha256"]
    assert meta(OUT/"probe.json")["sha256"]==filehash(OUT/"probe9.pt")
    for k,h in meta(OUT/"generation.json")["sha256"].items():
        assert filehash(OUT/k)==h
    sample=lines(OUT/"samples.jsonl")
    asks=lines(OUT/"prompts.jsonl")
    result=lines(RUN/"outcomes.jsonl")
    ds=unpack(OUT/"samples.npz")
    assert len(result)==81 and len(asks)==288 and len(sample)==len(ds)==1728
    with np.load(OUT/"latents.npz") as q:
        assert q["values"].shape==(sum(map(len,ds)),16) and np.isfinite(q["values"]).all()
        assert np.array_equal(np.diff(q["stroke_ptr"]),list(map(len,ds)))
    human=lines(OUT/"test.jsonl")
    raw=lines(OUT/"raw.jsonl")
    assert len(human)==9216
    valid=lines(OUT/"valid.jsonl")
    assert len(valid)==9216
    matches=set((m["split"],m["index"]) for r in raw for m in r["matched"])
    assert all((s,q["cache_index"]) not in matches for s,v in [("valid",valid),("test",human)] for q in v)
    for r in raw+valid+human:
        if r["scored_strokes"]:
            assert abs(np.mean(r["stroke_nll"])-r["nll"])<2e-4
            assert abs(np.mean(r["glyph_nll"])-r["nll"])<2e-4
    for r in result:
        d=RUN/"episodes"/r["id"]
        e=meta(d/"entry.json")
        assert e["replay"]["verified"] and e["accepted"]==r["accepted"] and e["source_id"]==r["source"]
        source=meta(RUN/e["files"]["source"])
        if r["tag"] in MODES:
            p=sample[r["source_index"]]
            assert p["mode"]==r["tag"] and p["id"]==r["source"] and p["sample_in_class"]==0
            np.testing.assert_array_equal(np.concatenate(source["xy"]),np.concatenate(ds[p["index"]]))
        with np.load(d/"plan.npz") as a,np.load(d/"dynamics.npz") as y:
            assert e["replay"]["action_sha256"]==sha_array(a["action"])
            assert e["replay"]["qpos_sha256"]==sha_array(y["qpos"])
            assert e["replay"]["force_sha256"]==sha_array(y["fn"])
            if r["id"] in ("cat__t035","bird__t035"):
                k=r["asset"]
                m=build(DEFAULTS[k],Patch(k),Layout())
                again,other=replay(m,y["qpos"][0],a["action"])
                for key in y.files:
                    np.testing.assert_array_equal(y[key],again[key])
                proof=meta(OUT/"film"/(r["id"]+".json"))
                assert proof["sha256"]==filehash(OUT/"film"/(r["id"]+".mp4")) and proof["proof"]==e["replay"]
                print("re-executed",r["id"],len(a["action"]),len(y["fn"]))
    req=OUT/"requests/score_cat.jsonl"
    if req.is_file():
        q=lines(req)[0]
        r=next(x for x in raw if x["key_id"]==q["key_id"])
        assert abs(r["nll"]-q["nll"])<.001 and r["route"]==q["route"]
    fp=OUT/"requests/cat.jsonl"
    if fp.exists():
        assert lines(fp)[0]["source"]==meta(RUN/meta(RUN/"episodes/cat__t035/entry.json")["files"]["source"])
    print("Verified",len(sample),"samples,",len(raw),"source rows,",len(result),"detailed simulation logs")

if __name__=="__main__":
    run()
