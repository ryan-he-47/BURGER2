"""Bounded crossover panel. The physical teacher never sees a handwriting prompt or likelihood score."""
from c9data import *
from station import Layout,build
from rig import DEFAULTS,Patch
from scan_rig import RayProbe
from robot import model
from tasks import curves
from teacher import trial
from registry import intent

RUN=OUT/"physics"
PANEL={c:("bottle" if c in {"ant","cat","elephant","fish","giraffe"} else "ycb_apple") for c in CATS}

def generated_source(row,diagram):
    assert row["valid"] and row["xy_sha256"]==sha(np.concatenate(diagram).astype("<f4").tobytes())
    return dict(origin="st_uni_dc",category=row["category"],key_id=row["id"],time_ms=None,
        y_down=True,order="predicted",xy=[s.tolist() for s in diagram],
        provenance=dict(checkpoint=CHECKSUM,step=270000,decoder=row["mode"],temperature=row["temperature"],
            prompt_index=row["prompt_index"],glyph_seed=row["glyph_seed"],batch_seed=row["batch_seed"],
            stroke_budget=row["stroke_budget"],budget_origin="class median from historical training split",
            vector_sha256=row["xy_sha256"],sample_index=row["index"]))

def historical_source(row,diagram):
    h=meta(OUT/"inventory.json")["sha256"]["precached_test.npz"]
    idx=row["cache_index"]
    return dict(origin="quickdraw-precache",category=row["category"],key_id=sha(f"{h}:{idx}".encode()),
        xy=[s.tolist() for s in diagram],time_ms=None,y_down=True,order="human_filtered",
        provenance=dict(attribution="Google, Inc.",license="CC BY 4.0",file_sha256=h,cache_index=idx,
            source="Quick, Draw!",processing="20 ms, cap 76, lengths > 4",split="test"))

def store(row,tag,src):
    c=row["category"]
    asset=PANEL[c]
    path=RUN/"sources"/(src["key_id"]+".json")
    if path.exists():
        assert meta(path)==src
    else:
        dump(path,src)
    noun="bottle" if asset=="bottle" else "apple"
    return dict(id=c+"__"+tag,asset=asset,tag=tag,source=src["key_id"],origin=src["origin"],
        source_index=row["index"],percentile=row.get("percentile"),spec=intent(asset,c,"medium","center"),
        instruction=f"Draw a medium-sized {c} in the center of the marked area on the {noun}.",
        probe_match=row["probe_match"],speed=.52,skipped=row.get("sample_in_class",0))

def freeze():
    test=lines(OUT/"test.jsonl")
    ds=unpack(TMP/"test.npz")
    samples=lines(OUT/"samples.jsonl")
    xy=unpack(OUT/"samples.npz")
    tasks=[]
    for c in CATS:
        for p in (.1,.5,.9):
            r=min((x for x in test if x["category"]==c),key=lambda q:(abs(q['percentile']-p),q['cache_index']))
            tasks.append(store(r,"human_"+str(round(100*p)),historical_source(r,ds[r["index"]])))
        for mode in MODES:
            r=next(x for x in samples if x["category"]==c and x["mode"]==mode and x["valid"])
            tasks.append(store(r,mode,generated_source(r,xy[r["index"]])))
    path=RUN/"requests.jsonl"
    assert len(set(t["id"] for t in tasks))==len(tasks)==81
    if path.is_file():
        assert lines(path)==tasks,"already frozen with different inputs"
    else:
        emit(path,tasks)
    print("Frozen",len(tasks),"requests",sum(t["skipped"] for t in tasks),"skipped")

def execute(cat):
    assert cat in CATS
    asset=PANEL[cat]
    p=Patch(asset)
    cfg=DEFAULTS[asset]
    m=build(cfg,p,Layout())
    probe=RayProbe(model(p,"nominal"))
    for r in lines(RUN/"requests.jsonl"):
        if r["spec"]["category"]!=cat:
            continue
        src=meta(RUN/"sources"/(r["source"]+".json"))
        tgt,strokes=curves(p,src,r["spec"])
        path=RUN/"episodes"/r["id"]/"entry.json"
        e=meta(path) if path.is_file() else trial(RUN,r["id"],cfg,p,Layout(),src,tgt,strokes,r["spec"],
                                                  speed=r["speed"],m=m,probe=probe)
        assert e["source_id"]==r["source"] and e["spec"]==r["spec"]

def summarize():
    rows=[]
    for r in lines(RUN/"requests.jsonl"):
        e=meta(RUN/"episodes"/r["id"]/"entry.json")
        assert e["source_id"]==r["source"] and e["spec"]==r["spec"]
        m=e.get("metrics",{})
        replay=e.get("replay",{}).get("verified",False)
        assert not m or replay
        rows.append(dict(**r,accepted=e["accepted"],replayed=replay,failed=e["failed"],error=e.get("error"),
            length_mm=m.get("target_length_mm"),seconds=m.get("duration_s"),coverage=m.get("coverage_075"),
            excess=m.get("excess_075"),force_N=m.get("peak_force_N"),shift_mm=m.get("peak_shift_mm"),
            tilt_deg=m.get("peak_contact_tilt_deg"),span_error_mm=m.get("layout",{}).get("span_error_mm")))
    def agg(x):
        return dict(n=len(x),accepted=sum(r["accepted"] for r in x),replayed=sum(r["replayed"] for r in x),
            recognized=sum(r["probe_match"] for r in x),both=sum(r["accepted"] and r["probe_match"] for r in x),
            failures=dict(Counter(f for r in x for f in r["failed"])))
    emit(RUN/"outcomes.jsonl",rows)
    report=dict(overall=agg(rows),human=agg([r for r in rows if r["tag"].startswith("human")]),
        generated=agg([r for r in rows if r["tag"] in MODES]),
        by_mode={m:agg([x for x in rows if x["tag"]==m]) for m in dict.fromkeys(r["tag"] for r in rows)})
    dump(RUN/"summary.json",report)
    print(report["overall"])

if __name__=="__main__":
    for step in sys.argv[1:]:
        if step=="freeze":
            freeze()
        elif step=="summary":
            summarize()
        else:
            execute(step)
