"""Fail closed on changes to the examples used in the offline review page."""
from source import *
from zipfile import ZipFile
import numpy as np

def main():
    report=load(OUT/"audit.json")
    d=OUT/"dataset"
    trials=report["core"]
    verified=load(OUT/"film/verified.json")
    assert len(verified)==4 and sum(v["frames"] for v in verified.values())==1723
    assert report["totals"]["replayed"]==70 and report["totals"]["max_diff"]==0.
    assert len(trials)==78 and len(report["extra"])==14
    for key in ["heart","star"]:
        for split,n in [("dev",6),("held",2)]:
            x=[t for t in trials if t["category"]==key and t["mode"]=="draw" and t["split"]==split]
            assert len(x)==6 and sum(r["passed"] for r in x)==n
            if split=="held":assert [r["demo"] for r in x if r["passed"]]==[7,10]
    assert sum(t["passed"] for t in report["extra"] if t["branch"]=="recovery")==8
    for m in ("draw","air","hold"):
        x=next(r for r in trials if r["category"]=="heart" and r["demo"]==9 and r["mode"]==m)
        assert x["fail"]==["place"] and x["release"]["early_s"]>2
        assert abs(x["release"]["contact_lost_s"]-(.296 if m=="draw" else .332))<1.e-9
    guards=[load(p) for p in (OUT/"guarded").glob("*/9_*/outcome.json")]
    assert len(guards)==6 and all(t["status"]=="aborted" and "stopped at" in t["why"] for t in guards)
    for key,z in verified.items():
        assert z["sha256"]==fingerprint(OUT/"film"/(key+".mp4"))
        assert load(OUT/z["source"]/"replay.json")["peak_error"]==0.
    up=OUT/"upright_slow"
    pr=load(up/"parquet_replay.json")
    assert pr["table_sha256"]==fingerprint(up/"episode_925.parquet")
    assert pr["physically_passed"] and pr["guard_tick"] is None and pr["frames"]==502 and pr["matched_source"]==157
    assert pr["peak_object_mm"]<.005 and not pr["exact_float64"]
    assert all(x["passed"] for x in load(up/"summary.json").values())
    assert load(OUT/"upright/summary.json")["draw"]["fail"]==["torque_limit"]
    assert load(OUT/"conversion.json")["unique"] and load(up/"parquet.json")["rgb_decoded"]==1506
    with np.load(up/"episode_925.npz") as a,np.load(DIR/"lerobot925.npz") as b:
        np.testing.assert_array_equal(a["action_source_osc"][a["source_frame_index"]>=0],b["action"])
    totals=load(d/"summary.json")
    assert totals["episodes"]==18 and totals["frames"]==6966 and totals["rgb_steps"]==1511
    assert len(load(d/"rgb/contrasts.json"))==2
    for t in load(d/"rgb/contrasts.json"):
        assert t["command"]==85 and min(t["rgb"])>t["command"]
    with ZipFile(OUT/"state_examples.zip") as z:
        assert z.testzip() is None
        for f in z.namelist():assert z.read(f)==(d/f).read_bytes()
    more=load(OUT/"auto/followup.json")
    assert more["summary"]["ids"]==[12,13,15,16,17,18] and more["summary"]["accepted"]==6
    for v in more["results"]:
        assert v["passed"] and v["design"]==fingerprint(Path(__file__).with_name("FOLLOWUP.md"))
        for x in v["modes"].values():
            assert x["replay_max"]==0. and fingerprint(OUT/x["simulation"]/"actions.npz")==x["sha256"]
    hashes={k:fingerprint(OUT/k) for k in ("audit.json","dataset/index.jsonl","state_examples.zip",
            "film/verified.json","upright_slow/episode_925.parquet","auto/followup.json")}
    dump(OUT/"evidence.json",dict(verified=True,files=hashes))
    print("Verified native inputs, 70 logged replays, 18 exported samples, 4 films, 6 follow-up pairs and Parquet readback.")
if __name__=="__main__":main()
