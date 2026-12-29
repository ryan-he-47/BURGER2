"""Join the layers, audit the semantic contract and publish explicit inclusion lists."""
from collections import defaultdict,Counter
from pathlib import Path
import re
import numpy as np
from registry import *
from counterpairs import contrasts,audit_pair
from rewrite import norm,skeleton
from annotate import LANG,guard

def polish(x,l):
    if l!="zh":
        return x
    x=x.replace("高马克杯","高身马克杯")
    if x.startswith("请在") and x.endswith(("吗？","吗?")):
        x="能"+x[1:]
    return x

def path(root):
    return root.relative_to(DEST).as_posix()

def rule_tag(r):
    if "square_frame_and_pattern" in r["flags"]:
        return "FRAME"
    if "similar_carrier_and_pattern" in r["flags"]:
        return "SAME"
    return "CLEAR"

def join():
    manifest=read_json(DEST/"manifest.json")
    assert manifest["lexicon_hash"]==hash_file(ROOT/"lab/labels/scalelex/catalog.json")
    assert manifest["panel_hash"]==hash_file(DEST/"tasks.jsonl")
    annot={a["id"]:a for a in rows("anchored/annotations")}
    panel=rows("tasks")
    assert len(panel)==len(annot)==len(set(r["id"] for r in panel))
    scanned=read_json(ROOT/"assets/scans/manifest.json")
    available={r["category"] for r in rows("index") if r["placed"]}
    actual=Counter()
    opinions=Counter()
    edits=Counter()
    skeletons=defaultdict(Counter)
    reasons=Counter()
    seen=set()
    out=[]
    challenges=[]
    probes=[]
    for r in panel:
        rid,task,t=r["id"],r["spec"],r["lex"]
        assert instructions(**{k:task[k] for k in t})==t
        assert r["asset_sha256"]==scanned[task["asset"]]["sha256"]
        home=DEST/r["rig"]/"episodes"/rid
        e=read_json(home/"entry.json")
        assert e["source_id"]==r["source_id"] and e["spec"]==task
        src=DEST/"sources"/(r["source_id"]+".json")
        drawing=read_json(src)
        assert drawing["category"]==t["category"] and drawing["key_id"]==r["source_id"]
        assert e["accepted"]==bool(not e["failed"])
        m=e.get("metrics",{})
        verified=e.get("replay",{}).get("verified",False)
        if e["accepted"]:
            assert verified and m["layout"]["clean_layout"] and m["layout"]["correct_pos"] and m["layout"]["correct_size"]
        if m:
            with np.load(home/"ink.npz") as ink, np.load(home/"target.npz") as tgt:
                unit=float(tgt["patch_span_m"])
                np.testing.assert_allclose(tgt["center_m"],POS[task["position"]]*unit)
                np.testing.assert_allclose(tgt["span_m"],SIZES[task["size"]]*unit)
                assert drawing["time_ms"] is None or sum(map(len,drawing["time_ms"]))==len(tgt["uv"])
                lo,hi=ink["uv"].min(0),ink["uv"].max(0)
                dc=np.linalg.norm(.5*(lo+hi)-tgt["center_m"])*1000
                dl=abs((hi-lo).max()-float(tgt["span_m"]))*1000
                np.testing.assert_allclose([dc,dl],[m["layout"]["center_error_mm"],m["layout"]["span_error_mm"]],atol=.0001)
        label=annot[rid]
        assert label["task"]==t
        sentences={}
        for lang in LANG:
            raw=label["text"][lang]
            x=sentences[lang]=polish(raw,lang)
            if x!=raw:
                edits["surface_fixes"]+=1
            assert not guard(x,lang,t),(lang,x,guard(x,lang,t))
            check=audit_pair(x,lang,t)
            assert check["accepted"] and not check["false_accept_axes"],(rid,lang,x,check)
            edits["unchanged" if norm(raw)==norm(lex.canonical(lang,t)) else "rephrased"]+=1
            edits[label["method"][lang]]+=1
            skeletons[lang][skeleton(x,t,lang)]+=1
        for cf in contrasts(t):
            assert cf["target"]["category"] in available
            assert [k for k in t if t[k]!=cf["target"][k]]==[cf["axis"]]
            for l in LANG:
                assert not guard(cf[l],l,cf["target"])
                assert guard(cf[l],l,t)
            probes.append(dict(base=rid,**cf,execution="text_only"))
        advice=label["opinion"]
        tag=rule_tag(r)
        opinions[tag+" -> "+advice]+=1
        identity=(task["asset"],r["source_id"],task["position"],task["size"],r["rig"])
        duplicate=identity in seen
        seen.add(identity)
        flags=r["flags"]+([] if tag==advice else ["local_model_disagrees"])
        if duplicate:
            flags+=["duplicate"]
        reasons.update(flags)
        route=("failed_physics" if not e["accepted"] else "duplicate" if duplicate else
               "challenge" if flags else "core")
        record=dict(id=rid,rig=r["rig"],spec=task,text=sentences,origin=r["origin"],
            source_id=r["source_id"],source=path(src),asset_sha256=r["asset_sha256"],
            episode=path(home/"entry.json"),verified=verified,passed=e["accepted"],failed=e["failed"],
            flags=flags,model_tag=advice,rule_tag=tag,route=route,
            metrics={k:m.get(k) for k in ("coverage_075","excess_075","peak_force_N","layout")})
        if flags:
            challenges.append(dict(id=rid,route=route,flags=flags,rule=tag,model=advice))
        out.append(record)
        actual[route]+=1
    json_lines(DEST/"joined.jsonl",out)
    json_lines(DEST/"review.jsonl",challenges)
    json_lines(DEST/"text_only.jsonl",probes)
    for route in ("core","challenge","failed_physics"):
        json_lines(DEST/(route+".jsonl"),[x for x in out if x["route"]==route])
    pairs=rows("contrasts/pairs")
    assert len(pairs)==6 and len(probes)==4*len(panel)
    model=read_json(DEST/"anchored/model.json")
    base=DEST/"annotations.jsonl"
    result=dict(executions=len(out),accepted=sum(r["passed"] for r in out),
        verified=sum(r["verified"] for r in out),routes=dict(actual),soft_flags=dict(reasons),
        strict_wrong_target_checks=2*len(probes),wrong_target_accepts=0,
        raw_baseline=dict(Counter(m for r in rows("annotations") for m in r["method"].values())) if base.exists() else None,
        anchored=dict(edits),form_counts={l:len(s) for l,s in skeletons.items()},
        examples_per_form={l:dict(s) for l,s in skeletons.items()},model=model,opinions=dict(opinions),
        extra_pair_pass=sum(x["passed"] for x in pairs),extra_pair_n=len(pairs),
        paired_ink_min=min(min(x["unique_base_ink"],x["unique_changed_ink"]) for x in pairs if x["passed"]),
        manifest=hash_file(DEST/"manifest.json"),joined=hash_file(DEST/"joined.jsonl"))
    write_json(DEST/"summary.json",result)
    print({k:v for k,v in result.items() if k not in ("examples_per_form","model","joined","manifest")})

if __name__=="__main__":
    join()
