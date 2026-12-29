"""Deterministic replication within a prefiltered raw-format QuickDraw subset."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from batch import execute
from rig import DEFAULTS, OUT
from tasks import DATA, json_lines, read_json, write_json

SALT = "burger2/resample-v1"
N_PER_CATEGORY = 2
SAMPLE_ROOT = OUT/"resample"


def pick():
    files = read_json(DATA/"manifest.json")["files"]
    used = set()
    categories = set()
    for root in (OUT,OUT/"manifest_demo"):
        for path in (root/"sources").glob("*.json"):
            src = read_json(path)
            used.add(src["key_id"])
            if src["origin"]=="quickdraw":
                categories.add(src["category"])
    if len(categories)!=10:
        raise ValueError("Expected the original ten raw categories")
    chosen = []
    for cat in sorted(categories):
        f = files[cat]
        raw = (DATA/f["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == f["sha256"]
        pool = []
        for line in raw.splitlines():
            item = json.loads(line)
            uid = str(item["key_id"])
            if uid not in used:
                rank = hashlib.sha256(f"{SALT}|{cat}|{uid}".encode()).hexdigest()
                pool.append((rank,uid))
        if len(pool)<N_PER_CATEGORY:
            raise ValueError(f"Not enough raw drawings of {cat}")
        for rank,uid in sorted(pool)[:N_PER_CATEGORY]:
            chosen.append(dict(category=cat,source_id=uid,rank=rank,subset_sha256=f["sha256"]))
    assert len({r["source_id"] for r in chosen})==len(chosen)
    return chosen


def run(root):
    root.mkdir(exist_ok=True,parents=True)
    sources = pick()
    meta = read_json(DATA/"manifest.json")
    sample = dict(salt=SALT,selection="Lowest SHA256(salt|category|id) after excluding already used sources",
                  originals=sources,subset=meta["selection"],per_class=meta["per_class"],
                  further_recognition_filter=False)
    file = root/"selection.json"
    if file.exists():
        old=read_json(file)
        if any(sample[k]!=old[k] for k in ("salt","selection","originals")):
            raise ValueError("Sample changed. Use a new output location.")
    write_json(file,sample)
    requests = [dict(asset=a,category=r["category"],source_id=r["source_id"],size="medium",position="center")
                for a in DEFAULTS for r in sources]
    manifest = root/"input.jsonl"
    json_lines(manifest,requests)
    records = execute(manifest,root)
    by_source,failures = {},Counter()
    by_asset = {a:Counter() for a in DEFAULTS}
    for req, r in zip(requests,records,strict=True):
        g = by_source.setdefault(req["source_id"],dict(category=req["category"],outcomes={}))
        out = g["outcomes"]
        a, status = req["asset"],r["status"]
        by_asset[a][status] += 1
        row = out[a] = dict(status=status)
        if status=="invalid":
            row["reason"] = r["reason"]
            failures["invalid"]+=1
            continue
        e = read_json(root/"episodes"/r["id"]/"entry.json")
        assert req["source_id"]==e["source_id"] and a==e["asset"]
        if e.get("replay"):
            assert e["replay"]["verified"]
        src = read_json(root/e["files"]["source"])
        g.update(recognized=src["provenance"]["recognized"],strokes=len(src["xy"]))
        row.update(id=r["id"],replayed=e.get("replay",{}).get("verified",False),failed=e["failed"])
        failures.update(e["failed"])
        if "metrics" in e:
            m = e["metrics"]
            row.update(center_mm=m["layout"]["center_error_mm"],span_mm=m["layout"]["span_error_mm"],
                       coverage=m["coverage_075"],excess=m["excess_075"])
    stats = dict(raw_sources=len(by_source),requests=len(requests),by_asset=by_asset,failures=failures,
                 accepted=sum(r["status"]=="accepted" for r in records),
                 paired_pass_histogram=Counter(sum(r["status"]=="accepted" for r in s["outcomes"].values())
                                                for s in by_source.values()))
    print(json.dumps(stats,ensure_ascii=False))
    write_json(root/"result.json",dict(**stats,sources=by_source))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=SAMPLE_ROOT)
    run(cli.parse_args().out)
