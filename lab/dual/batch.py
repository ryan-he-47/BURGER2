"""Generate a batch from an explicit task manifest, including geometry and language QA."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

from rig import OUT, DEFAULTS
from tasks import load_source, curves, condition, write_json, read_json, json_lines, task_id
from svg_source import parse
from synthesize import Engine, collect, brief
from grasp import geometry
from language import assemble, LEX

BASE = Path(__file__).resolve().parent
MUST = {"asset","category","size","position"}
MAY = {"source_id","svg"}


def parse_request(r, parent):
    if set(r)-MUST-MAY or MUST-set(r):
        raise ValueError(f"unexpected or missing fields: {sorted((set(r)-MUST-MAY)|(MUST-set(r)))}")
    if not all(isinstance(x,str) and x.strip() for x in r.values()):
        raise ValueError("Use explicit nonempty strings; quote QuickDraw ids.")
    if "source_id" in r and "svg" in r:
        raise ValueError("Choose one stroke source per request")
    if r["asset"] not in DEFAULTS:
        raise ValueError("asset not calibrated for this end grasp")
    cat = r["category"]
    if not re.fullmatch(r"[a-z][a-z -]{0,55}",cat):
        raise ValueError("Use a canonical English category")
    if LEX.entry_or_fallback(cat).source=="fallback":
        raise ValueError("add this category to the bilingual lexicon before exporting")
    spec = condition(r["asset"],cat,r["size"],r["position"])
    if "svg" in r:
        path = (parent/r["svg"]).resolve()
        if path.suffix.lower()!=".svg" or path.stat().st_size>1_000_000:
            raise ValueError("expected a small, flat, M/L SVG")
        data = path.read_bytes()
        src = dict(origin="manifest-svg",category=cat,key_id=hashlib.sha256(data).hexdigest(),
                   xy=parse(data),time_ms=None,y_down=True,order="author",
                   provenance=dict(file=path.name,license="supplied locally; check before sharing"))
    else:
        src = load_source(cat,r.get("source_id"))
    return spec,src


def execute(requests, folder):
    folder.mkdir(exist_ok=True,parents=True)
    source=hashlib.sha256(requests.read_bytes()).hexdigest()
    lock=folder/"input.json"
    if lock.exists() and source!=read_json(lock)["sha256"]:
        raise ValueError("A different manifest was used in this directory. Use another destination.")
    write_json(lock,{"file":requests.name,"sha256":source})
    base, rows, used = {},[],set()
    for line,s in enumerate(requests.read_text(encoding="utf-8-sig").splitlines(),1):
        if not s.strip():
            continue
        record={"line":line,"status":"invalid"}
        try:
            request=json.loads(s)
            if not isinstance(request,dict):
                raise ValueError("Each line must be a JSON object.")
            spec,src=parse_request(request,requests.parent)
            eid=task_id(spec,src,"track")
            if eid in used:
                raise ValueError("duplicate request, use aliases for the same demonstration")
            used.add(eid)
            record.update(id=eid,request=request)
            key=spec["asset"]
            if key not in base:
                base[key]=Engine(DEFAULTS[key],folder)
            initial=base[key]
            _,strokes=curves(initial.p,src,spec)
            result=geometry(initial.m,initial.p,initial.cfg,strokes,.52)
            write_json(folder/"grasps"/(eid+".json"),result)
            if not result["selected"]:
                raise ValueError("no clearance-compatible grasp candidate")
            cfg=replace(initial.cfg,grip_x=result["selected"]["x_mm"]/1000)
            eng=initial if cfg==initial.cfg else Engine(cfg,folder)
            e=eng.execute(spec,src,"track")
            record.update(status="accepted" if e["accepted"] else "rejected",failed=e["failed"])
            print(brief(e),flush=True)
        except (KeyError,ValueError,FileNotFoundError) as exc:
            record["reason"]=str(exc)
            print(line, "invalid",str(exc),flush=True)
        rows.append(record)
        json_lines(folder/"requests.jsonl",rows)
    current={r["id"] for r in rows if r["status"] in ("accepted","rejected")}
    if current:
        output=collect(folder)
        if current!={e["id"] for e in output}:
            raise ValueError("source change or stale episodes in the same destination")
        assemble(folder, free=folder/"rewrites.jsonl")
    return rows


def pack(folder):
    """Export accepted records only. A completed export can always be read back again."""
    from policy import export, verify
    dest, sensors = folder/"full", folder/"policy_full"
    labels = folder/"language"/"labels.jsonl"
    if not (dest/"lerobot").exists():
        export(dest, labels, True, sensors, folder)
    elif not (dest/"mapping.json").exists():
        raise ValueError("Incomplete LeRobot export. Keep this run for diagnostics and export to a fresh --out directory.")
    verify(dest, True, sensors, folder, labels)
    print("Read back", read_json(dest/"verified.json")["episodes"], "demonstrations from",dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=BASE/"requests.jsonl")
    parser.add_argument("--out",type=Path,default=OUT/"manifest_demo")
    parser.add_argument("--pack",action="store_true",help="Render both cameras, export and verify LeRobot locally")
    parser.add_argument("--retry-layout",action="store_true",help="One slower attempt for layout-only misses in a separate retime directory")
    args=parser.parse_args()
    records = execute(args.input,args.out)
    retries = {}
    if args.retry_layout and any(row["status"]=="rejected" for row in records):
        from retime import run
        retries = run(args.out,args.out/"retime")
    if args.pack:
        positive = any(r["status"]=="accepted" for r in records)
        if not positive and not retries.get("rescued"):
            raise ValueError("No accepted record to package. Inspect requests.jsonl for reasons.")
        if positive:
            pack(args.out)
        if retries.get("rescued"):
            pack(args.out/"retime")
