"""Local offline evidence browser and reproducible summary, generated only from run records."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from rig import OUT
from paths import DRAW
from tasks import read_json, write_json
from view import load
from build import POS, SIZES

MODES=("hold","between","track","frozen_pen")
CATS=("fish","smiley face","worm","heart")
ASSETS=("bottle","ycb_apple")


def records(folder):
    return [read_json(p) for p in sorted((folder/"episodes").glob("*/entry.json"))]


def average(rows, key):
    return round(float(np.mean([e["metrics"][key] for e in rows])),6)


def counts(rows):
    return dict(n=len(rows),passed=sum(e["accepted"] for e in rows),
                replayed=sum(e.get("replay",{}).get("verified",False) for e in rows))


def sensitivity(rows):
    """Post-hoc measurement only. Never change a saved acceptance decision."""
    metrics=[r["metrics"] for r in rows]
    worst=[max(s["layout"]["center_error_mm"],s["layout"]["span_error_mm"])
           if s["layout"]["ink_inside"] else np.inf for s in metrics]
    return dict(total=len(rows),mean_coverage_075=average(rows,"coverage_075"),
                mean_coverage_015=average(rows,"coverage_015"),
                layout=[dict(tol_mm=x,within=sum(int(v<=x) for v in worst))
                        for x in (.25,.50,.75,1.)])


def grouped(rows, modes):
    result={}
    for name in modes:
        take=[e for e in rows if e["mode"]==name]
        if not take:
            continue
        result[name]=dict(**counts(take),means={k:average(take,k) for k in
                 ("draw_in_band","coverage_075","excess_075","arm_speed_ratio","peak_shift_mm",
                  "peak_slip_deg","ink_roll_deg","peak_force_N")})
    return result


def key(e):
    return e["asset"], e["category"], e["size"], e["position"], e["mode"]


def lines(uv,offsets):
    # Individual paths in mm. Never interpolate over a lift.
    return [np.round(x*1000,3).tolist() for x in np.split(uv,offsets[1:-1])]


def render_data(e, root=OUT):
    t=load(e,"target",root)
    p=load(e,"ink",root)
    cells=np.floor(p["uv"]/.00008).astype(int)
    _,keep=np.unique(cells,axis=0,return_index=True)
    ref=lines(t["uv"],t["offsets"])
    s=e["metrics"]
    return dict(ref=ref,ink=np.round(p["uv"][np.sort(keep)]*1000,3).tolist(),ok=e["accepted"],
                why=e["failed"],cov=s["coverage_075"],ex=s["excess_075"],force=s["draw_in_band"],
                roll=s["ink_roll_deg"],shift=s["peak_shift_mm"],dc=s["layout"]["center_error_mm"],
                dw=s["layout"]["span_error_mm"],peak=s["peak_force_N"],id=e["id"])


def movie(name):
    base=OUT/"demo"
    b=(base/(name+".mp4")).read_bytes()
    m=read_json(base/(name+".json"))
    prefix="data:video/mp4;base64,"
    return dict(src=prefix+base64.b64encode(b).decode("ascii"),poster="data:image/png;base64,"+
        base64.b64encode((base/(name+".png")).read_bytes()).decode("ascii"),
        id=m["id"],frames=m["frames"],fps=m["fps"],sha256=hashlib.sha256(b).hexdigest(),
        replay=m["source_sha256"])


def examples():
    """Use the PNG bytes from the actual local LeRobot files, without video overlays."""
    import pyarrow.parquet as pq
    root=OUT/"manifest_demo"
    folder=root/"full"
    mapping=read_json(folder/"mapping.json")
    assert len(mapping)==read_json(folder/"verified.json")["episodes"]==4
    picked={}
    pairs=[]
    for r in mapping:
        e=read_json(root/"episodes"/r["id"]/"entry.json")
        plan=load(e,"plan",root)
        j=np.flatnonzero(plan["phase"]==DRAW)
        idx=[0,int(np.flatnonzero(plan["stage"]=="hold")[0]),int(j[0]),int(j[len(j)//2]),
             int(j[-1]),len(plan["stage"])-1]
        frames=[dict(index=i) for i in idx]
        for i,item in zip(idx,frames):
            picked[(r["episode_index"],i)]=item
        pairs.append(dict(id=r["id"],task=r["task"],n=r["n"],source=e["source_id"],
                          frames=frames,chart=render_data(e,root)))
    assert pairs[0]["task"]==pairs[1]["task"] and pairs[0]["source"]!=pairs[1]["source"]
    cameras=("front","wrist")
    keys=["observation.images."+c for c in cameras]
    for f in (folder/"lerobot/data").rglob("*.parquet"):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=32,
                columns=["episode_index","frame_index","timestamp","observation.state","action",*keys]):
            for i,slot in enumerate(zip(batch.column("episode_index").to_pylist(),
                                        batch.column("frame_index").to_pylist())):
                if slot not in picked:
                    continue
                item=picked.pop(slot)
                item["seconds"]=round(batch.column("timestamp")[i].as_py(),2)
                state=batch.column("observation.state")[i].as_py()
                item["gap"]=round(1000*sum(state[-3:-1]),3)
                item["spring"]=round(1000*state[-1],3)
                item["jawGoal"]=round(2000*batch.column("action")[i].as_py()[-1],3)
                for cam,key in zip(cameras,keys):
                    image=batch.column(key)[i].as_py()["bytes"]
                    assert image.startswith(b"\x89PNG")
                    item[cam]="data:image/png;base64,"+base64.b64encode(image).decode("ascii")
    assert not picked
    return pairs


def replicas():
    root=OUT/"resample"
    stats=read_json(root/"result.json")
    data=[]
    for uid,r in stats["sources"].items():
        options={}
        for a,d in r["outcomes"].items():
            if d.get("replayed"):
                e=read_json(root/"episodes"/d["id"]/"entry.json")
                assert e["source_id"]==uid
                options[a]=render_data(e,root)
            else:
                options[a]=dict(error=d.get("reason") or ",".join(d["failed"]))
        data.append(dict(source=uid,cat=r["category"],strokes=r.get("strokes"),objects=options))
    return {k:v for k,v in stats.items() if k!="sources"},data


def build():
    rows=records(OUT)
    bykey={key(e):e for e in rows}
    grid=[bykey[(a,c,s,x,"track")] for a in ASSETS for c in CATS[:2] for s in SIZES for x in POS]
    compare=[bykey[(a,c,"large","center",mode)] for a in ASSETS for c in CATS for mode in MODES]
    track=[e for e in rows if e["mode"]=="track"]
    side=[e for folder in sorted((OUT/"side").glob("roll_*")) for e in records(folder)]
    raw_band=records(OUT/"band")
    shifted=records(OUT/"band/selected")
    assert len(grid)==108 and len(rows)==len(bykey)==152 and len(compare)==32
    assert len(side)==48 and len(raw_band)==len(shifted)==12
    assert len({r["metrics"]["init_sha256"] for r in raw_band+shifted}) == 1
    bands={}
    for label,items in (("fixed",raw_band),("chosen",shifted)):
        for e in items:
            s=e["metrics"]
            d=dict(width=e["width_mm"],method=label,mode=e["mode"],grasp=e["cfg"]["grip_x"]*1000,
                   id=e["id"],ok=e["accepted"],failed=e["failed"],cover=s["coverage_075"],
                   shift=s["peak_shift_mm"],roll=s["ink_roll_deg"],peak=s["peak_force_N"],
                   collision=max(s["contacts"].values(),default=0.),mesh_p95=s["contact_to_skin_p95_mm"])
            bands[f"{label}_{int(e['width_mm'])}_{e['mode']}"]=d
    summary=dict(main=counts(rows),primary=counts(track),grid=counts(grid),matched=grouped(compare,MODES),
                 sensitivity=sensitivity(track),
                 side=grouped(side,("hold","present","track")),fixed_grasp=grouped(raw_band,MODES),
                 selected_grasp=grouped(shifted,MODES),band_details=bands,
                 main_failures={e["id"]:e["failed"] for e in rows if not e["accepted"]},
                 language=read_json(OUT/"language/stats.json"))
    for dest in ("sample","full"):
        file=OUT/dest/"verified.json"
        if file.is_file():
            summary[dest]=read_json(file)
    if (OUT/"full/raw_prefixes.json").is_file():
        raw=read_json(OUT/"full/raw_prefixes.json")
        summary["pickup"]={cam:dict(changed=sum(d[cam]["changed_channels"] for d in raw),
              total=sum(d[cam]["channel_count"] for d in raw),maximum=max(d[cam]["max_levels"] for d in raw))
              for cam in ("front","wrist")}
    confirmed=sum(1 for f in (OUT/"diagnostics/reproduction").glob("*.json")
                  if read_json(f)["all_arrays_equal"])
    summary["reproduced_from_raw"]=confirmed
    summary["manifest_demo"]=read_json(OUT/"manifest_demo/full/verified.json")
    summary["resample"],new_sources=replicas()
    summary["retime"]={k:read_json(root/"retime/result.json") for k,root in (
        ("main",OUT),("resample",OUT/"resample"))}
    for key_name,root in (("main",OUT),("resample",OUT/"resample")):
        proof=root/"retime/full/verified.json"
        if proof.is_file():
            summary["retime"][key_name]["package"]=read_json(proof)
    write_json(OUT/"summary.json",summary)
    movies=[movie(name) for name in ("wrap_fish_120mm","ycb_apple_worm_track","bottle_fish_track")]
    for clip in movies:
        src=next(e for e in rows+shifted if e["id"]==clip["id"] and e["accepted"])
        assert src["replay"]["verified"] and src["replay"] == clip["replay"], clip["id"]
    data=dict(samples={"|".join(key(e)):render_data(e) for e in rows},bands=bands, movies=movies,
              examples=examples(),replicas=new_sources,replicaStats=summary["resample"],
              matched=summary["matched"],retime=summary["retime"],sensitivity=summary["sensitivity"],
              passed_fixed=counts(raw_band)["passed"], passed_chosen=counts(shifted)["passed"],
              lang=summary["language"],verified=summary.get("full",summary.get("sample",{})))
    names = {r["id"]:"|".join(key(r)) for r in grid}
    for line in (OUT/"language/labels.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if row["id"] in names and row["family"].endswith("_direct"):
            data["samples"][names[row["id"]]][row["lang"]] = row["text"]
    assert all("en" in data["samples"][k] and "zh" in data["samples"][k] for k in names.values())
    html=Path(__file__).with_name("report.html").read_text(encoding="utf8")
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("</",r"<\/")
    (OUT/"inspect.html").write_text(html.replace("/*DATA*/",payload),encoding="utf8")
    print(counts(rows),counts(raw_band),counts(shifted),confirmed)


if __name__=="__main__":
    build()
