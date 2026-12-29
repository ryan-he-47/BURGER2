"""Execute the predeclared panel on the two available physical embodiments."""
import argparse
import numpy as np
from registry import DEST,rows,DEFAULTS,Patch,curves,read_json,write_json,json_lines,score
from teacher import trial
from station import Layout,build
from scan_rig import RayProbe
from scan_metrics import measure,reasons
from scan_run import attempt,record
from robot import model

def fixed(root,r,p,src,tgt,strokes,probe):
    e=dict(id=r["id"],asset=p.key,spec=r["spec"],category=src["category"],source_id=r["source_id"],
           accepted=False,failed=[],attempts=[],mode="fixed")
    folder=root/"episodes"/r["id"]
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/"target.npz",**tgt)
    try:
        for speed in (.70,.48):
            run=attempt(p,strokes,speed)
            stats,ink,ref=measure(probe,p,strokes,run)
            why=reasons(stats,probe.check(p.span))
            layout=score(ink["uv"],p,r["spec"])
            if not (layout["clean_layout"] and layout["correct_pos"] and layout["correct_size"]):
                why.append("layout")
            stats.update(layout=layout,failed=why)
            e["attempts"].append(dict(speed=speed,metrics=stats))
            if not why:
                break
        record(folder,p,run,ink,stats)
        np.savez_compressed(folder/"reference.npz",**ref)
        e.update(metrics=stats,speed=speed,failed=why,accepted=not why,
                 replay=dict(verified=True,method="pilot.observations.replay_targets"))
    except ValueError as exc:
        e.update(failed=["planning"],error=str(exc))
    write_json(folder/"entry.json",e)
    print(r["id"],e["accepted"],e["failed"],e.get("error",""),flush=True)
    return e

def generate(mode,overwrite):
    root=DEST/mode
    panel=rows("tasks")
    report=[]
    for a in dict.fromkeys(r["spec"]["asset"] for r in panel if r["rig"]==mode):
        p=Patch(a)
        probe=RayProbe(model(p,"nominal"))
        if mode=="same":
            cfg=DEFAULTS[a]
            m=build(cfg,p,Layout())
        for r in panel:
            if r["rig"]!=mode or r["spec"]["asset"]!=a:
                continue
            src=read_json(DEST/"sources"/(r["source_id"]+".json"))
            tgt,strokes=curves(p,src,r["spec"])
            file=root/"episodes"/r["id"]/"entry.json"
            if file.is_file() and not overwrite:
                entry=read_json(file)
            elif mode=="fixed":
                entry=fixed(root,r,p,src,tgt,strokes,probe)
            else:
                entry=trial(root,r["id"],cfg,p,Layout(),src,tgt,strokes,r["spec"],m=m,probe=probe)
            assert entry["spec"]==r["spec"] and entry["source_id"]==r["source_id"]
            report.append(dict(id=r["id"],passed=entry["accepted"],failed=entry["failed"],
                               entry=file.relative_to(DEST).as_posix()))
            json_lines(root/"status.jsonl",report)
    print(mode,len(report),sum(row["passed"] for row in report))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["same","fixed"])
    parser.add_argument("--overwrite",action="store_true")
    a=parser.parse_args()
    generate(a.mode,a.overwrite)
