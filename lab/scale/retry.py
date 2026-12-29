"""One counterfactual slower replay for fixed-support layout failures. Keeps original labels."""
from registry import *
from scan_run import attempt,record
from scan_metrics import measure,reasons
from scan_rig import RayProbe
from robot import model
from paths import DRAW

def check():
    statuses=rows("fixed/status")
    results=[]
    for row in statuses:
        if row["failed"]!=["layout"]:
            continue
        h=DEST/"diagnostics"/row["id"]
        e=read_json(DEST/row["entry"])
        p=Patch(e["asset"])
        src=read_json(DEST/"sources"/(e["source_id"]+".json"))
        tgt,strokes=curves(p,src,e["spec"])
        probe=RayProbe(model(p,"nominal"))
        run=attempt(p,strokes,.27)
        stats,ink,ref=measure(probe,p,strokes,run)
        lay=score(ink["uv"],p,e["spec"])
        fail=reasons(stats,probe.check(p.span))
        if not (lay["clean_layout"] and lay["correct_pos"] and lay["correct_size"]):
            fail.append("layout")
        stats.update(speed=.27,layout=lay,failed=fail)
        record(h,p,run,ink,stats)
        result=dict(id=row["id"],baseline=e["metrics"]["layout"],slow=lay,
                    failed=fail,replayed=True,coverage=stats["coverage_075"])
        print(row["id"],lay["span_error_mm"],fail)
        results.append(result)
    write_json(DEST/"diagnostics"/"slow.json",results)

if __name__=="__main__":
    check()
