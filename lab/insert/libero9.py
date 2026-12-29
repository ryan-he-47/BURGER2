"""Reuse two generated sources without changing any of the frozen historical results."""
from audit import *
from verify import replay
import sys

PRESETS=("st9-fish","st9-cat")
SUBSET=(2,6,7)
HOME9=OUT/"cose9"

def pairs():
    plan=load(EXP/"plan.json")
    assert fingerprint(Path(__file__).with_name("PROTOCOL.md"))==plan["protocol_sha256"]
    for cat in PRESETS:
        for j in SUBSET:
            for mode in ("air","draw"):
                yield cat,j,mode,plan["records"][str(j)],HOME9/cat/f"{j}_{mode}"

def simulate():
    env=environment()
    try:
        attach(env)
        for cat,j,mode,plan,folder in pairs():
            if "declined" in plan or (folder/"entry.json").exists():
                continue
            try:
                attempt(env,j,mode,cat,Fixture(**plan["station"]),Settings(**plan["params"]),folder,plan["cut"])
            except ValueError as exc:
                print(cat,j,mode,str(exc),flush=True)
                dump(folder/"aborted.json",dict(reason=str(exc)))
    finally:
        env.close()

def check():
    folders=[q[-1] for q in pairs() if (q[-1]/"entry.json").exists()]
    replay(folders[::-1])
    rows=[]
    for cat,j,mode,p,f in pairs():
        row=dict(source_demo=j,category=cat,mode=mode,split=p["split"],passed=False)
        if "declined" in p:
            row.update(status="declined",reason=p["declined"])
        elif (f/"entry.json").exists():
            row.update(summarize(f))
            row["source_id"]=load(f/"entry.json")["source_id"]
        else:
            row.update(status="aborted",reason=load(f/"aborted.json")["reason"])
        rows.append(row)
        print(cat,j,mode,row["status"],row["passed"],row.get("fail"))
    dump(HOME9/"summary.json",dict(selection="Illustrations from two selected sketches. No inference on generalization.",
        rows=rows,completed=sum(r["status"]=="completed" for r in rows),passed=sum(r["passed"] for r in rows)))

if __name__=="__main__":
    if "verify" not in sys.argv:
        simulate()
    check()
