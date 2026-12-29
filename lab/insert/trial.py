"""Frozen two-way fixture rule for the first 12 cream-cheese demonstrations."""
from clearance import *
from panel import MODES
from pathlib import Path

EXP=OUT/"trial"
IDS=list(range(12))
EXPERIMENTS={"heart":MODES,"star":("air","draw"),"generated-fish":("air","draw")}

def make_plan(env,m,ik,park,j):
    src=load(OUT/f"native/demo_{j}.json")
    result=dict(source_demo=j,source_success=src["success"],split="dev" if j<6 else "held",
                candidates=[],source_frames=src["n"])
    try:
        state=preview(env,m,Fixture(),ik,j)
    except ValueError as e:
        result.update(declined=str(e))
        return result
    pos,rot,off,cut=state
    flip=off[0]<0
    center=.024 if flip else -.024
    side=.13 if flip else 0.
    c=Settings(center=center,sidestep=side,transfer=64 if flip else 42)
    result.update(cut=cut,grasp=off.tolist(),params=asdict(c),flipped=bool(flip))
    for az in ([-150,-140,-130] if flip else [0,-23,-45,-65,-80,-90]):
        s=Fixture(tilt=45 if flip else 37,azimuth=az)
        good,why=examine(ik,s,state,center,park,0.,25 if flip else 16,side)
        result["candidates"].append(dict(az=az,pass_preview=good,details=why))
        if good:
            result["station"]=asdict(s)
            break
    else:result["declined"]="no feasible preview"
    return result

def freeze():
    env=environment()
    try:
        m=attach(env)
        ik=IK(m)
        ik.aux=m.geom_bodyid>=m.body("aux_robot0_base").id
        ik.tip=m.geom("pen_tip").id
        ik.face=m.geom(ASSET+"_g1").id
        park=ik.solve(PARK,PARK_Z,BASE_Q)
        # This model is discarded. Padding is never used in the dynamics model.
        m.geom_margin[ik.aux]=.006
        plans={str(j):make_plan(env,m,ik,park,j) for j in IDS}
        for j,x in plans.items():
            print(j,"cut",x.get("cut"),"az",x.get("station",{}).get("azimuth"),x.get("declined",""))
        data=dict(records=plans,protocol_sha256=fingerprint(Path(__file__).with_name("PROTOCOL.md")))
        dump(EXP/"plan.json",data)
        dump(OUT/"native/summary.json",[load(OUT/f"native/demo_{j}.json") for j in IDS])
    finally:env.close()

def paths(cat,j,mode):
    return EXP/cat/f"{j}_{mode}"

def run_one(env,cat,j,plan):
    result=dict(source_demo=j,cat=cat,split=plan["split"],source_success=plan["source_success"],outcomes={})
    for mode in EXPERIMENTS[cat]:
        if "declined" in plan:
            result["outcomes"][mode]=dict(status="declined",why=plan["declined"])
            continue
        s=Fixture(**plan["station"])
        c=Settings(**plan["params"])
        t=plan["cut"]
        folder=paths(cat,j,mode)
        try:
            info=attempt(env,j,mode,cat,s,c,folder,t)
            result["outcomes"][mode]=dict(status="completed",entry_sha256=fingerprint(folder/"entry.json"),
                action_sha256=fingerprint(folder/"actions.npz"),actual_sha256=fingerprint(folder/"actual.npz"))
        except ValueError as e:
            result["outcomes"][mode]=dict(status="aborted",why=str(e))
            print(j,cat,mode,"abort",str(e),flush=True)
    dump(EXP/cat/f"result_{j}.json",result)

def run(cat,ids):
    plan=load(EXP/"plan.json")
    assert fingerprint(Path(__file__).with_name("PROTOCOL.md"))==plan["protocol_sha256"]
    env=environment()
    try:
        attach(env)
        for j in ids:run_one(env,cat,j,plan["records"][str(j)])
    finally:env.close()

def confirm(cat,ids):
    from verify import replay
    folders=[]
    for j in ids:
        report=load(EXP/cat/f"result_{j}.json")
        for mode,info in report["outcomes"].items():
            if info["status"]=="completed":
                folder=paths(cat,j,mode)
                for key,name in zip(["entry","action","actual"],["entry.json","actions.npz","actual.npz"]):
                    assert fingerprint(folder/name)==info[key+"_sha256"]
                folders.append(folder)
    if folders:replay(folders[::-1])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=["freeze","run","confirm"])
    parser.add_argument("cat",nargs="?",choices=list(EXPERIMENTS),default="heart")
    parser.add_argument("ids",type=int,nargs="*")
    args=parser.parse_args()
    if args.step=="freeze":
        freeze()
    else:
        ids=args.ids or (IDS if args.cat!="generated-fish" else [2,6,7])
        (run if args.step=="run" else confirm)(args.cat,ids)
