"""Separate exploratory study on wrists rejected by the frozen screen. Never overwrite trial."""
from trial import *
import itertools
EXTRA=OUT/"recovery"

def survey():
    frozen=load(EXP/"plan.json")["records"]
    todo=[int(j) for j,x in frozen.items() if x["source_success"] and x.get("declined")=="no feasible preview"]
    env=environment()
    try:
        m=attach(env)
        ik=IK(m)
        ik.aux=m.geom_bodyid>=m.body("aux_robot0_base").id
        ik.tip=m.geom("pen_tip").id
        ik.face=m.geom(ASSET+"_g1").id
        park=ik.solve(PARK,PARK_Z,BASE_Q)
        m.geom_margin[ik.aux]=.008
        for j in todo:
            state=preview(env,m,Fixture(),ik,j)
            c=Settings(**frozen[str(j)]["params"])
            rows=[]
            for shift,tilt,az,via,side in itertools.product([0.,.0065],[37,45,51,58],
                     [0,-23,-45,-65,-80,-90,25,45],[0.,.045,.085],[0.,-.052,.052]):
                center=float(c.center+np.sign(c.center)*shift)
                good,info=examine(ik,Fixture(tilt=tilt,azimuth=az),state,center,park,via,24,side)
                rows.append(dict(center=center,tilt=tilt,azimuth=az,via=via,sidestep=side,good=good,details=info))
            dump(EXTRA/f"grid_{j}.json",rows)
            for shift in [False,True]:
                passed=[x for x in rows if x["good"] and ((x["center"]!=c.center)==shift)]
                print(j,"shift",shift,len(passed),sorted(passed,key=key)[:1],flush=True)
    finally: env.close()

def key(x):
    margin,clearance,step=x["details"]
    # Prefer moderate tilt and 4 mm clearance where feasible. Rank before dynamics.
    return (clearance<.004,margin<.09,x["tilt"],abs(x["via"])+abs(x["sidestep"]),step,-margin)

def plans():
    frozen=load(EXP/"plan.json")["records"]
    result=[]
    for f in sorted(EXTRA.glob("grid_*.json")):
        j=int(f.stem.split("_")[1])
        sets=load(f)
        orig=frozen[str(j)]
        for name,shifted in (("fixed",False),("edge",True)):
            pool=sorted([x for x in sets if x["good"] and ((x["center"]!=orig["params"]["center"])==shifted)],key=key)
            if not pool:
                result.append(dict(source_demo=j,name=name,status="declined"))
                continue
            x=pool[0]
            opt=replace(Settings(**orig["params"]),center=x["center"],via=x["via"],sidestep=x["sidestep"])
            s=Fixture(tilt=x["tilt"],azimuth=x["azimuth"])
            result.append(dict(source_demo=j,name=name,params=asdict(opt),station=asdict(s),cut=orig["cut"],status="selected"))
    dump(EXTRA/"plans.json",result)

def run():
    env=environment()
    try:
        attach(env)
        for rec in load(EXTRA/"plans.json"):
            if rec["status"]!="selected":continue
            j=rec["source_demo"]
            c,s=Settings(**rec["params"]),Fixture(**rec["station"])
            for mode in ("air","draw"):
                folder=EXTRA/rec["name"]/f"{j}_{mode}"
                try:
                    attempt(env,j,mode,"heart",s,c,folder,rec["cut"])
                    dump(folder/"outcome.json",dict(status="completed"))
                except ValueError as e:
                    dump(folder/"outcome.json",dict(status="aborted",why=str(e)))
                    print(j,rec["name"],mode,"failed",str(e),flush=True)
    finally: env.close()

def confirm():
    from verify import replay
    folders=[p.parent for p in EXTRA.glob("*/*/outcome.json") if load(p)["status"]=="completed"]
    if folders:replay(sorted(folders))

if __name__=="__main__":
    for name in sys.argv[1:]:
        dict(survey=survey,plans=plans,run=run,confirm=confirm)[name]()
