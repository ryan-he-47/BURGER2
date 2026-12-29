"""Exploratory alternate cuts after a measured slip on resumption, outside the frozen study."""
from trial import *
EXTRA=OUT/"handoff"

def options(j):
    x=np.load(OUT/f"native/demo_{j}.npz")
    speed=np.r_[np.inf,np.linalg.norm(np.diff(x["object"],axis=0),axis=1)/H]
    high=x["object"][:,2]
    cut=choose(j,Settings())
    for name,test in [("high",high>=.23),("slow",speed<=.12)]:
        k=next((t for t in range(cut,len(speed)-1) if test[t] and x["held"][t-4:t+1].all()
                 and not x["support"][t] and x["actions"][t,6]>0 and high[t]>=.16),None)
        if k is not None:yield name,k

def survey(j):
    env=environment()
    try:
        m=attach(env)
        ik=IK(m)
        ik.aux=m.geom_bodyid>=m.body("aux_robot0_base").id
        ik.tip=m.geom("pen_tip").id
        ik.face=m.geom(ASSET+"_g1").id
        park=ik.solve(PARK,PARK_Z,BASE_Q)
        m.geom_margin[ik.aux]=.006
        for name,cut in options(j):
            state=preview(env,m,Fixture(),ik,j,cut)
            candidates=[]
            for tilt in (37,45,51,58):
                for az in (0,-23,-45,-65,-80,-90,-110):
                    s=Fixture(tilt=tilt,azimuth=az)
                    good,info=examine(ik,s,state,-.024,park,step_count=25)
                    if good:candidates.append([tilt,az,*info])
            print(j,name,cut,"passing",len(candidates),candidates[:1],flush=True)
            dump(EXTRA/name/f"plan_{j}.json",dict(cut=cut,candidates=candidates))
    finally: env.close()

def run(j,dest=OUT/"guarded"):
    env=environment()
    try:
        attach(env)
        for name,cut in options(j):
            r=load(EXTRA/name/f"plan_{j}.json")
            assert r["cut"]==cut
            s=Fixture()
            if r["candidates"]:
                tilt,az=r["candidates"][0][:2]
                s=Fixture(tilt=tilt,azimuth=az)
            c=Settings(center=-.024)
            for mode in ("hold","air","draw"):
                if mode!="hold" and not r["candidates"]:continue
                folder=dest/name/f"{j}_{mode}"
                try:
                    attempt(env,j,mode,"heart",s,c,folder,cut)
                    dump(folder/"outcome.json",dict(status="completed"))
                except ValueError as e:
                    dump(folder/"outcome.json",dict(status="aborted",why=str(e)))
                    print(j,name,mode,"failed",str(e),flush=True)
    finally:env.close()

def confirm(j):
    from verify import replay
    folders=[p.parent for p in EXTRA.glob(f"*/{j}_*/outcome.json") if load(p)["status"]=="completed"]
    if folders:replay(sorted(folders))

if __name__=="__main__":
    for name in sys.argv[1:]:
        dict(survey=survey,run=run,confirm=confirm)[name](9)
