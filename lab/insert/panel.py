"""A four-way paired ablation on the first six original episodes, no resampling on failure."""
from clearance import *

MODES=("idle","hold","air","draw")

def plan(j,detour=False):
    probe=load(OUT/"planning/probe.json")[str(j)]
    if not probe["good"]:
        if not detour:return None
        probe=load(OUT/f"planning/detour_{j}.json")
        if not probe["good"]:return None
        tilt,az,via,side=probe["good"][0][:4]
    else:
        tilt,az,via=probe["good"][0][:3]
        side=0.
    cfg=Fixture(tilt=tilt,azimuth=az)
    opt=Settings(center=probe["center"],via=via,sidestep=side,transfer=64 if side else 42)
    return cfg,opt,probe["cut"]

def panel(ids,cat="heart",folder="panel",use_detour=False,modes=MODES):
    env=environment()
    try:
        # Tilt and in-plane heading are controller settings, not physical changes to the scene.
        attach(env,Fixture())
        for j in ids:
            plans=plan(j,use_detour)
            result={}
            if plans is None:
                print(j,"decline: no feasible preview",flush=True)
                result["declined"]="no feasible preview"
            else:
                s,c,t=plans
                for mode in modes:
                    f=OUT/folder/f"{j}_{mode}"
                    try:
                        result[mode]=attempt(env,j,mode,cat,s,c,f,t)
                    except ValueError as e:
                        result[mode]=dict(aborted=str(e))
                        print(j,mode,"aborted",str(e),flush=True)
            dump(OUT/folder/f"result_{j}.json",result)
    finally:
        env.close()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("ids",type=int,nargs="*")
    parser.add_argument("--cat",default="heart")
    parser.add_argument("--out",default="panel")
    parser.add_argument("--detour",action="store_true")
    parser.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    args=parser.parse_args()
    panel(args.ids or range(6),args.cat,args.out,args.detour,args.modes)
