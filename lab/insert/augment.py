"""Build and independently check an air/draw pair on a LIBERO cream-cheese demonstration."""
from trial import *
from native_replay import inspect
from ranges import load_demos
from verify import check_one
from audit import summarize
NEXT=[12,13,15,16,17,18]
DEST=OUT/"auto"

def stabilize(env,j,t,park):
    states,actions=raw(j)
    begin(env,expand(states[0],park))
    plant=Plant(env,Fixture())
    d=plant.d
    try:
        for act in actions[:t]:
            plant.tick(act,park)
        plant.target=d.site_xpos[plant.site].copy(),d.site_xmat[plant.site].reshape(3,3).copy()
        initial=d.xmat[plant.object].reshape(3,3).T@(plant.target[0]-d.xpos[plant.object])
        for k in range(Settings().settle):
            plant.tick(plant.hold(),park)
            failure=guard(plant.data[-SUB:],initial)
            if failure:raise ValueError(failure)
        if plant.errors:raise ValueError("unwanted contact before approach")
        return d.qpos.copy(),initial
    finally:plant.close()

def geometric(env,j,p):
    m=env.sim.model._model
    ik=IK(m)
    ik.aux=m.geom_bodyid>=m.body("aux_robot0_base").id
    ik.tip=m.geom("pen_tip").id
    ik.face=m.geom(ASSET+"_g1").id
    park=ik.solve(PARK,PARK_Z,BASE_Q)
    t=choose(j,Settings())
    p["cut"]=t
    q,g0=stabilize(env,j,t,park)
    p["initial_grasp"]=g0.tolist()
    if abs(g0[0])>=.040608:raise ValueError("grasp centre beyond the long edge")
    d=ik.d
    d.qpos[:]=q
    mj.mj_forward(m,d)
    b=obj(env)
    pos=d.xpos[b].copy()
    rot=d.xmat[b].reshape(3,3).copy()
    off=rot.T@(d.site_xpos[env.robots[0].eef_site_id]-pos)
    vertical=abs(rot[2,2])<.5
    side=-1 if (rot[:,2]@(PARK-pos) if vertical else rot[2,2])<0 else 1
    center=(.028 if vertical else .024)*(1. if g0[0]<0 else -1.)
    reverse=bool(g0[0]<0 and not vertical)
    c=Settings(center=center,side=side,transfer=92 if vertical else 64 if reverse else 42,
               sidestep=.13 if reverse else 0.)
    state=(pos,rot@np.diag([1.,side,side]),off,t)
    if vertical:
        choices=[(tilt,az) for tilt in [37,30,20,45] for az in (0,20,-20,40,-40,60,-60,90,-90)]
    elif reverse:
        choices=[(45,az) for az in (-150,-140,-130)]
    else:
        choices=[(tilt,az) for tilt in [37,45] for az in (0,-23,-45,-65,-80,-90)]
    p.update(params=asdict(c),up_dot=float(rot[2,2]),vertical=bool(vertical),grasp=off.tolist(),attempts=[])
    margin=m.geom_margin.copy()
    try:
        m.geom_margin[ik.aux]=.006
        for tilt,az in choices:
            s=Fixture(tilt=tilt,azimuth=az)
            good,details=examine(ik,s,state,center,park,0.,28 if vertical else 25 if reverse else 16,c.sidestep)
            p["attempts"].append(dict(tilt=tilt,azimuth=az,passed=good,details=details))
            if good:
                p["station"]=asdict(s)
                return t,c,s
    finally:
        m.geom_margin[:]=margin
        np.testing.assert_array_equal(m.geom_margin,margin)
    raise ValueError("no feasible preview")

def location(j,cat):
    if not cat or not all(c.isalnum() or c in " -" for c in cat):raise ValueError("pattern must be a category")
    return DEST/str(j)/cat

def run(ids,cat,slow=False):
    trajectory(cat,.0144,.024)
    env=environment()
    sources={}
    try:
        for j in ids:
            load_demos(j+1,j)
            sources[j]=inspect(env,j)
        attach(env)
        for j in ids:
            path=location(j,cat)
            p=dict(source_demo=j,pattern=cat,source_success=sources[j]["success"],modes={},
                   design=fingerprint(Path(__file__).with_name("FOLLOWUP.md")))
            try:
                if not p["source_success"]:raise ValueError("original single-arm replay failed")
                t,c,s=geometric(env,j,p)
                if slow:
                    c=replace(c,transfer=max(80,c.transfer))
                    p.update(params=asdict(c),separate_slow_test=True)
                for mode in ["air","draw"]:
                    try:
                        folder=path/mode
                        attempt(env,j,mode,cat,s,c,folder,t)
                        p["modes"][mode]=dict(status="completed",sha256=fingerprint(folder/"actions.npz"))
                    except ValueError as e:
                        p["modes"][mode]=dict(status="aborted",why=str(e))
                        print(j,mode,str(e),flush=True)
            except ValueError as e:
                p["declined"]=str(e)
                print(j,"decline",str(e),flush=True)
            dump(path/"plan.json",p)
    finally:env.close()

def confirm(ids,cat):
    env=environment()
    try:
        attach(env)
        for j in ids[::-1]:
            path=location(j,cat)
            plan=load(path/"plan.json")
            assert plan["design"]==fingerprint(Path(__file__).with_name("FOLLOWUP.md"))
            for mode in ("draw","air"):
                o=plan["modes"].get(mode)
                if not o or o["status"]!="completed":continue
                folder=path/mode
                assert o["sha256"]==fingerprint(folder/"actions.npz")
                check_one(env,folder)
                o.update(summarize(folder))
            plan["passed"]=all(plan["modes"].get(mode,{}).get("passed",False) for mode in ("draw","air"))
            dump(path/"result.json",plan)
    finally:env.close()

def summarize_all(ids,cat):
    rows=[]
    for j in ids:
        p=load(location(j,cat)/"result.json")
        print(j,"passed",p["passed"],p.get("declined",""),[(k,v.get("fail",v.get("why"))) for k,v in p["modes"].items()])
        rows.append(p)
    if ids==NEXT and cat=="star":
        summary=dict(ids=ids,pattern=cat,native=sum(x["source_success"] for x in rows),
                     pairs=len(rows),accepted=sum(x["passed"] for x in rows),
                     rolled=sum(x.get("status")=="completed" for r in rows for x in r["modes"].values()))
        print(summary)
        dump(DEST/"followup.json",dict(summary=summary,results=rows))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["run","confirm","report"])
    parser.add_argument("ids",type=int,nargs="*")
    parser.add_argument("--pattern",default="star")
    parser.add_argument("--slow-transfer",action="store_true")
    args=parser.parse_args()
    ids=args.ids or NEXT
    if any(j<0 or j>=50 for j in ids) or len(set(ids))!=len(ids):parser.error("expected unique IDs in 0..49")
    if args.slow_transfer:DEST=OUT/"auto_slow"
    if args.stage=="run":run(ids,args.pattern,args.slow_transfer)
    else:dict(confirm=confirm,report=summarize_all)[args.stage](ids,args.pattern)
