"""Connect local episode 925 to the primary 20 Hz log and run the same splicing code once."""
from trial import *
from native_replay import inspect
from conversion import BRIDGE
from ranges import load_demos
from verify import replay,read_arrays

BR=OUT/"bridge"
def freeze_bridge():
    link=load(OUT/"conversion.json")
    assert link["unique"] and not link["ordered_match"]["skipped"]
    j=link["ordered_match"]["demo"]
    assert j==14
    load_demos(j+1,j)
    env=environment()
    try:
        inspect(env,j)
        m=attach(env)
        ik=IK(m)
        ik.aux=m.geom_bodyid>=m.body("aux_robot0_base").id
        ik.tip=m.geom("pen_tip").id
        ik.face=m.geom(ASSET+"_g1").id
        park=ik.solve(PARK,PARK_Z,BASE_Q)
        m.geom_margin[ik.aux]=.006
        plan=make_plan(env,m,ik,park,j)
        plan["split"]="local_conversion"
        print("bridge",plan,flush=True)
        dump(BR/"plan.json",plan)
    finally:env.close()

def run():
    x=load(BR/"plan.json")
    j=x["source_demo"]
    if "declined" in x:return
    env=environment()
    try:
        attach(env)
        for mode in MODES:
            p=BR/f"{j}_{mode}"
            try:
                attempt(env,j,mode,"star",Fixture(**x["station"]),Settings(**x["params"]),p,x["cut"])
                dump(p/"outcome.json",dict(status="completed"))
            except ValueError as e:
                dump(p/"outcome.json",dict(status="aborted",why=str(e)))
                print(mode,str(e))
    finally:env.close()

def confirm():
    paths=[p.parent for p in BR.glob("*/outcome.json") if load(p)["status"]=="completed"]
    replay(paths)

def export():
    from audit import summarize
    plan=load(BR/"plan.json")
    if "declined" in plan:return
    local=np.load(BRIDGE)
    j=plan["source_demo"]
    info={}
    for mode in MODES:
        p=BR/f"{j}_{mode}"
        result=load(p/"outcome.json")
        if result["status"]=="completed":
            a=read_arrays(p/"actions.npz")
            keep=a["source_index"]!=-2
            idx=a["source_index"][keep]
            data=a["action"][keep].astype(np.float32)
            np.testing.assert_array_equal(data[idx>=0],local["action"])
            result.update(summarize(p))
            if mode=="draw" and result["passed"]:
                np.savez_compressed(BR/"episode_925.npz",source_frame_index=idx,source_episode=925,
                    action_source_osc=data,action_pen_q=a["target"][keep],
                    synthetic_seconds=np.arange(len(idx))/20,original_seconds=local["seconds"])
        info[mode]=result
        print(mode,result["status"],result.get("fail"),flush=True)
    dump(BR/"summary.json",info)
if __name__=="__main__":
    for k in sys.argv[1:]:{"freeze":freeze_bridge,"run":run,"confirm":confirm,"export":export}[k]()
