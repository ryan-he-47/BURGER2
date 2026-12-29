"""Diagnose the upright pack in the separately matched local demonstration."""
from trial import *
from verify import read_arrays

SLOW="--slow" in sys.argv
ALT=OUT/("upright_slow" if SLOW else "upright")
def inspect():
    data=read_arrays(OUT/"bridge/14_hold/actual.npz")
    a=read_arrays(OUT/"bridge/14_hold/actions.npz")
    env=environment()
    try:
        m=attach(env)
        d=env.sim.data._data
        face=m.geom(ASSET+"_g1").id
        b=obj(env)
        print("size",m.geom_size[face],"offset",m.geom_pos[face])
        for i in (98,113,148,280,342):
            d.qpos[:]=data["qpos"][i*SUB]
            d.qvel[:]=data["qvel"][i*SUB]
            mj.mj_forward(m,d)
            r=d.xmat[b].reshape(3,3)
            print("tick",i,"normal",r[:,2].round(2),"joint state",a["phase"][i])
            for c in d.contact:
                x,y=c.geom
                if x!=face and y!=face:continue
                other=x if y==face else y
                print(" ",m.geom(other).name,m.body(m.geom_bodyid[other]).name,
                      np.round(1e3*r.T@(c.pos-d.xpos[b]),1),round(c.dist*1000,2))
    finally:env.close()
def survey():
    data=read_arrays(OUT/"bridge/14_hold/actual.npz")
    c=Settings(center=-.028,side=-1,transfer=50)
    env=environment()
    try:
        m=attach(env)
        ik=IK(m)
        ik.aux=m.geom_bodyid>=m.body("aux_robot0_base").id
        ik.tip=m.geom("pen_tip").id
        ik.face=m.geom(ASSET+"_g1").id
        park=ik.solve(PARK,PARK_Z,BASE_Q)
        m.geom_margin[ik.aux]=.006
        cut=choose(14,c)
        i=(cut+c.settle)*SUB
        ik.d.qpos[:]=data["qpos"][i]
        mj.mj_forward(m,ik.d)
        p=data["p"][i]
        r=data["r"][i]
        assert (PARK-p)@r[:,2]<0
        g=r.T@(data["grip"][i]-p)
        state=(p,r@np.diag([1.,-1.,-1.]),g,cut)
        good=[]
        bad=Counter()
        for center in (-.028,-.0305,-.024):
            for theta in (37,30,20,45,51,58):
                for phi in (0,20,-20,40,-40,60,-60,90,-90,120,-120,150,-150,180):
                    s=Fixture(tilt=theta,azimuth=phi)
                    test,detail=examine(ik,s,state,center,park,step_count=28)
                    if test:good.append([center,theta,phi,*detail])
                    else:bad[detail]+=1
        print("feasible",len(good),good[:4],bad.most_common(4),flush=True)
        dump(ALT/"plan.json",dict(cut=cut,side=c.side,initial_axis=r[:,2].tolist(),grasp=g.tolist(),
             candidates=good,reasons=dict(bad)))
    finally:env.close()

def run():
    plan=load(OUT/"upright/plan.json")
    center,tilt,az=plan["candidates"][0][:3]
    env=environment()
    try:
        s=Fixture(tilt=tilt,azimuth=az)
        c=Settings(center=center,side=-1,transfer=92 if SLOW else 50)
        attach(env,s)
        for mode in MODES:
            p=ALT/f"14_{mode}"
            try:
                attempt(env,14,mode,"star",s,c,p,plan["cut"])
                dump(p/"outcome.json",dict(status="completed"))
            except ValueError as e:
                dump(p/"outcome.json",dict(status="aborted",why=str(e)))
                print(mode,str(e),flush=True)
    finally:env.close()

def confirm():
    from verify import replay
    files=sorted(p.parent for p in ALT.glob("*/outcome.json") if load(p)["status"]=="completed")
    replay(files[::-1])

def export():
    from audit import summarize
    from conversion import BRIDGE
    local=np.load(BRIDGE)
    events={}
    for mode in MODES:
        p=ALT/f"14_{mode}"
        o=load(p/"outcome.json")
        if o["status"]=="completed":
            rec=summarize(p)
            a=read_arrays(p/"actions.npz")
            keep=a["source_index"]!=-2
            idx=a["source_index"][keep]
            commands=a["action"][keep].astype(np.float32)
            np.testing.assert_array_equal(commands[idx>=0],local["action"])
            o.update(rec)
            if mode=="draw" and rec["passed"]:
                np.savez_compressed(ALT/"episode_925.npz",source_frame_index=idx,source_episode=925,
                    action_source_osc=commands,action_pen_q=a["target"][keep],
                    synthetic_seconds=np.arange(len(idx))/20,original_seconds=local["seconds"])
        print(mode,o["status"],o.get("fail"),flush=True)
        events[mode]=o
    dump(ALT/"summary.json",events)

if __name__=="__main__":
    for name in sys.argv[1:] or ["inspect"]:
        if name=="--slow":continue
        dict(inspect=inspect,survey=survey,run=run,confirm=confirm,export=export)[name]()
