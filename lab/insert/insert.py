"""Splice original OSC commands, a finite hold, drawing-arm joint commands, then the untouched suffix."""
from addition import *
from native_replay import raw,stats,stacked,obj
from scipy.spatial import cKDTree
import argparse,hashlib
import json
from collections import Counter

DT=.002
SUB=25
H=.05
PAD=.008936
MIN_F=.035
PARK=np.array([.215,-.26,.28])
PARK_Z=np.array([-.60,0,-.80])
MAX_RATE=np.array([2.175]*4+[2.61]*3)
BASE_Q=np.array([-.29270,-.26110,-.54980,-2.32650,.29930,1.61980,.79000])
Z=np.array([0.,0.,1.])

@dataclass(frozen=True)
class Settings:
    width:float=.0144
    center:float=-.021
    speed:float=.012
    dip:float=.00072
    clearance:float=.011
    via:float=0.
    sidestep:float=0.
    lift:float=.16
    settle:int=15
    transfer:int=42
    pause:int=5
    finish:int=20
    side:int=1

def ease(x):return (3-2*x)*x*x

def trajectory(cat,w,center,side=1):
    files=ROOT/"output/scale/pilot/sources"
    if cat in ("st9-fish","st9-cat"):
        # Separate follow-up. Use the exact sample already run on the same-side station.
        panel=ROOT/"output/cose9/physics"
        eid={"st9-fish":"fish__greedy","st9-cat":"cat__t035"}[cat]
        record=load(panel/"episodes"/eid/"entry.json")
        src=load(panel/record["files"]["source"])
        assert src["key_id"]==record["source_id"] and src["origin"]=="st_uni_dc"
        assert src["category"]==cat[4:] and src["provenance"]["step"]==270000
    elif cat=="generated-fish":
        # First generation from the independently saved sketch request, no selection by motion.
        batch=ROOT/"output/scale/sketch/requests/fish_batch.jsonl"
        src=json.loads(batch.read_text(encoding="utf8").splitlines()[0])["source"]
    else:
        src=next((u for u in map(load,sorted(files.glob("*.json"))) if u["category"]==cat),None)
    if src is None:
        raise KeyError(cat)
    raw=[np.asarray(p,float) for p in src["xy"]]
    xy=np.concatenate(raw)
    if src["y_down"]:xy[:,1]*=-1.
    xy=(xy-.5*(xy.min(0)+xy.max(0)))*w/np.ptp(xy,axis=0).max()
    # With the package in its nominal pose, local X and Y both point opposite the world axes.
    assert side in (-1,1)
    local=np.c_[center-xy[:,0],-side*xy[:,1],np.full(len(xy),side*PAD)]
    if abs(local[:,:2]).max(0)[0]>.039 or abs(local[:,1]).max()>.020:
        raise ValueError("target outside collision face")
    return src,np.split(local,np.cumsum([len(x) for x in raw[:-1]]))

def arclen(p):return np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]

def resample(p,n):
    s=arclen(p)
    u=np.linspace(0,s[-1],n+1)
    return np.stack([np.interp(u,s,t) for t in p.T],axis=1)

def docket(strokes,c):
    rows=[]
    def stay(stage,n,p=None,h=.0,w=1.,i=-1):
        rows.extend([(stage,p,h,w,i)]*n)
    def run(stage,n,p,q,h,g,u=1.,v=1.,i=-1):
        for t in ease(np.arange(1,n+1)/n):
            rows.append((stage,p+t*(q-p),h+t*(g-h),u+t*(v-u),i))
    stay("stabilize",c.settle)
    p=strokes[0][0]
    run("approach",c.transfer,p,p,c.clearance,c.clearance,0.,1.)
    stay("align",c.pause,p,c.clearance)
    for i,stroke in enumerate(strokes):
        if i:
            run("travel",9,p,stroke[0],c.clearance,c.clearance,i=i)
        p=stroke[0]
        run("lower",10,p,p,c.clearance,.0014,i=i)
        run("touch",7,p,p,.0014,-c.dip,i=i)
        stay("contact",4,p,-c.dip,i=i)
        count=max(2,int(np.ceil(arclen(stroke)[-1]/(c.speed*H))))
        for p in resample(stroke,count)[1:]:
            stay("draw",1,p,-c.dip,i=i)
        stay("contact",3,p,-c.dip,i=i)
        run("lift",7,p,p,-c.dip,.0014,i=i)
        run("lift",9,p,p,.0014,c.clearance,i=i)
    run("retreat",c.transfer,p,p,c.clearance,c.clearance,1.,0.)
    stay("park",8)
    return rows

class Plant:
    def __init__(self,env,s):
        self.env=env
        self.model=m=env.sim.model._model
        self.d=d=env.sim.data._data
        self.s=s
        self.site=env.robots[0].eef_site_id
        self.object=obj(env)
        self.tip=m.geom("pen_tip").id
        self.face=m.geom(ASSET+"_g1").id
        self.root=m.body("aux_robot0_base").id
        self.aux=m.geom_bodyid>=self.root
        self.lo,self.hi=m.actuator_ctrlrange[U].T
        self.fingers=np.zeros(m.ngeom,int)
        for i in range(m.ngeom):
            b=m.body(m.geom_bodyid[i]).name
            if b.startswith("gripper0_"):
                if "leftfinger" in b or "joint1_tip" in b:self.fingers[i]=1
                if "rightfinger" in b or "joint2_tip" in b:self.fingers[i]=2
        self.orig=env.env._pre_action
        env.env._pre_action=self.hook
        self.last=d.qpos[J].copy()
        self.kp=np.array([15800,14500,12000,10000,8500,7300,7000.])
        self.kv=np.array([665,560,390,295,200,167,151.])
        self.data=[]
        self.errors=Counter()
        self.W=np.zeros(6)
        self.clip=0
        self.sub=0

    def close(self):self.env.env._pre_action=self.orig

    def hook(self,act,policy_step=False):
        m,d=self.model,self.d
        self.orig(act,policy_step)
        # The first arm stays on original OSC_POSE. The appended arm has independent motors.
        goal=self.last+self.step*self.sub/SUB
        torque=d.qfrc_bias[V]+self.kp*(goal-d.qpos[J])+self.kv*(self.step/H-d.qvel[V])
        ctrl=np.clip(torque,self.lo,self.hi)
        self.clip+=int(np.any(torque!=ctrl))
        d.ctrl[U]=ctrl
        rot=d.xmat[self.object].reshape(3,3).copy()
        pos=d.xpos[self.object].copy()
        force=0.
        point=np.full(3,np.nan)
        fingers=np.zeros(2)
        bad=0
        foreign=0
        palm=0
        for i,c in enumerate(d.contact):
            a,b=c.geom
            if a==self.face or b==self.face:
                other=b if a==self.face else a
                mj.mj_contactForce(m,d,i,self.W)
                if other==self.tip:
                    force+=float(self.W[0])
                    point=rot.T@(c.pos-pos)
                    continue
                if self.fingers[other]:
                    fingers[self.fingers[other]-1]+=float(self.W[0])
                else:
                    foreign+=1
                    if m.body(m.geom_bodyid[other]).name=="gripper0_right_gripper":
                        palm+=1
            if self.aux[a] or self.aux[b]:
                bad+=1
                self.errors[(m.geom(a).name,m.geom(b).name)]+=1
        self.data.append(dict(qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),p=pos,r=rot,
            grip=d.site_xpos[self.site].copy(),grip_rot=d.site_xmat[self.site].reshape(3,3).copy(),
            tip=d.geom_xpos[self.tip].copy(),n=force,touch=point,pad=fingers,bad=bad,other=foreign,
            palm=palm,clipped=bool(np.any(torque!=ctrl))))
        self.sub+=1

    def tick(self,act,q):
        self.step=q-self.last
        self.sub=0
        self.env.step(act.copy())
        assert self.sub==SUB
        self.last=q.copy()

    def hold(self):
        d=self.d
        x,y=self.target
        p=d.site_xpos[self.site]
        rot=d.site_xmat[self.site].reshape(3,3)
        delta=np.r_[(x-p)/.05,R.from_matrix(y@rot.T).as_rotvec()/.5]
        return np.r_[np.clip(delta,-1.,1.),1.]

    def goal(self,point,h,w,via=0.,sidestep=0.,side=1):
        d=self.d
        rot=d.xmat[self.object].reshape(3,3)
        pos=d.xpos[self.object]
        theta=np.deg2rad(self.s.tilt)
        phi=np.deg2rad(self.s.azimuth)
        tangent=np.array([np.cos(phi),side*np.sin(phi),0.])
        normal=side*Z
        axis=rot@(np.sin(theta)*tangent-np.cos(theta)*normal)
        # Keep the true compressed nib's tangential centre above the intended contact.
        offset=max(0,-h)*np.tan(theta)
        target=pos+rot@(point+offset*tangent+(h+self.s.radius)*normal)
        a=PARK_Z+w*(axis-PARK_Z)
        p=PARK+w*(target-PARK)
        if via:p[1]-=via*np.sin(np.pi*w)
        if sidestep:p[0]-=sidestep*np.sin(np.pi*w)
        return p,a/np.linalg.norm(a)

def choose(j,c):
    with np.load(OUT/f"native/demo_{j}.npz") as x:
        good=x["held"].all(1)&~x["support"]&(x["object"][:,2]>=c.lift)
        for t in np.flatnonzero(good):
            if t>=4 and x["held"][t-4:t+1].all() and x["actions"][t,6]>0:
                return int(t)
    raise ValueError("no stable cut")

def guard(recent,initial):
    """Reject the current sim episode before computing a new goal on a falling object."""
    last=recent[-1]
    if all(np.min(x["pad"])<=.002 for x in recent[-10:]):
        return "lost opposed finger contact for 20 ms"
    if last["p"][2]<.14:
        return "object below the insertion workspace"
    here=last["r"].T@(last["grip"]-last["p"])
    if np.linalg.norm(here-initial)>.004:
        return "more than 4 mm relative slip"
    if any(x["n"]>1. for x in recent):
        return "tip force exceeded 1 N"
    return None

def play(env,j,mode="draw",cat="heart",s=Fixture(),c=Settings(),cut=None,verbose=False,commands=None):
    states,srcact=raw(j)
    t=choose(j,c) if cut is None else cut
    src,strokes=trajectory(cat,c.width,c.center,c.side)
    rows=docket(strokes,c) if mode!="idle" else []
    m=env.sim.model._model
    ik=IK(m)
    park=ik.solve(PARK,PARK_Z,BASE_Q)
    begin(env,expand(states[0],park))
    assert not env.check_success() and m.nq==66 and m.nu==16
    plant=Plant(env,s)
    d=plant.d
    ticklog=[]
    def execute(phase,i,act,q,stroke=-1):
        if commands is not None:
            assert phase==commands["phase"][len(ticklog)]
            act=commands["action"][len(ticklog)]
            q=commands["target"][len(ticklog)]
        plant.tick(act,q)
        if plant.errors:
            raise ValueError(f"unintended contact at {phase} tick {len(ticklog)}: {plant.errors}")
        ticklog.append(dict(phase=phase,source_index=i,stroke=stroke,action=act.copy(),
                       target=q.copy(),inside=bool(env.check_success())))
    def status(stage):
        if verbose:
            x=stats(env)
            print(stage,len(ticklog),x["object"].round(4),x["grasp_O"].round(4),x["held"],
                  "F",round(max((r["n"] for r in plant.data[-50:]),default=0),3),
                  "forbidden",dict(plant.errors),flush=True)
    try:
        for i,act in enumerate(srcact[:t]):
            execute("prefix",i,act,park)
        status("cut")
        plant.target=d.site_xpos[plant.site].copy(),d.site_xmat[plant.site].reshape(3,3).copy()
        initial=d.xmat[plant.object].reshape(3,3).T@(plant.target[0]-d.xpos[plant.object])
        last=None
        for k,(phase,point,h,w,idx) in enumerate(rows):
            if phase!=last:
                status(phase)
                last=phase
            if commands is not None:
                q=park
            elif point is None or mode=="hold":
                q=park if phase=="stabilize" or mode=="hold" else ik.last
            else:
                goal,axis=plant.goal(point,max(h,.003) if mode=="air" else h,w,c.via,c.sidestep,c.side)
                q=ik.solve(goal,axis)
            execute(phase,-1,plant.hold(),q,idx)
            # Historical diagnostics can be replayed as-is. New planning stops
            # before another controller command can chase a lost grasp.
            if commands is None:
                failure=guard(plant.data[-SUB:],initial)
                if failure:
                    raise ValueError(f"stopped at {phase} insert tick {k+1}: {failure}")
        status("resume")
        for i,act in enumerate(srcact[t:],t):
            execute("suffix",i,act,plant.last)
        success=bool(env.check_success())
        status("end")
        for _ in range(c.finish):
            execute("verify",-2,np.r_[np.zeros(6),-1.],plant.last)
        status("verified")
        control=stacked(ticklog)
        dynamics=stacked(plant.data)
        np.testing.assert_array_equal(control["action"][control["source_index"]>=0],srcact)
        np.testing.assert_array_equal(control["source_index"][control["source_index"]>=0],np.arange(len(srcact)))
        tinfo=dict(source_demo=j,source_frames=len(srcact),cut=t,inserted=len(rows),mode=mode,category=cat,
                source_id=src["key_id"],params=asdict(c),station=asdict(s),success=success,
                settled=bool(env.check_success()),aux_collisions={str(k):int(v) for k,v in plant.errors.items()},
                goal=env.env.parsed_problem["goal_state"],clipped=plant.clip,
                gripper_accumulator=[1.,-1.],control_hz=20,physics_hz=500,source_kind=src["origin"])
        return tinfo,control,dynamics,strokes
    finally:
        plant.close()

def metrics(r,a,d,strokes):
    t,n=r["cut"],r["inserted"]
    mask=np.repeat(a["source_index"]==-1,SUB)
    draw=np.repeat(a["phase"]=="draw",SUB)
    moving=np.repeat(np.isin(a["phase"],["travel","approach","retreat","align"]),SUB)
    mark=d["n"]>=MIN_F
    held=(d["pad"]>.002).all(1)
    clearance=d["p"][:,2]
    speed=abs(d["qvel"][:,V])/MAX_RATE
    site=(d["r"].transpose((0,2,1))@(d["grip"]-d["p"])[:,:,None])[:,:,0]
    diff=np.linalg.norm(site-site[t*SUB],axis=1)
    ref=np.concatenate([resample(stroke,max(1,int(np.ceil(arclen(stroke)[-1]/.00010)))) for stroke in strokes])
    coverage=excess=None
    if mark.any():
        ink=d["touch"][mark,:2]
        coverage=float((cKDTree(ink).query(ref[:,:2])[0]<=.00075).mean())
        _,keep=np.unique(np.floor(ink/.00020),axis=0,return_index=True)
        excess=float((cKDTree(ref[:,:2]).query(ink[keep])[0]>.00075).mean())
    result=dict(pass_place=r["success"] and r["settled"],mark_steps=int(mark.sum()),force_peak=float(d["n"].max()),
        speed_ratio=float(speed.max()),command_speed_ratio=float(np.max(abs(np.diff(a["target"],axis=0))/(H*MAX_RATE))),
        coverage=coverage,excess=excess,draw_contact=float(mark[draw].mean()) if draw.any() else None,
        travel_marks=int(mark[moving].sum()),unwanted_contact=int((d["bad"]>0).sum()),
        hold_fraction=float(held[mask].mean()) if n else None,
        object_env_steps=int((d["other"][mask]>0).sum()),slip_mm=float(diff[mask].max()*1e3) if n else None,
        min_height=float(clearance[mask].min()) if n else None,final_pos=d["p"][-1].tolist())
    if "palm" in d:
        result["palm_steps"]=int((d["palm"][mask]>0).sum())
        result["object_env_steps"]=int((d["other"][mask]>d["palm"][mask]).sum())
    return result

def store_run(folder,info,a,d,strokes):
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/"actions.npz",**a)
    np.savez_compressed(folder/"actual.npz",**d)
    np.savez_compressed(folder/"reference.npz",points=np.concatenate(strokes),
                 offsets=np.cumsum([0]+[len(s) for s in strokes]))
    dump(folder/"entry.json",info)

def attempt(env,j,mode,cat,s,c,folder=None,cut=None,verbose=False):
    info,a,d,strokes=play(env,j,mode,cat,s,c,cut,verbose)
    info["metrics"]=x=metrics(info,a,d,strokes)
    print(j,mode,"cut",info["cut"],"place",x["pass_place"],"other",info["aux_collisions"],"clips",info["clipped"],
          [round(x[k],4) if x[k] is not None else None for k in ("coverage","excess","draw_contact","force_peak",
           "speed_ratio","command_speed_ratio","hold_fraction","slip_mm","min_height")],flush=True)
    if folder:store_run(folder,info,a,d,strokes)
    return info

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("demo",type=int)
    parser.add_argument("modes",nargs="+",choices=["idle","hold","air","draw"])
    parser.add_argument("--cat",default="heart")
    parser.add_argument("--cut",type=int)
    parser.add_argument("--tilt",type=float,default=37.)
    parser.add_argument("--azimuth",type=float,default=0.)
    parser.add_argument("--dip",type=float,default=.00072)
    parser.add_argument("--center",type=float,default=-.021)
    parser.add_argument("--via",type=float,default=0.)
    parser.add_argument("--out")
    parser.add_argument("--verbose",action="store_true")
    args=parser.parse_args()
    env=environment()
    s=Fixture(tilt=args.tilt,azimuth=args.azimuth)
    attach(env,s)
    c=Settings(dip=args.dip,center=args.center,via=args.via)
    try:
        for mode in args.modes:
            save=OUT/args.out/(str(args.demo)+"_"+mode) if args.out else None
            attempt(env,args.demo,mode,args.cat,s,c,save,args.cut,args.verbose)
    finally:
        env.close()
