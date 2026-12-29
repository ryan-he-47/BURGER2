"""Validate released action sequences with the original single-arm BDDL success predicate."""
from native_env import *

def raw(j):
    pack=OUT/"raw"/f"demo_{j}.npz"
    prov=load(pack.with_suffix(".json"))
    with np.load(pack,allow_pickle=False) as f:
        states=f["states"].copy()
        actions=f["actions"].copy()
    for k,x in (("actions",actions),("states",states)):
        import hashlib
        assert prov[k+"_sha256"]==hashlib.sha256(x.tobytes()).hexdigest()
    assert np.isfinite(actions).all() and len(states)==len(actions)
    return states,actions

def obj(env):
    return env.env.obj_body_id[ASSET]

def stats(env):
    m,d=env.sim.model._model,env.sim.data._data
    h=env.robots[0].eef_site_id
    b=obj(env)
    w=d.xpos[b]
    r=d.xmat[b].reshape(3,3)
    p=d.site_xpos[h].copy()
    rot=d.site_xmat[h].reshape(3,3).copy()
    other=[]
    for c in d.contact:
        bodies=[m.geom_bodyid[g] for g in c.geom]
        if b in bodies:
            other.append(m.body(bodies[1-bodies.index(b)]).name)
    grasp=[any(x.startswith("gripper0_") and (name in x or joint in x) for x in other)
           for name,joint in [("leftfinger","joint1_tip"),("rightfinger","joint2_tip")]]
    return dict(object=w.copy(),rotation=r.copy(),site=p,orientation=rot,held=grasp,
             support=np.any([not x.startswith(("gripper0_","pen_")) for x in other]),
             grasp_O=r.T@(p-w),inside=env.check_success())

def stacked(records):
    return {key:np.asarray([x[key] for x in records]) for key in records[0]}

def inspect(env,j):
    states,actions=raw(j)
    begin(env,states[0])
    assert not env.check_success()
    frames=[]
    for k,act in enumerate(actions):
        z=stats(env)
        z.update(q=env.sim.data.qpos.copy(),vel=env.sim.data.qvel.copy())
        frames.append(z)
        env.step(act.copy())
    z=stats(env)
    z.update(q=env.sim.data.qpos.copy(),vel=env.sim.data.qvel.copy())
    frames.append(z)
    a=stacked(frames)
    m=env.sim.model._model
    b=obj(env)
    arm_diff=np.abs(states[:,1:8]-a["q"][:-1,:7])
    k=m.jnt_qposadr[m.body_jntadr[b]]
    obj_diff=np.linalg.norm(states[:,1+k:1+k+3]-a["object"][:-1],axis=1)
    held=np.array(a["held"]).all(1)&~a["support"]
    lift=np.flatnonzero(held)
    grasp_pose=a["grasp_O"][lift[len(lift)//2]] if len(lift) else None
    gmid=lift[len(lift)//2] if len(lift) else None
    entry=dict(id=j,n=len(actions),success=bool(env.check_success()),first_success=int(np.flatnonzero(a["inside"])[0]) if a["inside"].any() else None,
        first_grasp=int(lift[0]) if len(lift) else None,last_grasp=int(lift[-1]) if len(lift) else None,
        held_frames=len(lift),target_z_max=float(a["object"][:,2].max()),
        arm_rad_max=float(arm_diff.max()),target_mm_max=float(1000*obj_diff.max()),
        object_start=a["object"][0].tolist(),goal_condition=env.env.parsed_problem["goal_state"])
    if gmid is not None:
        entry.update(in_hand=grasp_pose.tolist(),mid=a["object"][gmid].tolist(),attitude=a["rotation"][gmid].tolist())
    dest=OUT/"native"
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/f"demo_{j}.npz",actions=actions,**a)
    dump(dest/f"demo_{j}.json",entry)
    print(j,"frames",len(actions),"success",entry["success"],"joint",round(arm_diff.max(),4),"mm",round(1000*obj_diff.max(),3),
       "grasp",entry["first_grasp"],entry["last_grasp"],len(lift),"height",round(entry["target_z_max"],3),
       "local grasp",np.round(grasp_pose,3) if gmid is not None else None,flush=True)
    return entry

if __name__=="__main__":
    env=environment()
    try:
        summary=[inspect(env,int(x)) for x in (sys.argv[1:] or range(6))]
        if not sys.argv[1:]:
            dump(OUT/"native/summary.json",summary)
    finally:
        env.close()
