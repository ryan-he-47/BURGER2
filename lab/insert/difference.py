"""Diagnose the earliest dynamic mismatch against a previous saved rollout."""
from verify import *

def inspect(folder,reset=False):
    info=load(folder/"entry.json")
    act=read_arrays(folder/"actions.npz")
    j,mode=info["source_demo"],info["mode"]
    old=read_arrays(folder/"actual.npz")
    s=Fixture(**info["station"])
    c=Settings(**info["params"])
    env=environment()
    try:
        m=attach(env,s)
        for repeat in range(2):
            if reset:
                env.seed(0)
                env.robots[0].gripper.current_action[:]=0
            print("pre reset",repeat,env.robots[0].gripper.current_action,flush=True)
            i,a,d,strokes=play(env,j,mode,info["category"],s,c,info["cut"],commands=act)
            print("initial joints",env.robots[0].controller.initial_joint,flush=True)
            for k in ("ctrl","qpos","qvel","p","grip","n","touch"):
                x,y=d[k],old[k]
                delta=np.nan_to_num(abs(x-y))
                dt=delta.reshape(len(delta),-1)
                diff=np.flatnonzero(dt.max(1)>1.e-12)
                if len(diff):
                    h=diff[0]
                    print(k,"first",h,"col",int(np.argmax(dt[h])),"delta",dt[h].max(),"max",dt.max(),flush=True)
                    if k=="ctrl":print("  c",np.round(x[h][:9],8),np.round(y[h][:9],8))
            if repeat==0:
                prev=d
            else:print("repeat drift",np.max(abs(d["qpos"]-prev["qpos"])),flush=True)
    finally:
        env.close()
if __name__=="__main__":inspect(OUT/sys.argv[1],"--reset" in sys.argv)
