"""Identify the unlogged finger integrator using only three open-gripper steps."""
from native_replay import *
def check():
    rows=[]
    env=environment()
    try:
        for j in range(6):
            states,actions=raw(j)
            assert np.all(actions[:3,-1]==-1.) and np.isclose(states[0,0],.25)
            for name,g in [("cold",0.),("matched",float(states[0,8]/.020-1)),("opened",1.)]:
                env.reset()
                env.set_init_state(states[0])
                robot=env.robots[0]
                robot.gripper.current_action=np.array([g,-g],float)
                q=[]
                for a in actions[:3]:
                    env.step(a.copy())
                    q.append(env.sim.data.qpos[7:9].copy())
                err=np.abs(np.array(q)-states[1:4,8:10])*1e3
                rows.append(dict(j=j,controller=name,initial=g,first_mm=float(err[0].max()),max_mm=float(err.max())))
        for k in ("cold","matched","opened"):
            print(k,max(x["max_mm"] for x in rows if x["controller"]==k))
        dump(OUT/"gripper.json",rows)
    finally:env.close()
if __name__=="__main__":check()
