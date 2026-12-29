"""Second-stage search for unresolved approach cases at the same grasp."""
from clearance import *

def expand_search(env,s,j):
    m=attach(env,s)
    ik=IK(m)
    ik.aux=m.geom_bodyid>=m.body("aux_robot0_base").id
    ik.tip=m.geom("pen_tip").id
    ik.face=m.geom(ASSET+"_g1").id
    margins=m.geom_margin.copy()
    m.geom_margin[ik.aux]=.006
    park=ik.solve(PARK,PARK_Z,BASE_Q)
    state=preview(env,m,s,ik,j)
    center=.024 if state[2][0]<0 else -.024
    good=[]
    why=Counter()
    for tilt in (37,45,51,58,64,30):
        for az in (-70,-80,-90,-100,-110,-120,-130,-140,-150,-160,-170,-180,160,140,120,90):
            for via in (0.,.05,.105,.135):
                for sidestep in (.045,.092,.13,.158):
                    cfg=replace(s,tilt=tilt,azimuth=az)
                    flag,values=examine(ik,cfg,state,center,park,via,25,sidestep)
                    if flag:
                        good.append([tilt,az,via,sidestep,*values])
                    else:
                        why[values]+=1
        print(j,tilt,len(good),good[:2],why.most_common(3),flush=True)
    m.geom_margin[:]=margins
    return dict(good=good,errors=dict(why),center=center,cut=state[3])

if __name__=="__main__":
    env=environment()
    try:
        j=int(sys.argv[1])
        dump(OUT/f"planning/detour_{j}.json",expand_search(env,Fixture(),j))
    finally:
        env.close()
