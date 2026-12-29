"""Screen handover candidates using the held pose alone, keeping the grip and the suffix intact."""
from insert import *
from dataclasses import replace
from collections import Counter

def preview(env,m,s,ik,j,config=None):
    cut=choose(j,Settings()) if config is None else config
    b=obj(env)
    with np.load(OUT/f"native/demo_{j}.npz") as a:
        q=a["q"][cut]
    d=ik.d
    d.qpos[:58]=q
    d.qpos[J]=DEFAULT_Q
    d.qpos[-1]=0
    mj.mj_forward(m,d)
    pos=d.xpos[b].copy()
    rot=d.xmat[b].reshape(3,3).copy()
    offset=rot.T@(d.site_xpos[env.robots[0].eef_site_id]-pos)
    return pos,rot,offset,cut

def examine(ik,s,state,center,park,via=0.,step_count=16,sidestep=0.):
    pos,rot,grasp,cut=state
    m,d=ik.m,ik.d
    theta,phi=np.deg2rad([s.tilt,s.azimuth])
    direction=rot@np.array([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),-np.cos(theta)])
    ik.last=park.copy()
    risk=Counter()
    margin=1.
    peak=0.
    near=100.
    def test(point,frac):
        nonlocal margin,peak,near
        axis=PARK_Z+frac*(direction-PARK_Z)
        old=ik.last
        q=ik.solve(point,axis/np.linalg.norm(axis),n=42)
        peak=max(peak,np.max(abs(q-old)))
        margin=min(margin,float(np.minimum(q-ik.lo,ik.hi-q).min()))
        mj.mj_fwdPosition(m,d)
        for c in d.contact:
            a,b=c.geom
            if not (ik.aux[a] or ik.aux[b]):continue
            if ik.tip in (a,b) and ik.face in (a,b):continue
            # Neighbouring links have a small design gap. Padding is for
            # swept separation from the scene, not a new self-collision rule.
            if ik.aux[a] and ik.aux[b] and c.dist>=0:continue
            near=min(near,c.dist)
            if c.dist<.001:
                risk["/".join(m.geom(g).name for g in c.geom)]+=1
    top=pos+rot@np.array([center,0.,PAD+s.radius+.011])
    try:
        for t in np.linspace(.0,1,step_count+1):
            p=PARK+t*(top-PARK)
            p[1]-=via*np.sin(t*np.pi)
            p[0]-=sidestep*np.sin(t*np.pi)
            test(p,t)
            if risk:
                return False,next(iter(risk))
        for x,y in ((0,0),(.008,.008),(-.008,.008),(-.008,-.008),(.008,-.008)):
            test(pos+rot@np.array([center+x,y,PAD+s.radius-.0006]),1.)
            if risk:
                return False,next(iter(risk))
    except ValueError:
        return False,"unreachable"
    if margin<.023:return False,"limits"
    return True,[round(float(margin),3),round(float(near),4),round(float(peak),3)]

def sweep(env,s,ids):
    m=attach(env,s)
    ik=IK(m)
    ik.aux=m.geom_bodyid>=m.body("aux_robot0_base").id
    ik.tip=m.geom("pen_tip").id
    ik.face=m.geom(ASSET+"_g1").id
    margins=m.geom_margin.copy()
    m.geom_margin[ik.aux]=.006
    park=ik.solve(PARK,PARK_Z,BASE_Q)
    results={}
    for j in ids:
        state=preview(env,m,s,ik,j)
        pos,rot,off,t=state
        sign=-1 if off[0]>0 else 1
        good=[]
        why=Counter()
        for tilt in (37,45,51,58,64):
            for az in (0,-23,-45,-65,-80,-90,-102,-120,-145,20):
                for via in (0.,.075):
                    cfg=replace(s,tilt=tilt,azimuth=az)
                    flag,values=examine(ik,cfg,state,.024*sign,park,via)
                    if flag:
                        good.append([tilt,az,via,*values])
                    else:
                        why[values]+=1
        results[j]=dict(center=.024*sign,good=good,errors=dict(why),cut=t,grasp=off.tolist())
        print(j,"grasp",off.round(3),"feasible",len(good),good[:3],"miss",why.most_common(3),flush=True)
    m.geom_margin[:]=margins
    return results

if __name__=="__main__":
    env=environment()
    try:
        s=Fixture()
        dump(OUT/"planning/probe.json",sweep(env,s,range(6)))
    finally:
        env.close()
