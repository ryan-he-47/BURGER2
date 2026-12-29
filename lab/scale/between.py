"""One-source-stroke scheduling with a tilt budget. Distances in m, angles in rad."""
from dataclasses import dataclass
import numpy as np
from paths import program, TRAVEL, DRAW, dense
from motion import ease, schedule
from rig import DT_CMD

@dataclass(frozen=True)
class Limits:
    tilt_deg: float=42.
    margin_deg: float=3.
    roll_deg: float=87.
    max_slew: float=1.1
    align: float=.20

    def __post_init__(self):
        if not (0 < self.margin_deg < self.tilt_deg < 90 and 0 < self.roll_deg < 90
                and self.max_slew>0 and self.align>=0):
            raise ValueError("bad tilt/roll budget")


def split_one(p,points,limits):
    """Only the current stroke. Insert extra samples along long edges, retaining every corner."""
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("invalid current stroke")
    lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
    steps=np.maximum(1,np.ceil(lengths/.00025).astype(int))
    path=np.concatenate([np.linspace(a,b,k,endpoint=False) for a,b,k in
                         zip(points[:-1],points[1:],steps)]+[points[-1:]])
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    _,n=p.lift(path)
    # z-component of R_x(alpha)*n is rho*cos(alpha-theta).
    theta=np.arctan2(n[:,1],n[:,2])
    rho=np.hypot(n[:,1],n[:,2])
    z=np.cos(np.deg2rad(limits.tilt_deg-limits.margin_deg))
    cap=np.deg2rad(limits.roll_deg)
    if np.any(rho<z-1e-10):
        raise ValueError("axial tilt cannot be corrected by a roll")
    span=np.arccos(np.clip(z/rho,0,1))
    lo,hi=np.maximum(-cap,theta-span),np.minimum(cap,theta+span)
    if (lo>hi).any():
        raise ValueError("surface requires more roll than permitted")
    start=0
    while True:
        a,b=lo[start],hi[start]
        end=start
        while end+1<len(path):
            u,v=max(a,lo[end+1]),min(b,hi[end+1])
            if v<u:
                break
            a,b,end=u,v,end+1
        if end==start and end+1<len(path):
            raise ValueError("discontinuous normal at segment boundary")
        # Minimise the maximum residual roll of this segment. No inspection of later strokes.
        window=theta[start:end+1]
        aim=np.clip(.5*(window.max()+window.min()),a,b)
        yield path[start:end+1],dict(from_m=float(s[start]),to_m=float(s[end]),
            roll_rad=float(aim),lo=float(a),hi=float(b),restart=bool(start))
        if end==len(path)-1:
            break
        start=end  # exact common endpoint retained on both sides of the pen lift


def segments(p,strokes,limits):
    paths,info=[],[]
    for i,stroke in enumerate(strokes):
        for pts,row in split_one(p,stroke,limits):
            info.append(dict(source_stroke=i,segment=len(paths),**row))
            paths.append(pts)
    return paths,info


def allocate(prog,info,limits):
    # Re-time pen-up transfers only. A stroke starts after a finite settling dwell.
    indices,angles=[],[]
    prev=0.
    for row in info:
        j=row["segment"]
        ids=np.flatnonzero(prog["stroke"]==j)
        air=ids[prog["phase"][ids]==TRAVEL]
        ink=ids[prog["phase"][ids]!=TRAVEL]
        assert len(air)>0 and np.array_equal(ids,np.r_[air,ink])
        goal=row["roll_rad"]
        count=max(len(air),int(np.ceil(1.55*abs(goal-prev)/(limits.max_slew*DT_CMD))),2)
        dwell=int(np.ceil(limits.align/DT_CMD))
        # Fractional indexing interpolates the travel pose and normals below.
        indices.extend(np.linspace(air[0],ink[0],count,endpoint=False))
        angles.extend(prev+(goal-prev)*ease(np.arange(count)/count))
        indices.extend([ink[0]]*dwell)
        angles.extend([goal]*dwell)
        row.update(air_ticks=count+dwell,start_tick=len(indices),end_tick=len(indices)+len(ink))
        indices.extend(ink)
        angles.extend([goal]*len(ink))
        prev=goal
    x=np.asarray(indices)
    i=x.astype(int)
    j=np.minimum(i+1,len(prog["phase"])-1)
    result={}
    for k,y in prog.items():
        if k in ("phase","stroke"):
            result[k]=y[i].copy()
        else:
            f=(x-i).reshape((-1,)+(1,)*(y.ndim-1))
            result[k]=y[i]*(1-f)+y[j]*f
    result["normal"]/=np.linalg.norm(result["normal"],axis=1,keepdims=True)
    for row in info:
        k=row["start_tick"]
        result["phase"][k-dwell:k]=TRAVEL
    angle=np.array(angles)
    assert np.max(np.abs(np.diff(angle)))/DT_CMD<=limits.max_slew+1e-10
    return result,angle


def make(cfg,p,strokes,limits=Limits(),speed=.52):
    parts,info=segments(p,strokes,limits)
    def coordinator(prog,mode):
        return allocate(prog,info,limits)
    plan,a,b=schedule(cfg,p,parts,speed=speed,mode="segmented",coordinator=coordinator)
    source=np.full(len(plan["stroke"]),-1)
    source[a:b]=np.array([r["source_stroke"] for r in info])[plan["stroke"][a:b]]
    plan["source_stroke"]=source
    for row in info:
        row["start_tick"]+=a
        row["end_tick"]+=a
    return plan,a,b,info
