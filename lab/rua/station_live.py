"""State-preserving 20 Hz control of a freely moving scan. Rendering always uses scratch state."""
from dataclasses import asdict,replace
import numpy as np
import mujoco as mj
from experiment import (DEST, SPEED, T_MAX, MAX_POINTS, MAX_PARTS, RADIUS_MM, ROLL_LIMIT,
    TILT_PLAN, UV_LIM, GRIP, WIDTH, HEIGHT, SIZE_TOL, CENTER_TOL, dump, goal)
from rig import (PARK, DOWN, DT_CMD, DT, SUB, SUPPORT_ARM, Solver, DEFAULTS)
from band import Band, RADIUS, assess
from station import build, Layout
from teacher import SEED, support, check_extra, seam_diagnostics
from motion import schedule,ease
from paths import SETTLE,DRAW,LIFT,TRAVEL,AIR,PRELOAD,TIP_R
from robot import F_STAR,F_MARK
from physics import Physics, OPEN
from quality import certify, poses,sha_array
from between import allocate, Limits, split_one

class Invalid(ValueError):
    """A request that consumes a tool call without moving the robot."""

def box(points_mm):
    if not len(points_mm):
        return None
    mn,mx=points_mm.min(0),points_mm.max(0)
    centre=(mn+mx)/2
    extent=mx-mn
    return dict(min_uv_mm=mn.tolist(),max_uv_mm=mx.tolist(),center_mm=centre.tolist(),
                width_mm=float(extent[0]),height_mm=float(extent[1]),
                center_error_mm=float(np.linalg.norm(centre)),
                size_ok=bool(np.all(np.abs(extent-[WIDTH,HEIGHT])<=SIZE_TOL)),
                center_ok=bool(np.linalg.norm(centre)<=CENTER_TOL),
                angle_deg=float(np.degrees(extent[0]/RADIUS_MM)),
                min_fixed_tilt_deg=float(np.degrees(extent[0]/(2*RADIUS_MM))))

def freeze(raw,angle,first,mode,p,inputs):
    if not isinstance(raw,list) or not len(raw) or len(raw)>12:
        raise Invalid("Submit 1 to 12 pen-down polylines.")
    if mode=="manual":
        if angle is None or not np.isfinite(angle) or abs(angle)>ROLL_LIMIT:
            raise Invalid("Absolute holder roll must be within [-87,87] deg.")
    elif angle is not None:
        raise Invalid("The assisted interface accepts strokes only.")
    prepared=[]
    paths=[]
    for i,r in enumerate(raw):
        try: a=np.asarray(r,dtype=float)
        except (ValueError,TypeError) as exc: raise Invalid("Expected a list of [u,v] pairs.") from exc
        if a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or not np.isfinite(a).all():
            raise Invalid("Provide two or more finite [u,v] pairs per stroke.")
        if np.any(np.abs(a)>UV_LIM):
            raise Invalid(f"Stroke {i+1} leaves the permitted band.")
        arc=np.linalg.norm(np.diff(a,axis=0),axis=1).sum()
        if arc<.15 or arc>1650:
            raise Invalid("Invalid stroke length. Include at least two distinct points.")
        a=a/1000
        if mode=="manual":
            residual=np.abs(np.degrees(a[:,0]/RADIUS)-angle)
            if residual.max()>TILT_PLAN+1e-7:
                j=int(np.argmax(residual))
                raise Invalid(f"Stroke {i+1}, vertex {j+1}: nominal tilt {residual[j]:.2f} deg exceeds {TILT_PLAN:g}. No part executed.")
            pieces=[(a,dict(roll_rad=float(np.deg2rad(angle)),restart=False))]
        else:
            pieces=list(split_one(p,a,Limits()))
        for seg,metadata in pieces:
            paths.append(seg)
            prepared.append(dict(metadata,source_stroke=inputs+i,segment=first+len(paths)-1))
    return paths,prepared

def schedule_explicit(cfg,p,parts,meta,speed):
    if not len(parts):
        return schedule(cfg,p,coordinator=lambda x,y:None) # only lead-in poses are used
    info=[r.copy() for r in meta]
    def control(prog,mode):return allocate(prog,info,Limits())
    plan,a,b=schedule(cfg,p,parts,speed=speed,mode="segmented",coordinator=control)
    for m,r in zip(meta,info):
        m.update(start_tick=a+r["start_tick"],end_tick=a+r["end_tick"],air_ticks=r["air_ticks"])
    return plan,a,b

class Station:
    def __init__(self,mode="manual",speed=SPEED,grip=GRIP,solver_ratio=None):
        self.mode,self.speed=mode,speed
        self.p=p=Band()
        assert RADIUS*1000==RADIUS_MM
        self.cfg=cfg=replace(DEFAULTS["bottle"],grip_x=grip/1000)
        if solver_ratio is not None:
            self.cfg=cfg=replace(cfg,solver_ratio=float(solver_ratio))
        self.layout=Layout()
        self.m=m=build(cfg,p,self.layout)
        self.ik=ik=Solver(m)
        self.plan,self.a,_=schedule_explicit(cfg,p,[],[],speed)
        self.goals,self.q=support(cfg,p,ik,{"wrist":self.plan["wrist"][:self.a]},SEED)
        ik.d.qpos[SUPPORT_ARM]=self.q[0]
        ik.d.qpos[15:17]=OPEN
        self.init=ik.d.qpos.copy()
        self.sim=Physics(m,self.init,int(T_MAX/DT_CMD)+40)
        self.pen=self.init[:7].copy()
        self.depth=0.
        self.original=[]
        self.parts=[]
        self.meta=[]
        self.used=0
        self.actions=[]
        self.pen_goals=[]
        self.axes=[]
        self.correction=[]
        self.last=None
        self.picked=False
        self.ended=False
        self.halt=None
        self.b=None
        self.call_no=0

    def clear(self):
        if self.ended or self.halt:
            raise Invalid("Physical trial already ended.")
    @property
    def duration(self):
        return len(self.actions)*DT_CMD
    def pick(self):
        self.clear()
        if self.picked: raise Invalid("The bottle was already picked up.")
        self.picked=True
        self._advance(self.a-1)
    def paint(self,strokes,roll_deg=None):
        self.clear()
        if not self.picked: raise Invalid("Use pick_up before paint.")
        n=sum(len(r) for r in strokes)
        if self.used+n>MAX_POINTS:
            raise Invalid(f"Input exceeds the point budget of {MAX_POINTS}.")
        parts,meta=freeze(strokes,roll_deg,len(self.parts),self.mode,self.p,len(self.original))
        if len(self.parts)+len(parts)>MAX_PARTS:
            raise Invalid("The pen-down segment budget would be exceeded.")
        for r in meta:r["paint_call"]=self.call_no
        new=self.parts+parts
        info=[r.copy() for r in self.meta]+meta
        for i in range(1,len(new)):
            if np.linalg.norm(new[i][0]-new[i-1][-1])<1.e-10:
                info[i]["restart"]=True
        try:
            pl,a,b=schedule_explicit(self.cfg,self.p,new,info,self.speed)
            if len(pl["stage"])>int(T_MAX/DT_CMD):
                raise Invalid(f"Would take {len(pl['stage'])*DT_CMD:.2f} s including return. Entire call rejected.")
            # Support IK lives on a planning copy. No candidate is tried on the live body.
            goals,q=support(self.cfg,self.p,Solver(self.m),pl,SEED)
        except ValueError as exc:
            raise Invalid(str(exc)) from exc
        k=len(self.actions)+1
        assert self.a==a and k==(self.b or a)
        assert np.array_equal(q[:k],self.q[:k]),"support prefix changed"
        for key in ("wrist","stage","phase","stroke","uv","height","ref","normal"):
            s,t=pl[key][:k],self.plan[key][:k]
            assert np.array_equal(s,t,equal_nan=s.dtype.kind=="f"),("prefix",key)
        self.plan,self.b,self.goals,self.q=pl,b,goals,q
        self.original.extend([np.asarray(s,dtype=float)/1000 for s in strokes])
        self.parts,self.meta=new,info
        self.used+=n
        self._advance(b-1)
    def finish(self):
        self.clear()
        if not self.picked: raise Invalid("Pick up the object first.")
        if self.b is None:
            from motion import grip_schedule
            wrists,stages,_,_=grip_schedule(self.cfg,[],wide=True)
            self.plan.update(wrist=wrists,stage=stages)
            self.b=self.a
            self.goals,self.q=support(self.cfg,self.p,Solver(self.m),self.plan,SEED)
        self._advance(len(self.plan["stage"]))
        self.ended=not bool(self.halt)
    def _advance(self,until):
        for j in range(len(self.actions),until):
            try: self._one(j)
            except ValueError as exc:
                self.halt="IK: "+str(exc)
                break
            s=self.sim
            if s.violations: self.halt="Unintended collision"
            if s.a["fn"][s.i-SUB:s.i].max()>2.50:self.halt="Normal force > 2.50 N"
            if self.a<=j and self.plan["stage"][j]=="write" and (
                  s.pose()[0][2]-s.pose()[1][2,2]*self.cfg.radius_m <
                  self.init[19]-self.cfg.radius_m+.065):
                self.halt="Bottle dropped"
            if self.halt:break
    def _one(self,j):
        # Same pose feedback and force law as lab/scale/teacher.py. No future segments.
        k=min(j+1,len(self.plan["stage"])-1)
        goal,axis=PARK,DOWN
        delta=0.
        pl=self.plan
        sim=self.sim
        if self.b is not None and self.a<=k<self.b:
            ph=pl["phase"][j]
            if ph in (SETTLE,DRAW):
                self.depth=np.clip(self.depth+DT_CMD*np.clip(.009*(F_STAR-sim.fbar),-.012,.012),-.0035,.0035)
            elif ph!=LIFT:self.depth=0.
            center,rot=sim.pose()
            inc=self.goals[k][1]@self.goals[j][1].T
            center,rot=self.goals[k][0]+inc@(center-self.goals[j][0]),inc@rot
            h=pl["height"][k]
            normal=rot@pl["normal"][k]
            delta=self.depth*np.clip((AIR-h)/(AIR+PRELOAD),0.,1.)
            goal=center+rot@pl["ref"][k]+(TIP_R+h-delta)*normal
            axis=-normal
            if k<self.a+26:
                f=ease((k-self.a+1)/27.)
                goal=(1-f)*PARK+f*goal
                axis=(1-f)*DOWN+f*axis
                axis/=np.linalg.norm(axis)
            self.last=(goal,axis)
        elif self.last and self.b<=k<self.b+27:
            f=ease((k-self.b+1)/27.)
            goal=(1-f)*self.last[0]+f*PARK
            axis=(1-f)*self.last[1]+f*DOWN
            axis/=np.linalg.norm(axis)
        if self.last is not None and k<self.b+27:
            self.pen=self.ik.solve(goal,axis)
        self.pen_goals.append(goal)
        self.axes.append(axis)
        self.correction.append(delta)
        action=np.asarray([*self.pen,*self.q[k],pl["wrist"][k,3]],np.float32)
        self.actions.append(action)
        sim.tick(action.astype(float))
    def ink(self):
        a=self.sim.a
        indices=np.flatnonzero(a["fn"][:self.sim.i]>=F_MARK)
        return self.p.unwrap(a["contact_O"][indices]),indices
    def feedback(self,begin):
        s=self.sim
        wet,steps=self.ink()
        pos,rot=s.pose()
        interval=s.a["fn"][begin:s.i]
        vals=box(wet*1000)
        return dict(time_s=round(self.duration,3),held=self.picked and not self.ended and not self.halt,
               measured_roll_deg=round(float(np.degrees(np.arctan2(rot[2,1],rot[2,2]))),2),
               segment_peak_N=round(float(interval.max(initial=0)),3),segment_ink_ms=int(2*(steps>=begin).sum()),
               finger_N=s.a["pad_N"][s.i-1].round(2).tolist() if s.i else [0,0],
               ink_min_uv_mm=np.round(vals["min_uv_mm"],2).tolist() if vals else None,
               ink_max_uv_mm=np.round(vals["max_uv_mm"],2).tolist() if vals else None,
               last_ink_uv_mm=(wet[-1]*1000).round(2).tolist() if vals else None,
               pen_segments=len(self.parts),points=self.used,
               remaining_including_return_s=round(T_MAX-self.duration,2),finished=self.ended,stop=self.halt)
