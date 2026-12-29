"""Stateful world-space robot. No surface map, contact controller or pen projection on the move path."""
from dataclasses import replace
import numpy as np
import mujoco as mj
from rig import (DEFAULTS, PARK, DT, DT_CMD, SUB, ELEVATION, Solver,
                 SUPPORT_ARM, GRIP_TCP, GRIP_R, grip_pose)
from robot import F_MARK,SPEED_LIMIT
from motion import grip_schedule,ease
from station import Layout,build
from band import Band
from teacher import SEED,support
from physics import Physics,OPEN
from xyz_spec import (LIMITS_MM,MAX_TILT,MAX_ROLL,MAX_POINTS,MAX_CHUNK,TIME_LIMIT,
                      RETURN_RESERVE,TURN_Z,LIFT_MM,TRIP_N,HARD_N,LOG_HZ)

HOME_POSE=np.r_[1000*PARK,0.,0.]
BIN=round(1/(LOG_HZ*DT))
assert BIN*DT==1/LOG_HZ
class Rejected(ValueError):pass

def rounded(a,n=3):return np.round(np.asarray(a,float),n).tolist()
def axis(goal):
    a=np.r_[np.tan(np.radians(goal[3:])), -1.]
    return a/np.linalg.norm(a)
def norm_pose(row):
    try:p=np.asarray(row,dtype=float)
    except (TypeError,ValueError) as e:raise Rejected("Expected [X,Y,Z] or [X,Y,Z,tiltX,tiltY].") from e
    if p.shape not in [(3,),(5,)] or not np.all(np.isfinite(p)):
        raise Rejected("Use three or five finite numbers per waypoint.")
    if any(x<low or x>high for x,(low,high) in zip(p,LIMITS_MM)):raise Rejected("Outside the world travel box.")
    if len(p)==3:p=np.r_[p,0.,0.]
    if np.abs(p[3:]).max()>MAX_TILT or -axis(p)[2]<np.cos(np.radians(MAX_TILT))-1.e-10:
        raise Rejected("Tilt exceeds the 42 degree cone.")
    return p

def force_log(force):
    """Exact 5 Hz block means and maxima to 1 mN. Trim only zero bins, retaining offsets."""
    rows=[]
    for i in range(0,len(force),BIN):
        f=force[i:i+BIN]
        rows.append([round(float(f.mean()),3),round(float(f.max()),3)])
    wet=[i for i,row in enumerate(rows) if row[1]>0]
    a,b=(wet[0],wet[-1]+1) if wet else (0,0)
    return dict(bins=len(rows),offset=a,N=rows[a:b])

def pose_from_joints(m,fk,q):
    fk.qpos[:7]=q;fk.qpos[7]=0.
    mj.mj_kinematics(m,fk)
    nib=m.body("nib").id
    a=fk.xmat[nib].reshape(3,3)[:,2]
    return np.r_[fk.xpos[nib]*1000,np.degrees(np.arctan2(a[:2],-a[2]))]

class CartStation:
    def __init__(self):
        self.cfg=cfg=replace(DEFAULTS["bottle"],grip_x=.04)
        self.layout=Layout()
        self.p=p=Band()
        self.m=m=build(cfg,p,self.layout)
        self.origin=cfg.origin(p) # calibrated gripper macro only
        self.ik=ik=Solver(m)
        self.fk=mj.MjData(m)
        self.nib=m.body("nib").id
        self.hand=m.body("support_hand").id
        self.hik=Solver(m)
        wrists,stages,a,_=grip_schedule(cfg,[],wide=True)
        _,grip=support(cfg,p,ik,{"wrist":wrists[:a]},SEED)
        ik.d.qpos[SUPPORT_ARM]=grip[0]
        ik.d.qpos[15:17]=OPEN
        self.init=ik.d.qpos.copy()
        self.pick_seq=list(zip(stages[:a-1],wrists[1:a],grip[1:a]))
        self.sim=Physics(m,self.init,round((TIME_LIMIT+10)/DT_CMD))
        self.goal=HOME_POSE.copy()
        self.roll=0.
        self.picked=False
        self.ended=False
        self.halt=None
        self.used=0
        self.call=0
        self.actions=[]
        self.steps=[]
        self.phases=[]
        self.way=[]
        self.tags=[]
        self.goals=[]
        self.fractions=[]
        self.rolls=[]
        self.trips=[]
        self.pensteps=0

    @property
    def seconds(self):return self.sim.i*DT
    @property
    def work_left(self):return max(0.,TIME_LIMIT-RETURN_RESERVE-self.seconds)
    def check(self,require_pick=True):
        if self.halt or self.ended:raise Rejected("Episode ended.")
        if require_pick and not self.picked:raise Rejected("Call pick_up first.")

    def robot_reading(self):
        # Only robot-mounted measurements. Nothing from the free object's qpos is returned.
        d=self.fk
        d.qpos[:17]=self.sim.d.qpos[:17]
        mj.mj_kinematics(self.m,d)
        palm=d.xmat[self.hand].reshape(3,3)
        center=d.xpos[self.hand]+palm[:,2]*GRIP_TCP
        rot=palm@GRIP_R.T
        return dict(goal=rounded(self.goal),tip=rounded(d.xpos[self.nib]*1000),
            compression_mm=round(float(d.qpos[7]*1000),3),
            hand_tcp=rounded(center*1000),hand_roll_deg=round(float(np.degrees(np.arctan2(rot[2,1],rot[2,2]))),3),
            roll_target_deg=round(float(self.roll),3))

    def _tick(self,action,stage,goal,roll,waypoint=0,fraction=0.,watch=False):
        sim=self.sim
        begin=sim.i
        action=np.asarray(action,dtype=np.float32)
        self.actions.append(action)
        self.phases.append(stage)
        self.way.append(waypoint)
        self.tags.append(self.call)
        self.goals.append(goal.copy())
        self.fractions.append(fraction)
        self.rolls.append(roll)
        sim.tick(action.astype(float),trip_normal=TRIP_N if watch else None)
        self.steps.append(sim.i-begin)
        if sim.violations:self.halt="Unexpected collision."
        if stage in ("move","turn","safety_lift","safety_settle","withdraw") and sim.a["base_N"][sim.i-1]>.2:
            self.halt="Unexpected support contact."
        # A separate loss-of-grasp interlock. Never contributes to position targets.
        if stage in ("move","turn","safety_lift","safety_settle") and sim.d.qpos[19]<.205:
            self.halt="Dropped object."
        self.roll=roll
        self.goal=goal.copy()
        return bool(watch and sim.a["fn"][sim.i-1]>TRIP_N)

    def pick(self):
        self.check(False)
        if self.picked:raise Rejected("Bottle already lifted.")
        self.picked=True
        for stage,wrist,q in self.pick_seq:
            self._tick(np.r_[self.init[:7],q,wrist[3]],str(stage),self.goal,0.)
            if self.halt:break

    def _support_ik(self,wrists):
        start=self.sim.current[7:14]
        targets=[]
        for back,h,r,_ in wrists:
            goal=grip_pose(self.cfg,self.origin,height=h,angle=r,back=back)
            try:q=self.hik.solve(*goal,support=True,init=start)
            except ValueError as exc:raise Rejected("Holder IK or joint limit. Request a smaller roll.") from exc
            targets.append(q)
            start=q
        return targets

    def turn(self,roll_deg):
        self.check()
        if not np.isfinite(roll_deg) or abs(roll_deg)>MAX_ROLL:raise Rejected("Holder angle outside [-87,87].")
        if self.goal[2]<TURN_Z-1.e-7 or self.sim.a["fn"][self.sim.i-1]>.01:
            raise Rejected("Lift the pen clear to commanded Z >=320 before turning.")
        diff=float(roll_deg)-self.roll
        n=max(2,int(np.ceil(1.55*abs(np.deg2rad(diff))/(1.1*DT_CMD))))
        if (n+4)*DT_CMD>self.work_left:raise Rejected("Turn would use the reserved time.")
        angles=np.r_[self.roll+diff*ease(np.arange(1,n+1)/n),[roll_deg]*4]
        wrists=[(0.,ELEVATION,np.deg2rad(r),self.cfg.closing) for r in angles]
        q=self._support_ik(wrists)
        pen=self.sim.current[:7].copy()
        for r,j in zip(angles,q):
            self._tick(np.r_[pen,j,self.cfg.closing],"turn",self.goal,float(r))
            if self.halt:break

    def _path(self,points,speed,max_s=None):
        """Scratch tool-axis IK only. World paths are piecewise linear in XYZ and tilt angles."""
        seq=[]
        start=self.goal.copy()
        prev=self.sim.current[:7].copy()
        for k,end in enumerate(points,1):
            delta=end-start
            n=max(1,int(np.ceil(max(np.linalg.norm(delta[:3])/speed,
                                      np.linalg.norm(delta[3:])/40.)/DT_CMD-1.e-10)))
            if max_s is not None and (len(seq)+n)*DT_CMD>max_s+1.e-8:
                raise Rejected("Trajectory would exceed remaining motion time. Shorten the call.")
            for j in range(1,n+1):
                g=start+delta*(j/n)
                try:q=self.ik.solve(g[:3]/1000.,axis(g),init=prev)
                except ValueError as exc:raise Rejected(f"IK or joint limit on waypoint {k}. Try a smaller tilt or a different position.") from exc
                if np.any(abs(q-prev)>DT_CMD*SPEED_LIMIT):
                    raise Rejected(f"Arm speed screen at waypoint {k}. Try reducing speed or tilt.")
                seq.append((q,g,k,(j-1)/n,1/n))
                prev=q
            start=end
        return seq

    def _relieve(self,action_start,k,fraction):
        sim=self.sim
        trip=sim.i-1
        requested=self.goal.copy()
        self.goal=pose_from_joints(self.m,self.fk,sim.current[:7])
        event=dict(call=self.call,step=trip,move_t_s=round((trip-action_start)*DT,4),
            waypoint=int(k),fraction=round(float(fraction),5),
            first_over_N=round(float(sim.a["fn"][trip]),5),
            tip_at_trip=rounded(sim.a["tip_W"][trip]*1000),
            interrupted_goal=rounded(self.goal),discarded=True)
        self.trips.append(event)
        if not self.halt:
            # No surface query. Begin a world +Z retreat on the very next 2 ms physics step.
            end=self.goal.copy()
            end[2]+=LIFT_MM
            try:seq=self._path([end],30.)
            except Rejected:
                self.halt="Retreat IK failed."
                seq=[]
            for q,g,_,_,_ in seq:
                self._tick(np.r_[q,sim.current[7:]],"safety_lift",g,self.roll)
                if self.halt:break
            if not self.halt:
                for _ in range(4):self._tick(sim.current.copy(),"safety_settle",self.goal,self.roll)
        peak=float(sim.a["fn"][trip:sim.i].max())
        event.update(free=bool(sim.a["fn"][sim.i-1]<.01),peak_N=round(peak,5),
                     after_lift=rounded(self.goal),end_step=int(sim.i))
        if not event["free"]:self.halt=self.halt or "Force did not clear."
        if peak>HARD_N:self.halt=self.halt or "Severe overload above 2.50 N."
        return event

    def move(self,points,speed_mm_s):
        self.check()
        if not 1<=len(points)<=MAX_CHUNK:raise Rejected(f"Submit 1 to {MAX_CHUNK} waypoints.")
        if self.used+len(points)>MAX_POINTS:raise Rejected("Not enough waypoints remaining.")
        if not 1<=speed_mm_s<=45:raise Rejected("Speed must be 1 to 45 mm/s.")
        path=[norm_pose(z) for z in points]
        seq=self._path(path,float(speed_mm_s),self.work_left)
        self.used+=len(points)
        start=self.sim.i
        for q,g,k,prev,frac in seq:
            trip=self._tick(np.r_[q,self.sim.current[7:]],"move",g,self.roll,k,prev+frac,True)
            if trip:
                return self._relieve(start,k,prev+frac*self.steps[-1]/SUB)
            if self.halt:break
        return None

    def finish(self):
        self.check()
        up=self.goal.copy()
        up[2]=max(325.,up[2])
        clear=up.copy()
        clear[3:]=0.
        seq=self._path([up,clear,HOME_POSE],40.)
        w,stage,_,end=grip_schedule(self.cfg,[np.deg2rad(self.roll)],wide=True)
        after=w[end:]
        q=self._support_ik(after)
        if self.seconds+(len(seq)+len(after))*DT_CMD>TIME_LIMIT+1.e-7:
            raise Rejected("Move back toward home to leave enough return time.")
        start=self.sim.i
        for pos,g,k,prev,frac in seq:
            tripped=self._tick(np.r_[pos,self.sim.current[7:]],"withdraw",g,self.roll,k,prev+frac,True)
            if tripped:return self._relieve(start,k,prev+frac*self.steps[-1]/SUB)
            if self.halt:return
        for i,(row,target) in enumerate(zip(after,q)):
            self._tick(np.r_[self.sim.current[:7],target,row[3]],str(stage[end+i]),self.goal,float(np.degrees(row[2])))
            if self.halt:break
        self.ended=not bool(self.halt)

    def feedback(self,start,event=None):
        s=self.sim
        f=s.a["fn"][start:s.i]
        info=self.robot_reading()
        info.update(t=round(self.seconds,4),work_s=round(self.work_left,3) if not self.ended else 0.,
              held=self.picked and not self.halt and not self.ended,
              finger_N=rounded(s.a["pad_N"][s.i-1],2) if s.i else [0.,0.],
              now_N=round(float(s.a["fn"][s.i-1]),3) if s.i else 0.,
              peak_N=round(float(f.max(initial=0)),3),ink_ms=int((f>=F_MARK).sum()*2),
              F5=force_log(f),waypoints_left=MAX_POINTS-self.used,done=self.ended,stop=self.halt)
        if event:info["interrupted"]=event
        return info
