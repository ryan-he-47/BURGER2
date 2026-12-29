"""Direct TCP and jaw control. No object pose or object dimensions enter either motion planner."""
from dataclasses import replace
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from rig import (DT,DT_CMD,DEFAULTS,Rot,Solver,Patch,PARK,DOWN,SUPPORT_ARM,GRIP_R,GRIP_TCP)
from station import Layout,build
from physics import Physics
from teacher import SEED
from robot import SPEED_LIMIT,F_MARK
from motion import ease
from xyz_station import CartStation,HOME_POSE,Rejected,rounded,force_log
from apple_spec import CLEAR_Z,PLACES,TIME_LIMIT,PARK_HAND,PARK_PEN,TRIP_N,MAX_POINTS

class Apple(Patch):
    """Free YCB scan. A shared convex collision envelope for the gripper and pen."""
    def __init__(self):super().__init__("ycb_apple")
    def compile(self,root,work):
        ET.SubElement(work,"geom",name="wrap",type="mesh",mesh="scan",
                     contype="0",conaffinity="2",group="5",rgba="0 0 0 0")
        m=super().compile(root,work)
        m.geom("canvas").conaffinity[0]=0
        assert m.geom("skin").conaffinity[0]==1 and m.geom("wrap").conaffinity[0]==2
        return m

def flange(h):
    r=Rot.from_euler("xyz",h[4:],degrees=True).as_matrix()@GRIP_R
    return h[:3]*.001-r[:,2]*GRIP_TCP,r

def hand_state(d,m):
    idx=m.body("support_hand").id
    r=d.xmat[idx].reshape(3,3)
    tcp=d.xpos[idx]+r[:,2]*GRIP_TCP
    angles=Rot.from_matrix(r@GRIP_R.T).as_euler("xyz",degrees=True)
    return np.r_[1000*tcp,1000*d.qpos[15:17].sum(),angles]

def hand_plan(start,h,speed):
    values=np.r_[h,speed]
    if values.shape!=(8,) or not np.isfinite(values).all():raise Rejected("Use finite values and three orientation angles.")
    if not (415<=h[0]<=610 and -85<=h[1]<=85 and 127<=h[2]<=320):raise Rejected("Outside hand travel box.")
    if not 4<=h[3]<=80:raise Rejected("Gap must be 4..80 mm.")
    if (abs(h[4:])>[75,20,20]).any():raise Rejected("Orientation exceeds hand limits.")
    if not 5<=speed<=120:raise Rejected("Hand speed must be 5..120 mm/s.")
    delta=h-start
    duration=max(.15,1.5*np.linalg.norm(delta[:3])/speed,1.5*abs(delta[3])/90.,1.5*np.linalg.norm(delta[4:])/60.)
    n=int(np.ceil(duration/DT_CMD-1.e-10))
    poses=start+ease(np.arange(1,n+1)/n)[:,None]*delta
    return np.vstack([poses,np.tile(h,(4,1))])

class Station(CartStation):
    def __init__(self,name):
        x,y=PLACES[name]
        self.cfg=replace(DEFAULTS["ycb_apple"],object_x=x/1000.,object_y=y/1000.)
        self.p=Apple()
        self.layout=Layout()
        self.m=m=build(self.cfg,self.p,self.layout)
        self.ik=Solver(m);self.hik=Solver(m)
        self.fk=mj.MjData(m)
        self.nib=m.body("nib").id
        self.hand=m.body("support_hand").id
        self.hgoal=np.array(PARK_HAND,float)
        self.goal=np.r_[PARK_PEN,0.,0.]
        self.init=m.qpos0.copy()
        self.init[:7]=self.ik.solve(self.goal[:3]*.001,DOWN)
        self.init[SUPPORT_ARM]=self.hik.solve(*flange(self.hgoal),support=True,init=SEED)
        self.init[15:17]=self.hgoal[3]/2000.
        self.sim=Physics(m,self.init,int((TIME_LIMIT+10)/DT_CMD))
        self.ended=False
        self.halt=None
        self.used=0
        self.roll=0.
        self.call=0
        self.actions=[];self.phases=[];self.way=[];self.tags=[];self.goals=[]
        self.fractions=[];self.steps=[];self.trips=[];self.hposes=[]
        self.pensteps=0

    @property
    def work_left(self):
        return max(0.,TIME_LIMIT-1.3-self.seconds) if not self.ended else 0.

    def pick(self):raise Rejected("Specify explicit hand targets.")
    def turn(self,*args,**kw):raise Rejected("Use hand with a new orientation.")
    def finish(self):raise Rejected("Use hand and done. No return skill.")
    def check(self,require_pick=False):
        if self.halt or self.ended:raise Rejected("Trial ended.")
    def pen_clear(self):
        if self.goal[2]<CLEAR_Z-1e-7 or (self.sim.i and self.sim.a["fn"][self.sim.i-1]>.01):
            raise Rejected("First move the pen out of contact to commanded Z >=330 mm.")

    def _tick(self,action,stage,goal,roll,waypoint=0,fraction=0.,watch=False):
        sim=self.sim
        begin=sim.i
        action=np.asarray(action,dtype=np.float32)
        self.actions.append(action);self.phases.append(stage);self.way.append(waypoint)
        self.tags.append(self.call);self.goals.append(goal.copy());self.hposes.append(self.hgoal.copy())
        self.fractions.append(fraction)
        sim.tick(action.astype(float),trip_normal=TRIP_N if watch else None)
        self.steps.append(sim.i-begin)
        self.roll=roll
        self.goal=goal.copy()
        if sim.violations:self.halt="Unexpected collision: "+", ".join(sorted(sim.violations))
        if np.any(sim.d.warning.number):self.halt="Dynamics warning."
        return bool(watch and sim.a["fn"][sim.i-1]>TRIP_N)

    def position(self,x,y,z,gap,speed_mm_s,angles=None):
        self.check();self.pen_clear()
        if angles is None:angles=self.hgoal[4:]
        if np.shape(angles)!=(3,):raise Rejected("Angles must be [roll,pitch,yaw].")
        h=np.asarray([x,y,z,gap,*angles],float)
        seq=hand_plan(self.hgoal,h,speed_mm_s)
        if len(seq)*DT_CMD>self.work_left+1.e-7:raise Rejected("Hand move exceeds remaining robot time.")
        # A scratch IK path checks only robot feasibility. No preview of object contacts.
        prev=self.sim.current[7:14].copy()
        path=[]
        for t in seq:
            try:q=self.hik.solve(*flange(t),support=True,init=prev)
            except ValueError as exc:raise Rejected("Hand IK or joint limit. Change orientation or position.") from exc
            if np.any(abs(q-prev)>DT_CMD*SPEED_LIMIT):
                raise Rejected("Hand joint speed limit. Slow down or split the move.")
            path.append(np.r_[self.sim.current[:7],q,t[3]/2000.])
            prev=q
        for i,(cmd,t) in enumerate(zip(path,seq)):
            self.hgoal=t.copy()
            self._tick(cmd,"hand" if i<len(path)-4 else "hand_settle",self.goal,t[4])
            if self.halt:break

    def wait(self,seconds,done=False):
        self.check()
        if not done:self.pen_clear()
        if not np.isfinite(seconds) or not .05<=seconds<=4:raise Rejected("Wait from 0.05 to 4 s.")
        n=int(np.ceil(seconds/DT_CMD-1.e-9))
        if n*DT_CMD>(TIME_LIMIT-self.seconds if done else self.work_left)+1.e-7:raise Rejected("Not enough robot time.")
        if done and self.sim.i and self.sim.a["fn"][self.sim.i-1]>.01:raise Rejected("Move pen clear of contact first.")
        for _ in range(n):
            self._tick(self.sim.current.copy(),"done" if done else "hold",self.goal,self.roll)
            if self.halt:break
        if done:self.ended=not self.halt

    def feedback(self,start,event=None):
        sim=self.sim
        f=sim.a["fn"][start:sim.i]
        o=self.robot_reading()
        h=hand_state(self.fk,self.m)
        pads=sim.a["pad_N"][start:sim.i]
        finger=sim.a["pad_N"][sim.i-1] if sim.i else np.zeros(2)
        o.pop("roll_target_deg");o.pop("hand_roll_deg")
        o.update(t=round(self.seconds,4),work_s=round(self.work_left,3),
                 hand_goal=rounded(self.hgoal),hand_angles=rounded(h[4:]),gap_mm=round(float(h[3]),3),
                 finger_N=rounded(finger,2),finger_peak_N=rounded(pads.max(0,initial=0),2),
                 now_N=round(float(sim.a["fn"][sim.i-1]),3) if sim.i else 0.,
                 peak_N=round(float(f.max(initial=0)),3),ink_ms=int((f>=F_MARK).sum()*2),F5=force_log(f),
                 waypoints_left=MAX_POINTS-self.used,done=self.ended,stop=self.halt)
        if event:o["interrupted"]=event
        return o
