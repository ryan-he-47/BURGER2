"""Offline controls. They do not enter any of the three experimental sessions."""
from concurrent.futures import ThreadPoolExecutor
from apple_agent import Trial,toolkit
from apple_spec import CACHE,OUT,CASES,PLACES,read,dump,prompt
from apple_station import Station
from xyz_audit import replay_action,load
import numpy as np
from quality import sha_array

def centre(s):
    x,r=s.sim.pose()
    return (x+r@s.m.body("work").ipos)*1000.

def preflight():
    f=CACHE/"fixture";f.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        t=pool.submit(Trial,"smile",f).result()
        s=t.s;k=toolkit(t,pool)
        def go(name,ok=True,**args):
            before=len(t.calls);result=k.execute_tool(name,args)
            assert len(t.calls)==1+before and bool(result.success)==ok,(name,args,result.error)
            return t.calls[-1]["obs"]
        def hand(x,y,z,gap,speed=80,ok=True,**kw):
            return go("hand",ok,x=x,y=y,z=z,gap=gap,speed_mm_s=speed,**kw)
        try:
            assert {r["name"] for r in read(f/"schema.json")}=={"observe","hand","move","done","wait_still","force_log"}
            o=go("observe")
            assert o["hand_tcp"]==[562.,31.,226.] and o["tip"]==[383.,-70.,355.]
            assert not set(o).intersection({"radius","pose","held","object_center","lift","grasped","surface","uv"})
            assert len(t.calls[0]["images"])==4
            start=centre(s)
            for args in [(414,0,255,74),(555,0,240,89),(558,0,100,66)]:
                hand(*args,ok=False)
            assert not s.sim.i
            hand(559,-14,157,80)
            hand(466,-14,157,80)
            hand(466,-14,157,44)
            out=hand(466,-14,256,44)
            air=centre(s)
            assert air[2]-start[2]>95 and min(out["finger_N"])>8
            go("wait_still",seconds=.25)
            go("move",points=[[464,-14,300]],speed_mm_s=35)
            hand(469,-12,257,45,ok=False)
            o=go("move",points=[[464,-14,286],[465,-5,286]],speed_mm_s=10)
            assert o.get("interrupted",{}).get("free"),o
            assert o["interrupted"]["waypoint"]==1
            assert o["now_N"]==0 and o["goal"][1]==-14.
            log=go("force_log",call=o["call"])
            assert log["F5"]==o["F5"] and log["interrupted"]==o["interrupted"]
            z=o["interrupted"]["interrupted_goal"][2]+1.35
            resume=go("move",points=[[464,-14,z],[469,-14,z],[469,-14,307]],speed_mm_s=9)
            assert resume["ink_ms"]>400 and resume["peak_N"]<1.60
            go("move",points=[[383,-70,355]],speed_mm_s=42)
            hand(466,-14,159,44)
            hand(466,-14,159,80)
            hand(561,-14,159,80)
            original=sha_array(s.sim.current)
            last=go("done")
            assert s.ended and not s.halt and last["finger_N"]==[0.,0.]
            assert sha_array(s.sim.current)==original
            assert np.linalg.norm(centre(s)-start)<3
        finally:
            k.close();pool.submit(t.close).result()
    state=read(f/"state.json")
    data,proof=replay_action(s.m,load(f/"trace.npz"),state)
    assert not state["collisions"] and min(data["pad_N"][-1])==0
    details=dict(source="engineering_fixture",method="Manually specified hand and pen paths, no model. Four invalid motions consumed no steps.",
                 initial_mm=start,raised_mm=air,returned_mm=centre(s),lift_mm=air[2]-start[2],midair_pad_N=out["finger_N"],
                 trigger=o["interrupted"],log_recall=True,explicit_recontact_ms=resume["ink_ms"],done_preserves_command=True,
                 replay=proof)
    dump(OUT/"checks/fixture.json",details)
    print("Fixture passed",proof["live_arrays"],"arrays",flush=True)

def misses():
    result=[]
    for case in CASES:
        s=Station(case)
        before=centre(s)
        # An empty grasp must not pull the body upwards with the gripper.
        s.position(557,21,176,45,70)
        s.position(557,21,266,45,70)
        s.wait(.4)
        delta=centre(s)-before
        assert np.linalg.norm(delta)<1 and not s.sim.a["pad_N"][:s.sim.i].any() and not s.halt
        result.append(dict(scene=case,object_displacement_mm=delta,hand_lift_mm=90.))
    dump(OUT/"checks/empty_grip.json",dict(source="engineering_fixture",tests=result))
    print("Three empty grasps left the apple on its stand.")

if __name__=="__main__":preflight();misses()
