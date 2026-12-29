"""Local negative controls and forced interrupts. Does not create a Codex client."""
from pathlib import Path
import tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from xyz_spec import CACHE,OUT,CASES,CORE,CUES,TRIP_N,prompt,dump,read,digest
from xyz_station import CartStation,Rejected,force_log,BIN
from xyz_agent import Trial,toolkit,SerialToolExecutor
from xyz_audit import evaluate
from quality import sha_array
from rig import SUB

def suite():
    folder=CACHE/"fixture"
    folder.mkdir(parents=True,exist_ok=True)
    for name in CASES:
        prompt_text=prompt(name).lower()
        assert not any(s in prompt_text for s in ["u / 33","[u,v]","uv_mm","33 mm","radius of the bottle",
                     "282.","283.","284.","194°","470,0", "surface normal", "chart centre"])
    assert prompt("cue_01")==prompt("cue_02")
    fake=np.zeros(BIN*7+19)
    fake[BIN*2+10]=1.69
    fake[-1]=.9
    log=force_log(fake)
    assert log["bins"]==8 and log["offset"]==2 and log["N"][0]==[.017,1.69] and log["N"][-1]==[.047,.9]
    with ThreadPoolExecutor(max_workers=1) as pool:
        t=pool.submit(Trial,"eight",folder).result()
        s=t.s
        k=toolkit(t,pool)
        def go(name,success=True,**kw):
            before=len(t.calls)
            ans=k.execute_tool(name,kw)
            assert len(t.calls)==before+1 and bool(ans.success)==success,(name,kw,ans.error)
            return t.calls[-1]["obs"]
        try:
            go("observe")
            go("pick_up")
            assert s.halt is None
            bad0=(s.sim.i,sha_array(s.sim.d.qpos),sha_array(s.sim.d.qvel),s.used)
            for path in ([[450,0,330,39,39]],[[450,0,0]],[[475,0,315,1]],[[450,0,355],[451,0,211]]):
                go("move",False,points=path,speed_mm_s=1)
                assert bad0==(s.sim.i,sha_array(s.sim.d.qpos),sha_array(s.sim.d.qvel),s.used)
            go("move",points=[[470,0,310]],speed_mm_s=35)
            go("turn",False,roll_deg=40.)
            # Deliberately command a descent far beyond first touch, followed by two unwanted edges.
            obs=go("move",points=[[470,0,275],[480,0,274],[480,0,340]],speed_mm_s=6)
            trip=obs["interrupted"]
            assert trip["waypoint"]==1 and trip["free"] and trip["fraction"]<1
            assert trip["tip_at_trip"][0]<471 and s.goal[0]<471
            assert np.any(np.array(s.steps)<SUB) and s.phases[-1]=="safety_settle"
            prefix=sha_array(s.sim.a["fn"][:s.sim.i])
            n=s.sim.i
            recall=go("force_log",call=obs["call"])
            assert recall["F5"]==obs["F5"] and recall["interrupted"]==trip and s.sim.i==n
            # The test driver, not the interlock, issues the following new plan.
            z=trip["interrupted_goal"][2]+1.3
            resumed=go("move",points=[[470,0,z],[479,0,z],[479,0,326]],speed_mm_s=10)
            assert .15<resumed["peak_N"]<TRIP_N and resumed["ink_ms"]>500 and not resumed.get("interrupted")
            assert prefix==sha_array(s.sim.a["fn"][:n])
            go("turn",roll_deg=60.)
            go("move",points=[[464.,8.,330.,4.,-8.],[465.,10.,326.,-3.,5.]],speed_mm_s=12.)
            go("finish")
            assert s.ended and not s.halt
        finally:
            k.close()
            pool.submit(t.close).result()
    entry=evaluate(folder,save=False)
    assert entry["source"]=="offline_fixture"
    assert entry["metrics"]["nearby_contacts"]==1 and entry["metrics"]["release_ok"]
    assert entry["metrics"]["rejections"]==5
    speeds=[]
    for speed in [2,12,25,45]:
        station=CartStation()
        station.pick();station.move([[470,0,305]],40)
        e=station.move([[470,0,270],[480,0,270]],speed)
        assert e["free"] and e["waypoint"]==1 and e["peak_N"]>=e["first_over_N"]>TRIP_N
        assert station.halt is None and station.goal[0]<471.
        speeds.append(dict(speed_mm_s=speed,trip_N=e["first_over_N"],peak_N=e["peak_N"],clear=e["free"]))
    report=dict(source="offline_fixture",label="Known test inputs, excluded from model results",
                proof=entry["replay"],trigger=entry["trips"][0],speed_tests=speeds,
                rejected_unchanged=5,synthetic_force_bin_test=log,recalled=True,output_hz=5,
                guard_hz=500,partial_ticks=int((np.array(s.steps)<SUB).sum()),
                recovery_contact_ms=resumed["ink_ms"],recovery_peak_N=resumed["peak_N"],
                input_schema_sha256=digest(folder/"schema.json"))
    dump(OUT/"checks/safety.json",report)
    print("Verified sensor log, guards, stop, lift, recontact, return, short-tick replay and invalid calls.")
if __name__=="__main__":suite()
