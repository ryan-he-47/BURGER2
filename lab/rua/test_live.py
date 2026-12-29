"""Deterministic checks of prefix execution, rejection, persistence, and the fixed-roll bound."""
import numpy as np
from experiment import DEST,read,dump
from band import trajectory
import station_live as live
from station_live import Station,Invalid,sha_array
from evaluate import fixed_roll

def run():
    checks={}
    s=Station("manual")
    s.pick()
    s.call_no=1
    s.paint([[[-56,0],[-20,12]]],-70)
    baseline=(s.sim.i,sha_array(s.sim.d.qpos),sha_array(s.sim.d.qvel),sha_array(np.array(s.actions)),
              s.used,len(s.parts),sha_array(s.ink()[0]))
    reasons=[]
    for path,roll in [([[[-20,0],[56,0]]],0),([[[0,0],[10,0]]],88),([[[0,0],[0,22]]],0),
                      ([[[1,0],[1,0]]],0),([[[0,0],[1,1]]]*13,0),
                      ([[[0,0],[1,1]]*201],0),([[[-12,0],[12,0]]*25]*2,0)]:
        try: s.paint(path,roll)
        except Invalid as exc: reasons.append(str(exc))
        else: raise AssertionError(f"invalid request executed at test {len(reasons)+1}")
        assert baseline==(s.sim.i,sha_array(s.sim.d.qpos),sha_array(s.sim.d.qvel),sha_array(np.array(s.actions)),
                          s.used,len(s.parts),sha_array(s.ink()[0]))
    checks.update(rejections_without_state_change=reasons)
    s.call_no=2
    s.paint([[[-20,12],[20,-12]]],0)
    assert sha_array(np.array(s.actions[:baseline[0]//live.SUB]))==baseline[3]
    s.finish()
    assert s.ended and not s.halt
    checks.update(preserved_prefix=True)
    long=fixed_roll([np.array([[-.056,0],[.056,0]])])
    short=fixed_roll([np.array([[-.004,0],[-.004,.004]])])
    assert np.isclose(long["best_static_length_fraction"],2*.033*np.radians(42)/.112)
    assert np.isclose(short["best_static_length_fraction"],1)
    checks["bound"]=True
    old=read(DEST.parent/"scale/same/episodes/band_120/entry.json")
    before=live.UV_LIM
    try:
        live.UV_LIM=(65.,29.) # legacy chart, only for the existing 120 mm regression case
        s=Station("assisted")
        _,_,paths=trajectory(s.p,"fish",120)
        s.pick()
        for pts in paths:s.paint([(pts*1000.).tolist()])
        s.finish()
        action=sha_array(np.array(s.actions))
        assert action==old["replay"]["action_sha256"]
        assert sha_array(s.sim.a["fn"][:s.sim.i])==old["replay"]["force_sha256"]
        assert sha_array(s.sim.a["qpos"][:s.sim.i])==old["replay"]["qpos_sha256"]
        checks.update(legacy_actions=len(s.actions),legacy_replay=old["replay"])
    finally: live.UV_LIM=before
    print(checks)
    dump(DEST/"audit/regression.json",checks)

if __name__=="__main__":run()
