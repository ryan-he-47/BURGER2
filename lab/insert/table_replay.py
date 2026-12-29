"""Run all 502 float32 commands read back from Parquet without IK, a reference stroke or phase input."""
from verify import *
from audit import grade,align
from pathlib import Path
UP=OUT/"upright_slow"

def replay_columns():
    meta=load(UP/"parquet.json")
    src=read_arrays(DIR/"table925_readback.npz")
    assert fingerprint(UP/"episode_925.parquet")==str(src["table_sha256"])==meta["parquet_sha256"]
    values=src["commands"]
    assert values.dtype==np.float32 and values.shape==(502,14)
    assert hashlib.sha256(values.tobytes()).hexdigest()==meta["float32_action_sha256"]
    states,act=raw(14)
    fixture=Fixture()
    env=environment()
    try:
        m=attach(env,fixture)
        ik=IK(m)
        park=ik.solve(PARK,PARK_Z,BASE_Q)
        begin(env,expand(states[0],park))
        plant=Plant(env,fixture)
        try:
            inside=[]
            for x in values.astype(np.float64):
                plant.tick(x[:7],x[7:])
                inside.append(bool(env.check_success()))
            for _ in range(20):
                plant.tick(np.r_[np.zeros(6),-1.],plant.last)
                inside.append(bool(env.check_success()))
            physical=stacked(plant.data)
            lo,hi=m.jnt_range[-8:-1].T
            q=physical["qpos"][:,J]
            checks=dict(margin_rad=float(np.minimum(q-lo,hi-q).min()),no_contacts=not bool(plant.errors),
                sustained_all=all(inside[-20:]))
        finally:plant.close()
    finally:env.close()
    # Everything below is measurement. No state after initialization has been set.
    folder=UP/"14_draw"
    data=read_arrays(folder/"actual.npz")
    r=load(folder/"entry.json")
    a=read_arrays(folder/"actions.npz")
    ref=read_arrays(folder/"reference.npz")
    strokes=np.split(ref["points"],ref["offsets"][1:-1])
    n=len(values)
    idx=a["source_index"][:n]
    np.testing.assert_array_equal(values[idx>=0,:7],act.astype(np.float32))
    a["action"][:n]=values[:,:7]
    a["target"][:n]=values[:,7:]
    a["target"][n:]=values[-1,7:]
    r.update(success=inside[n-1],settled=inside[-1],clipped=int(physical["clipped"].sum()))
    r["metrics"]=metrics(r,a,physical,strokes)
    # Reproducing exact float64 states is a separate criterion from precision transfer.
    fail,ink=grade(r,checks,require_exact=False)
    dq=(physical["qpos"]-data["qpos"])
    drift=np.linalg.norm((physical["p"]-data["p"]),axis=1)*1e3
    drawing=np.repeat(idx==-1,SUB)
    result=dict(table_sha256=meta["parquet_sha256"],frames=n,matched_source=157,physically_passed=not fail,fail=fail,
         metrics=r["metrics"],checks=checks,source_goal=r["success"],immediate_goal=r["success"],
         max_qpos_abs=float(abs(dq).max()),peak_object_mm=float(drift.max()),
         peak_object_during_insert_mm=float(drift[:len(drawing)][drawing].max()),
         last_object_mm=float(drift[-1]),guard_tick=align(a,physical,r["cut"]),exact_float64=False)
    result.pop("source_goal")
    result["exact_float64"]=bool(np.array_equal(dq,np.zeros_like(dq)))
    dump(UP/"parquet_replay.json",result)
    np.savez_compressed(UP/"parquet_actual.npz",inside=inside,**physical)
    print(result,flush=True)
if __name__=="__main__":replay_columns()
