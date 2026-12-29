"""Audit each planned row, including rejects, before exporting any demonstrations."""
from trial import *
from verify import read_arrays
from source import REV,SHA,LINK
import json

OUTD=OUT/"dataset"
NAMES={"heart":"heart","star":"star","generated-fish":"fish"}

def grade(info,checks,require_exact=True):
    m=info["metrics"]
    control=[
       ("replay",not require_exact or (checks["peak_error"]<=2e-7 and checks["same_goals"])),
       ("aux_contact",not m["unwanted_contact"] and checks["no_contacts"]),
       ("torque_limit",not info["clipped"]),
       ("joint_limit",checks["margin_rad"]>=0),
       ("speed",max(m["command_speed_ratio"],m["speed_ratio"])<=1.0),
       ("place",m["pass_place"] and checks["sustained_all"])]
    if info["inserted"]:
        control.extend([("hold",m["hold_fraction"]>=.99),("support",m["object_env_steps"]==0),
           ("slip",m["slip_mm"]<=4),("height",m["min_height"]>=.14)])
    if info["mode"]=="draw":
        measure=[("force",m["force_peak"]<=1.),("coverage",m["coverage"] is not None and m["coverage"]>=.95),
            ("extra",m["excess"] is not None and m["excess"]<=.05),("continuity",m["draw_contact"]>=.95),
            ("stray_ink",m["travel_marks"]==0)]
    else:measure=[("unexpected_ink",m["mark_steps"]==0)]
    return [k for k,v in control+measure if not v],all(v for k,v in measure)

def align(a,d,cut):
    """No original action lost and no dynamics reset at the two boundaries."""
    ids=a["source_index"]
    assert len(d["qpos"])==SUB*len(ids)
    i=np.flatnonzero(ids==-1)
    if len(i)==0:return None
    j=SUB*cut
    mask=np.repeat(ids==-1,SUB)
    r=d["r"].transpose(0,2,1)
    grasp=(r@(d["grip"]-d["p"])[:,:,None])[:,:,0]
    slip=np.linalg.norm(grasp-grasp[j],axis=1)*1000
    safe=(d["pad"]>.002).all(1)
    # A tick with its last 20 ms unsupported would trigger the new online stop.
    gap=(~safe[mask]).reshape(-1,SUB)[:,-10:].all(1)
    trigger=gap | (slip[mask].reshape(-1,SUB)[:,-1]>4.) | (d["p"][mask,2].reshape(-1,SUB)[:,-1]<.14)
    trigger|=d["n"][mask].reshape(-1,SUB).max(1)>1.
    return int(np.flatnonzero(trigger)[0]+1) if trigger.any() else None

def release(a,d,cut):
    ids=a["source_index"]
    start=np.flatnonzero(ids==cut)[0]*SUB
    held=(d["pad"]>.002).all(1)
    off=np.flatnonzero(~held[start:])
    release_ticks=np.flatnonzero((ids>=cut)&(a["action"][:,6]<0))
    if not len(off) or not len(release_ticks):return {}
    pos=start+off[0]
    return dict(start=int(start),contact_lost_s=float(off[0]*DT),
        contact_lost_index=int(ids[pos//SUB]),open_index=int(ids[release_ticks[0]]),
        early_s=float((release_ticks[0]*SUB-pos)*DT),
        at_mm=(d["p"][pos]*1e3).round(2).tolist())

def summarize(folder):
    r=load(folder/"entry.json")
    j,cat,mode,cut=r["source_demo"],r["category"],r["mode"],r["cut"]
    checks=load(folder/"replay.json")
    a=read_arrays(folder/"actions.npz")
    d=read_arrays(folder/"actual.npz")
    idx=a["source_index"]
    native=raw(j)
    np.testing.assert_array_equal(a["action"][idx>=0],native[1])
    np.testing.assert_array_equal(idx[idx>=0],np.arange(len(native[1])))
    np.testing.assert_array_equal(d["qpos"][0,:58],native[0][0,1:59])
    np.testing.assert_array_equal(d["qvel"][0,:51],native[0][0,59:])
    assert r["gripper_accumulator"]==[1.,-1.]
    assert (idx==-2).sum()==20 and (idx[-20:]==-2).all()
    assert bool(a["inside"][-21])==r["success"] and bool(a["inside"][-20:].all())==checks["sustained_all"]
    side=r["params"].get("side",1)
    src,strokes=trajectory(cat,r["params"]["width"],r["params"]["center"],side)
    assert src["key_id"]==r["source_id"]
    actual=metrics(r,a,d,strokes)
    assert actual==r["metrics"]
    fail,art=grade(r,checks)
    stop=align(a,d,cut)
    if stop is not None and not fail:raise AssertionError((j,cat,mode,"guarded"))
    mark=d["n"]>=MIN_F
    if mark.any():
        xy=d["touch"][mark,:2]
        ext=(np.ptp(xy,axis=0)*1000).tolist()
        offset=(np.max(xy,axis=0)+np.min(xy,axis=0))*500
        z_um=float(np.max(abs(d["touch"][mark,2]-side*PAD))*1e6)
        assert np.isfinite(xy).all() and np.isfinite(z_um)
        assert (np.abs(xy)<[.040,.022]).all()
    else:
        ext=offset=z_um=None
    item=dict(status="completed",passed=not fail,fail=fail,simulation=folder.relative_to(OUT).as_posix(),
        ink_ok=art,goals=[r["success"],checks["sustained_all"]],guard_tick=stop,
        replay_max=checks["peak_error"],params=r["params"],station=r["station"],contact_z_um=z_um,
        measured_mm=ext,center_mm=None if offset is None else offset.tolist(),
        metrics=actual,inserted=r["inserted"],cut=cut,source_frames=r["source_frames"],
        release=release(a,d,cut),prefix_sha256=hashlib.sha256(d["qpos"][:cut*SUB].tobytes()).hexdigest(),
        state0_sha256=hashlib.sha256(d["qpos"][0].tobytes()).hexdigest())
    return item

def main_rows():
    plan=load(EXP/"plan.json")
    assert plan["protocol_sha256"]==fingerprint(Path(__file__).with_name("PROTOCOL.md"))
    src=load(OUT/"source_verified.json")
    assert src["sha256"]==SHA and src["demos"]==IDS
    rows=[]
    for j in IDS:
        p=plan["records"][str(j)]
        frames=raw(j)[1]
        for cat in ["heart","star"]+(["generated-fish"] if j in [2,6,7] else []):
            results=load(EXP/cat/f"result_{j}.json")
            assert list(results["outcomes"])==list(EXPERIMENTS[cat])
            for mode,record in results["outcomes"].items():
                item=dict(demo=j,category=cat,mode=mode,split=p["split"],source=p["source_success"],
                          source_frames=len(frames),status=record["status"])
                folder=paths(cat,j,mode)
                if record["status"]!="completed":
                    item.update(passed=False,fail=[record["why"] if p["source_success"] else "native_replay_failed"],
                                why=record["why"])
                else:
                    for k,f in [("entry","entry.json"),("action","actions.npz"),("actual","actual.npz")]:
                        assert fingerprint(folder/f)==record[k+"_sha256"]
                    item.update(summarize(folder))
                    assert Settings(**item["params"])==Settings(**p["params"]) and item["station"]==p["station"]
                rows.append(item)
        assert len(set(r["prefix_sha256"] for r in rows if r["demo"]==j and "prefix_sha256" in r))<=1
    assert len(rows)==78
    return rows

def extra_rows():
    rows=[]
    for branch in ("recovery","handoff"):
        for f in sorted((OUT/branch).glob("*/*/outcome.json")):
            o=load(f)
            j,mode=f.parent.name.split("_")
            item=dict(branch=branch,demo=int(j),category="heart",mode=mode,variant=f.parents[1].name)
            if o["status"]=="completed":
                item.update(summarize(f.parent))
            else:item.update(o,passed=False,fail=["aborted"])
            rows.append(item)
    return rows

def table(rows):
    result=[]
    for cat in EXPERIMENTS:
        for split in ("dev","held"):
            for mode in EXPERIMENTS[cat]:
                group=[x for x in rows if x["category"]==cat and x["split"]==split and x["mode"]==mode]
                completed=[x for x in group if x["status"]=="completed"]
                z=dict(category=cat,split=split,mode=mode,denominator=len(group),source_ok=sum(x["source"] for x in group),
                   completed=len(completed),ink_check=sum(x["ink_ok"] for x in completed),
                   basket=sum(all(x["goals"]) for x in completed),passed=sum(x["passed"] for x in completed))
                result.append(z)
                print(cat,split,mode,z["passed"],"/",len(group),
                      "fail",[(x["demo"],x["fail"]) for x in group if not x["passed"]],flush=True)
    return result

def main():
    rows=main_rows()
    extra=extra_rows()
    summary=table(rows)
    passed=[x for x in rows if x["mode"]=="draw" and x["passed"]]
    checked=[x for x in rows+extra if x["status"]=="completed"]
    facts=dict(rows=len(rows),extra=len(extra),replayed=len(checked),max_diff=max(x["replay_max"] for x in checked),
               exported=len(passed),source_actions=sum(x["source_frames"] for x in passed),
               inserted=sum(x["inserted"] for x in passed),
               same_prefix=True,protocol=fingerprint(Path(__file__).with_name("PROTOCOL.md")))
    print("extra",[(x["demo"],x["variant"],x["mode"],x["fail"]) for x in extra],flush=True)
    print(facts,flush=True)
    dump(OUT/"audit.json",dict(totals=facts,summary=summary,core=rows,extra=extra))

if __name__=="__main__":main()
