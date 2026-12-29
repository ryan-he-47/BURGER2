"""Training examples, teacher-only timing/geometry, and contact truth in separate files."""
from audit import *
from sensors import FILES
from zipfile import ZipFile,ZIP_DEFLATED

ZH={"heart":"一颗爱心","star":"一颗五角星","generated-fish":"一条鱼"}
EN={"heart":"a heart","star":"a five-pointed star","generated-fish":"a fish"}

def instruction(item):
    cat=item["category"]
    s=item["params"]
    assert s["width"]==.0144 and abs(s["center"])==.024
    # End relative to the grasp is decidable at the moment of presentation.
    p=load(EXP/"plan.json")["records"][str(item["demo"])]
    assert p["grasp"][0]*s["center"]<0
    return dict(
        zh=f"夹起奶油奶酪，在包装宽面上远离夹爪的那一端画{ZH[cat]}，图案长边约 14 毫米。画完再把奶酪放进篮子。",
        en=f"Pick up the cream cheese. While holding it, draw {EN[cat]} about 14 mm across on the broad face, at the end farther from the gripper. Then put the pack in the basket.",
        slots=dict(object="cream_cheese_1",destination="basket_1_contain_region",pattern=NAMES[cat],
                   placement="broad_face_farther_end",longest_extent_mm=14.4),method="controlled bilingual template")

def sid(row):return f'{NAMES[row["category"]]}{row["demo"]:02}'

def write(item):
    j=item["demo"]
    folder=OUT/item["simulation"]
    entry=load(folder/"entry.json")
    a=read_arrays(folder/"actions.npz")
    d=read_arrays(folder/"actual.npz")
    ref=read_arrays(folder/"reference.npz")
    info=load(OUT/f"raw/demo_{j}.json")
    name=sid(item)
    sub=OUTD/"samples"/name
    sub.mkdir(parents=True,exist_ok=True)
    n=item["source_frames"]+item["inserted"]
    f=np.arange(n)
    steps=f*SUB
    idx=a["source_index"][:n]
    assert np.all(idx>=-1) and np.all(a["source_index"][n:]==-2)
    obs_cols=np.r_[0:9,58:66]
    q=d["qpos"][:,obs_cols]
    # 7D OSC_POSE with gripper + 7D absolute radian joint targets (no aux gripper).
    actions=np.c_[a["action"][:n],a["target"][:n]]
    assert actions.shape==(n,14)
    x=dict(observation_state=q[steps],action=actions,next_state=q[steps+SUB],timestamp=f*H)
    np.testing.assert_array_equal(x["next_state"][:-1],x["observation_state"][1:])
    np.testing.assert_array_equal(x["action"][idx>=0,:7],raw(j)[1])
    assert np.all([np.isfinite(v).all() for v in x.values()])
    np.savez_compressed(sub/"policy.npz",**x)
    # The 1s after release never enters these files. It is proof, not a target.
    mark=np.flatnonzero((d["n"]>=MIN_F) & (np.arange(len(d["n"]))<n*SUB))
    assert len(mark)==item["metrics"]["mark_steps"]
    np.savez_compressed(sub/"truth.npz",
         phase=a["phase"][:n],stroke=a["stroke"][:n],source_index=idx,inside_after=a["inside"][:n],
         object_pos_m=d["p"][steps],object_rot=d["r"][steps],tip_pos_m=d["tip"][steps],
         pad_force_N=d["pad"][:n*SUB].reshape(n,SUB,2),normal_force_N=d["n"][:n*SUB].reshape(n,SUB),
         ink_step=mark,ink_object_m=d["touch"][mark],reference_object_m=ref["points"],offsets=ref["offsets"])
    art,strokes=trajectory(item["category"],entry["params"]["width"],entry["params"]["center"])
    dump(sub/"art.json",art)
    meta=dict(id=name,source_demo=j,source_path=info["source_name"],source_sha256=info["actions_sha256"],
              source_revision=REV,source_file_sha256=SHA,split=item["split"],frames=n,
              source_frames=item["source_frames"],inserted=item["inserted"],cut=item["cut"],
              instruction=instruction(item),frame_rate=20,physics_rate=500,object_dims_mm=[81.216,42.672,17.872],
              layer="simulation teacher",art_id=entry["source_id"],origin=entry["source_kind"],
              center_local_m=[entry["params"]["center"],0.,PAD],station=entry["station"],
              raw_run=item["simulation"],replay_max=item["replay_max"],metrics=item["metrics"],
              files={k:f"samples/{name}/{k}" for k in ["policy.npz","truth.npz","art.json"]})
    hashes={k:fingerprint(OUTD/v) for k,v in meta["files"].items()}
    if name in FILES:
        assert FILES[name]==item["simulation"]
        z=load(OUTD/"rgb"/(name+".json"))
        assert z["frames"]==n
        meta.update(rgb=f"rgb/{name}.npz",calibration=f"rgb/{name}_cameras.npz",rgb_meta=f"rgb/{name}.json")
        assert z["sha256"]==fingerprint(OUTD/meta["rgb"])
        hashes["rgb"]=z["sha256"]
    meta["checksums"]=hashes
    dump(sub/"entry.json",meta)
    return meta

def build():
    report=load(OUT/"audit.json")
    members=[x for x in report["core"] if x["mode"]=="draw" and x["passed"]]
    records=[write(x) for x in members]
    ids=[x["id"] for x in records]
    assert len(set(ids))==len(records)
    for group in ("source_demo",):
        dev={r[group] for r in records if r["split"]=="dev"}
        held={r[group] for r in records if r["split"]=="held"}
        assert not (dev&held)
    (OUTD/"index.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in records),encoding="utf8")
    summary=dict(sources=sorted(dev|held),dev=sorted(dev),held=sorted(held),
           episodes=len(records),frames=sum(x["frames"] for x in records),
           source=sum(x["source_frames"] for x in records),inserted=sum(x["inserted"] for x in records),
           rgb_ids=[r["id"] for r in records if "rgb" in r],rgb_steps=sum(r["frames"] for r in records if "rgb" in r),
           rgb_views=3,dimensions=dict(observation_state=17,action=14),
           raw_actions="unchanged OSC_POSE 7D in source order",origin=LINK,source_sha256=SHA)
    dump(OUTD/"summary.json",summary)
    print(summary,flush=True)
    return records

def bundle(records):
    doc=Path(__file__).with_name("DATA.md")
    if not doc.is_file():raise FileNotFoundError(doc)
    (OUTD/"README.md").write_text(doc.read_text(encoding="utf8"),encoding="utf8")
    (OUTD/"check.py").write_bytes(Path(__file__).with_name("check.py").read_bytes())
    from check import check
    check(OUTD)
    # Compact, explicitly state-only pack. No physical assets or source HDF5.
    with ZipFile(OUT/"state_examples.zip","w",compression=ZIP_DEFLATED,compresslevel=4) as z:
        for f in ("README.md","summary.json","index.jsonl","check.py"):
            z.write(OUTD/f,f)
        for rec in records:
            for f in ["policy.npz","truth.npz","art.json","entry.json"]:
                f=Path("samples")/rec["id"]/f
                z.write(OUTD/f,f.as_posix())
    with ZipFile(OUT/"state_examples.zip") as z:
        assert z.testzip() is None and len(z.infolist())==4+4*len(records)

if __name__=="__main__":
    records=build()
    if "--zip" in sys.argv:bundle(records)
