"""Independent rollouts using archived 20 Hz OSC + q commands and source checks."""
from insert import *

def read_arrays(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def source_check():
    assert DEMO.is_file() and fingerprint(DEMO)==SHA
    verified=[]
    with h5py.File(DEMO,"r") as f:
        for j in range(12):
            pack=read_arrays(OUT/f"raw/demo_{j}.npz")
            demo=f[f"data/demo_{j}"]
            np.testing.assert_array_equal(demo["states"][0],demo.attrs["init_state"])
            for key,arr in pack.items():
                np.testing.assert_array_equal(arr,demo[key][:])
            raw(j)
            verified.append(j)
    dump(OUT/"source_verified.json",dict(demos=verified,sha256=SHA))
    print("all source arrays match",verified)

def check_one(env,folder):
    info=load(folder/"entry.json")
    act=read_arrays(folder/"actions.npz")
    j,mode=info["source_demo"],info["mode"]
    data=read_arrays(folder/"actual.npz")
    s=Fixture(**info["station"])
    c=Settings(**info["params"])
    t=info["cut"]
    src=raw(j)[1]
    idx=act["source_index"]
    n=info["inserted"]
    np.testing.assert_array_equal(idx,np.r_[np.arange(t),np.full(n,-1),np.arange(t,len(src)),np.full(c.finish,-2)])
    np.testing.assert_array_equal(act["action"][idx>=0],src)
    np.testing.assert_array_equal(act["action"][idx==-1,6],1.)
    assert np.isfinite(act["target"]).all() and len(data["ctrl"])==len(idx)*SUB
    i,a,d,strokes=play(env,j,mode,info["category"],s,c,t,commands=act)
    assert i["success"]==info["success"] and i["settled"]==info["settled"]
    np.testing.assert_array_equal(a["inside"],act["inside"])
    error={}
    for k,x in data.items():
        y=d[k]
        if x.dtype.kind=="f":
            np.testing.assert_allclose(y,x,rtol=0,atol=2e-7,equal_nan=True,err_msg=k)
            error[k]=float(np.max(abs(y-x)[np.isfinite(x)],initial=0.))
        else:np.testing.assert_array_equal(y,x,err_msg=k)
    z=read_arrays(folder/"reference.npz")
    np.testing.assert_array_equal(np.concatenate(strokes),z["points"])
    np.testing.assert_array_equal(np.cumsum([0]+[len(x) for x in strokes]),z["offsets"])
    m=env.sim.model._model
    lo,hi=m.jnt_range[-8:-1].T
    q=d["qpos"][:,J]
    report=dict(same_goals=True,errors=error,source_actions=len(src),peak_error=max(error.values()),
                final_inside=bool(a["inside"][-1]),sustained_all=bool(a["inside"][idx==-2].all()),
                margin_rad=float(np.minimum(q-lo,hi-q).min()),no_contacts=bool(not d["bad"].any()))
    print(folder.parent.name,folder.name,report["peak_error"],report["sustained_all"],flush=True)
    dump(folder/"replay.json",report)

def replay(paths):
    env=environment()
    try:
        attach(env)
        for p in paths:
            check_one(env,p)
    finally:
        env.close()

if __name__=="__main__":
    args=sys.argv[1:]
    if "--source" in args:
        source_check()
        args.remove("--source")
    if args:
        folders=[]
        for f in args:
            path=OUT/f
            if (path/"entry.json").exists():
                folders.append(path)
            else:
                paths=sorted(i.parent for i in path.glob("*/entry.json"))
                assert paths,f
                folders.extend(paths)
        replay(folders)
