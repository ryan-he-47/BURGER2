"""Optional audit of a local LeRobot conversion vs. original LIBERO. No image/state substitution."""
from source import *
import numpy as np
import sys

FILE=BASE/"dataset/data/chunk-000/file-237.parquet"
BRIDGE=DIR/"lerobot925.npz"

def read():
    import pyarrow.parquet as pq
    col=["action","episode_index","frame_index","timestamp","task_index"]
    ds=pq.read_table(FILE,columns=col)
    ok=np.asarray(ds["episode_index"])==925
    frames=np.asarray(ds["frame_index"])[ok]
    act=np.asarray(ds["action"].to_pylist(),dtype=np.float32)[ok]
    ts=np.asarray(ds["timestamp"])[ok]
    assert np.all(np.asarray(ds["task_index"])[ok]==22)
    np.testing.assert_array_equal(frames,np.arange(157))
    np.savez_compressed(BRIDGE,action=act,seconds=ts,frames=frames,sha256=fingerprint(FILE))
    print(act[0],act[-1],np.median(np.diff(ts)))

def compare():
    import h5py
    assert SHA==fingerprint(DEMO)
    src=np.load(BRIDGE)
    a=src["action"]
    rows=[]
    with h5py.File(DEMO,"r") as f:
        group=f["data"]
        args=json.loads(group.attrs["env_args"])
        for j in range(len(group)):
            orig=group[f"demo_{j}"]["actions"][:].astype(np.float32)
            # Longest exact monotone subsequence of complete 7D float32 actions.
            same=(a[:,None,:]==orig[None,:,:]).all(2)
            i=0
            idx=[]
            for x in same:
                loc=np.flatnonzero(x[i:])
                if not len(loc):break
                i+=int(loc[0])+1
                idx.append(i-1)
            rows.append(dict(demo=j,length=len(orig),ordered=len(idx),identical=int(same.any(1).sum()),first=idx[:3],
                          skipped=np.setdiff1d(np.arange(len(orig)),idx).tolist() if len(idx)==len(a) else None))
    rows.sort(key=lambda x:(-x["ordered"],-x["identical"],x["demo"]))
    print(rows[:2])
    info=dict(lerobot_episode=925,frames=len(a),sha256=str(src["sha256"]),hf_sha256=SHA,ordered_match=rows[0],
        unique=rows[0]["ordered"]==len(a)>rows[1]["ordered"],runner_up=rows[1],
        lerobot_dt=float(np.median(np.diff(src["seconds"]))),native_control_hz=args["env_kwargs"]["control_freq"])
    dump(OUT/"conversion.json",info)

if __name__=="__main__":{"read":read,"compare":compare}[sys.argv[1]]()
