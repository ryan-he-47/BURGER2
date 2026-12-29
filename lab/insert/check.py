"""Standalone validator for the state-only export, needs only NumPy and Python 3.10+."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import json,sys

def check(base):
    summary=json.loads((base/"summary.json").read_text(encoding="utf8"))
    examples=[json.loads(s) for s in (base/"index.jsonl").read_text(encoding="utf8").splitlines()]
    count=0
    ids=set()
    groups={}
    for row in examples:
        name=row["id"]
        assert name not in ids
        ids.add(name)
        folder=base/"samples"/name
        assert row==json.loads((folder/"entry.json").read_text(encoding="utf8"))
        for key,p in row["files"].items():
            file=base/p
            assert file==folder/key and file.resolve().is_relative_to(base.resolve())
            assert sha256(file.read_bytes()).hexdigest()==row["checksums"][key]
        with np.load(folder/"policy.npz",allow_pickle=False) as x,np.load(folder/"truth.npz",allow_pickle=False) as y:
            assert set(x.files)=={"observation_state","action","timestamp","next_state"}
            n=row["frames"]
            assert x["action"].shape==(n,14) and x["observation_state"].shape==(n,17)
            assert all(np.isfinite(x[k]).all() for k in x.files)
            np.testing.assert_array_equal(x["next_state"][:-1],x["observation_state"][1:])
            np.testing.assert_allclose(x["timestamp"],np.arange(n)/20,atol=1.e-12,rtol=0)
            i=y["source_index"]
            k=row["cut"]
            m=row["inserted"]
            np.testing.assert_array_equal(i,np.r_[np.arange(k),np.full(m,-1),np.arange(k,row["source_frames"])])
            assert (i==-1).sum()==m and len(i)==n
            assert sha256(x["action"][i>=0,:7].tobytes()).hexdigest()==row["source_sha256"]
            assert y["normal_force_N"].shape==(n,25) and y["pad_force_N"].shape==(n,25,2)
            mark=np.flatnonzero(y["normal_force_N"].ravel()>=.035)
            np.testing.assert_array_equal(mark,y["ink_step"])
            assert y["ink_object_m"].shape==(len(mark),3) and np.isfinite(y["ink_object_m"]).all()
            assert len(mark)>0 and y["inside_after"][-1] and (i[mark//25]==-1).all()
            assert row["metrics"]["pass_place"] and row["replay_max"]<=2e-7
            assert row["instruction"]["slots"]["pattern"]==json.loads((folder/"art.json").read_text(encoding="utf8"))["category"]
            group=(row["split"],sha256(x["observation_state"][:k].tobytes()).hexdigest())
            assert groups.setdefault(row["source_demo"],group)==group
            count+=n
    assert sorted(groups)==summary["sources"] and len(examples)==summary["episodes"] and count==summary["frames"]
    print("Verified",len(examples),"episodes,",len(groups),"original trajectories,",count,"control ticks")
if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run this check without python -O")
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
