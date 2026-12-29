"""Inspect the original release locally, retaining source frame indices in the raw action stream."""
from native_env import *
def inspect():
    assert DEMO.stat().st_size>100 and fingerprint(DEMO)==SHA
    with h5py.File(DEMO,"r") as f:
        data=f["data"]
        print("n",len(data),list(data.attrs))
        for k,v in data.attrs.items():
            if k in ("env_args","env_info","problem_info","env"):
                print("file",k,str(v)[:560])
        d=data["demo_0"]
        print("demo",list(d.attrs))
        print("records",[(k,getattr(v,"shape",None)) for k,v in d.items()])
        for k,v in d.attrs.items():
            print("demo",k,str(v)[:93])
        print("obs",list(d["obs"]))
        for k in ["states","actions"]:
            print(k,np.round(d[k][0][:20],4))
        if "init_state" in d.attrs:
            print("delta",np.max(abs(d["states"][0]-d.attrs["init_state"])))
        src=[]
        for name in sorted(data,key=lambda s:int(s.split("_")[-1])):
            item=data[name]
            act=item["actions"][:]
            ids=np.flatnonzero(act[:,-1]>0)
            ii=item["states"][0]
            ds=np.load(BASE/"inits"/(TASK+".npy"))
            d=np.max(abs(ds-ii),axis=1)
            src.append((name,len(act),int(ids[0]),int(ids[-1]),int(d.argmin()),round(float(d.min()),7)))
        print("examples",src[:5])
        print("match",sum(r[5]<1.e-5 for r in src))
if __name__=="__main__":
    inspect()
