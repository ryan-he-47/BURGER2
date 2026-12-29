"""Read selected array blocks of the pinned public HDF5 when a full-file stream stalls."""
import io,urllib.request,os,time,hashlib
from source import *
import numpy as np
import h5py

class Remote(io.RawIOBase):
    chunk=256*1024
    def __init__(self):
        super().__init__()
        self.pos=0
        self.pages={}
        self.path=DIR/"pages"/REV
        self.path.mkdir(exist_ok=True,parents=True)
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(0 if whence==0 else self.pos if whence==1 else BYTES)+offset
        return self.pos
    def page(self,i):
        if i in self.pages:
            return self.pages[i]
        a=i*self.chunk
        b=min(BYTES,a+self.chunk)-1
        file=self.path/(str(i)+".page")
        if not file.exists():
            assert 0<=a<=b and len(self.pages)<100
            req=urllib.request.Request(LINK,headers={"Range":f"bytes={a}-{b}"})
            for turn in range(3):
                try:
                    with urllib.request.urlopen(req,timeout=22) as r:
                        assert r.status==206 and r.headers.get("Content-Range")==f"bytes {a}-{b}/{BYTES}"
                        value=r.read(self.chunk+1)
                        assert len(value)==b-a+1
                    file.write_bytes(value)
                    print("page",i,len(value),flush=True)
                    break
                except OSError as ex:
                    print("range",type(ex).__name__,flush=True)
                    if turn==2:raise
                    time.sleep(1)
        v=file.read_bytes()
        assert len(v)==b-a+1
        self.pages[i]=v
        return v
    def readinto(self,buf):
        n=len(buf)
        offset=0
        while offset<n and self.pos<BYTES:
            i,j=divmod(self.pos,self.chunk)
            part=self.page(i)[j:j+n-offset]
            buf[offset:offset+len(part)]=part
            offset+=len(part)
            self.pos+=len(part)
        return offset

def load_demos(n=6,start=0):
    full=DEMO.is_file()
    if full:
        assert fingerprint(DEMO)==SHA
    src=DEMO if full else Remote()
    with h5py.File(src,"r") as f:
        data=f["data"]
        print("demos",len(data),list(data.attrs),flush=True)
        for k in ["env","env_args","env_info","problem_info"]:
            if k in data.attrs:
                print(k,str(data.attrs[k])[:500],flush=True)
        for j in range(start,n):
            d=data[f"demo_{j}"]
            if j==0:
                print("demo",list(d),list(d.attrs),flush=True)
            states,actions=d["states"][:],d["actions"][:]
            assert states.shape==(len(actions),110) and actions.shape[1:]==(7,)
            first=states[0]
            if "init_state" in d.attrs:
                print("init diff",np.max(abs(first-d.attrs["init_state"])))
            done=d["dones"][:] if "dones" in d else np.empty(0)
            meta=dict(source=LINK,revision=REV,expected_sha256=SHA,full_file_verified=full,
               source_name=f"data/demo_{j}",states_sha256=hashlib.sha256(states.tobytes()).hexdigest(),
               actions_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),frames=len(actions))
            dest=OUT/"raw"
            dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/f"demo_{j}.npz",actions=actions,states=states,dones=done)
            dump(dest/f"demo_{j}.json",meta)
            print(j,states.shape,actions.shape,"closing",np.flatnonzero(actions[:,-1]>0)[[0,-1]],flush=True)

if __name__=="__main__":
    import sys
    load_demos(int(sys.argv[1]) if len(sys.argv)>1 else 6,int(sys.argv[2]) if len(sys.argv)>2 else 0)
