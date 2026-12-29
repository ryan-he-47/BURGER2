"""Pinned original demonstration. No executable code, authentication or repo-wide download."""
from pathlib import Path
import time,hashlib,json,os

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"tmp/insert"
OUT=ROOT/"output/scale/insert"
BASE=ROOT/"tmp/id"
TASK="pick_up_the_cream_cheese_and_place_it_in_the_basket"
ASSET="cream_cheese_1"
DEMO=DIR/(TASK+"_demo.hdf5")
REV="f13aa24a3da8c43c7225569f28c562979fa0e35a"
LINK="https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/"+REV+"/libero_object/"+DEMO.name
SHA="7ae50ed3a64bab8418fd6c8e346ba1c39da0fdaa62916a87b9d20f3745b45406"
BYTES=718919781

def fingerprint(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for blob in iter(lambda:f.read(1024*1024),b""):
            h.update(blob)
    return h.hexdigest()

def dump(f,x):
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix(f.suffix+".tmp")
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    tmp.replace(f)

def load(f):
    return json.loads(f.read_text(encoding="utf8"))

def fetch():
    import requests
    DIR.mkdir(exist_ok=True,parents=True)
    if DEMO.exists():
        assert fingerprint(DEMO)==SHA
        print("verified existing",DEMO.name)
        return
    tmp=DEMO.with_suffix(".hdf5.part")
    for i in range(5):
        n=tmp.stat().st_size if tmp.exists() else 0
        if n==BYTES:
            break
        try:
            with requests.get(LINK,headers={"Range":f"bytes={n}-"} if n else {},stream=True,timeout=(12,50)) as res:
                res.raise_for_status()
                if res.status_code==206:
                    assert res.headers["Content-Range"].startswith(f"bytes {n}-")
                else:
                    assert res.status_code==200
                print(res.status_code,res.headers.get("Content-Length"),"resume",n,flush=True)
                with tmp.open("ab" if res.status_code==206 else "wb") as buf:
                    for chunk in res.iter_content(1024*1024):
                        if buf.tell()+len(chunk)>BYTES:
                            raise ValueError("Unexpected file size")
                        buf.write(chunk)
                        if buf.tell()%(64*2**20)==0:
                            print(buf.tell()//2**20,"MiB",flush=True)
        except requests.RequestException as e:
            print(type(e).__name__,getattr(e.response,"status_code",None),flush=True)
            if i==0 and not tmp.exists():
                raise RuntimeError("Public data connection failed") from None
            time.sleep(2)
    assert tmp.stat().st_size==BYTES and fingerprint(tmp)==SHA
    tmp.replace(DEMO)
    print("Verified",DEMO.name,flush=True)

if __name__=="__main__":
    fetch()
