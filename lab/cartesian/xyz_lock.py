"""Freeze the intervention and fixed protocol once. Subsequent invocations compare digests."""
from datetime import datetime,timezone
from pathlib import Path
from xyz_spec import CACHE,OUT,CASES,MODEL,prompt,read,dump,digest,ROOT
import hashlib

def lock():
    folder=Path(__file__).resolve().parent
    sources=[folder/n for n in ("PROTOCOL.md","xyz_spec.py","xyz_station.py","xyz_agent.py","xyz_images.py","run.ps1")]
    sources+=[ROOT/n for n in ("lab/dual/physics.py","lab/rua/experiment.py","pilot/zero/astra.py")]
    record=dict(model_requested=MODEL,case_order=list(CASES),
                source_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in sources},
                text_sha256={n:hashlib.sha256(prompt(n).encode("utf8")).hexdigest() for n in CASES})
    path=OUT/"checks/contract.json"
    if path.exists():
        data=read(path)
        assert data["contract"]==record
        print("Matches the saved pre-run contract dated",data["utc"])
    else:
        assert not list(CACHE.glob("xyz_*_*")),"Cannot create a pre-run record after experiments have begun"
        path.parent.mkdir(parents=True,exist_ok=True)
        dump(path,dict(utc=datetime.now(timezone.utc).isoformat(),contract=record))
        print("Saved pre-run contract",digest(path))

if __name__=="__main__":
    if not __debug__:raise SystemExit("Checks require Python without -O")
    lock()
