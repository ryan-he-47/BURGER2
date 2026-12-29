"""Local record of the exact apparatus and prompt text before trial one."""
from datetime import datetime,timezone
import hashlib
from apple_spec import OUT,ROOT,HERE,CACHE,MODEL,CASES,prompt,read,dump,digest

def validate(create=False):
    f=OUT/"checks/contract.json"
    files=[HERE/k for k in ["PROTOCOL.md","apple_agent.py","apple_station.py","apple_spec.py","apple_view.py","run.ps1"]]
    files+=[ROOT/k for k in ["lab/dual/physics.py","lab/dual/rig.py","lab/cartesian/xyz_station.py",
            "lab/scale/station.py","pilot/zero/astra.py"]]
    spec=dict(model_requested=MODEL,cases=CASES,
            source_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files},
            prompts={n:hashlib.sha256(prompt(n).encode("utf8")).hexdigest() for n in CASES})
    if create and not f.exists():
        assert not list(CACHE.glob("live_*"))
        dump(f,dict(utc=datetime.now(timezone.utc).isoformat(),contract=spec))
    if read(f)["contract"]!=spec:raise RuntimeError("Experimental configuration changed")
    print("Apple protocol verified",read(f)["utc"],flush=True)
if __name__=="__main__":validate(True)
