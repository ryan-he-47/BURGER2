"""Sequentially regenerate the camera evidence and the comparison panel."""
import subprocess,sys
from station import OUT
from pathlib import Path
def run(script,*args):
    rc=subprocess.call([sys.executable,"-B","-u",str(Path(__file__).with_name(script+".py")),*args])
    print(script,rc,flush=True)
    return rc
if __name__=="__main__":
    s=run("camdiff")
    p=run("photos")
    if not p:
        p=run("showcase")
    a=run("observe","sample")
    b=run("station_check")
    raise SystemExit(a or b or p or s)
