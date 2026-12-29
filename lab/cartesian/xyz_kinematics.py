"""Check joint targets against the submitted XYZ paths without simulating contacts."""
from pathlib import Path
import mujoco as mj
import numpy as np
from xyz_station import pose_from_joints
from xyz_audit import Band,Setup,Layout,build
from xyz_spec import OUT,dump
from verify import arrays,read,commanded_path

def run():
    data={}
    for case in read(OUT/"scores.json"):
        name=case["id"]
        folder=OUT/"evidence"/name
        e=read(folder/"entry.json");tr=arrays(folder/"trace.npz")
        cmd=commanded_path(read(folder/"calls.json"),tr)
        model=build(Setup(**e["cfg"]),Band(),Layout(**e["layout"]))
        scratch=mj.MjData(model)
        idx=np.flatnonzero(tr["stage"]=="move")
        if not len(idx):continue
        poses=np.stack([pose_from_joints(model,scratch,tr["action"][i,:7]) for i in idx])
        d=poses-tr["target_mm_deg"][idx]
        pos=np.linalg.norm(d[:,:3],axis=1)
        tilt=np.max(np.abs(d[:,3:]),axis=1)
        row=dict(nominal_ramps=len(idx),truncated_ramps=int((tr["executed_steps"][idx]<25).sum()),
                 max_component_error_from_calls_mm_or_deg=cmd,max_fk_position_error_mm=float(pos.max()),
                 p95_fk_position_error_mm=float(np.percentile(pos,95)),max_fk_tilt_component_error_deg=float(tilt.max()))
        data[name]=row
        print(name,len(idx),round(cmd,6),round(pos.max(),7),round(tilt.max(),6),flush=True)
    dump(OUT/"audit/command_path.json",dict(note="The requested piecewise linear paths are reconstructed from call arguments and recorded interpolation fractions. Forward kinematics uses the commanded joint target and zero spring compression. For an interrupted ramp this checks the intended target of that ramp, which may never be reached. These are command residuals, not physical tracking errors.",cases=data))
if __name__=="__main__":run()
