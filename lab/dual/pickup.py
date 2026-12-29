"""Canonicalize only physically identical pickup history, before the first pen move."""
import numpy as np
from view import load
from quality import sha_array
from rig import SUB, DEFAULTS, OUT


def pickup_key(entry):
    """Never merge histories for two physically different reaches on the same object."""
    asset = entry["asset"]
    x = entry["cfg"]["grip_x"]
    return asset if x == DEFAULTS[asset].grip_x else f"{asset}@{x!r}"


class CommonPickup:
    """Reuse one real render per common prefix and retain unmodified raw observations."""
    def __init__(self, root=OUT):
        self.root = root
        self.shared = {}
        self.log = []

    def apply(self, entry, arrays, calibration, dynamics=None):
        plan = load(entry, "plan", self.root)
        # Final pre-write joint target commands the initial pen movement. Exclude it.
        stop = int(np.flatnonzero(plan["stage"] == "write")[0])-1
        if stop <= 0:
            raise ValueError("missing pickup")
        a = dynamics if dynamics is not None else load(entry, "dynamics", self.root)
        if a["mark"][:stop*SUB].any():
            raise ValueError("ink before pickup")
        stamp = {k:sha_array(a[k][:stop*SUB]) for k in ("qpos","qvel","ctrl","mark","fn","pad_N")}
        stamp.update({k:sha_array(arrays[k][:stop]) for k in ("state","action")})
        for cam in ("front", "wrist"):
            for suffix in ("_K","_T_WC"):
                name = cam+suffix
                stamp[name] = sha_array(calibration[name][:stop])
        key = pickup_key(entry)
        if key not in self.shared:
            self.shared[key] = (entry["id"],stamp,{k:arrays[k][:stop].copy() for k in ("front","wrist")})
        ref_id, baseline, canonical = self.shared[key]
        if stamp != baseline:
            raise ValueError(f"physics or optics changed: {entry['id']} {[k for k in stamp if stamp[k]!=baseline[k]]}")
        report = dict(id=entry["id"], reference=ref_id, prefix_frames=stop)
        for k in canonical:
            block = arrays[k][:stop]
            delta = np.abs(block.astype(np.int16)-canonical[k])
            report[k] = dict(max_levels=int(delta.max()), changed_channels=int(np.count_nonzero(delta)),
                             channel_count=delta.size, raw_sha256=sha_array(block),
                             emitted_sha256=sha_array(canonical[k]))
            if delta.max()>1:
                raise ValueError(f"render drift >1 colour level: {entry['id']} {k} {delta.max()}")
            block[:] = canonical[k]
        self.log.append(report)
