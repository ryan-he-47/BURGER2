"""Record one Quick, Draw! sketch on fixed targets using the simulated Panda."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from paths import (DRAW, TRAVEL, R, SPAN, ROOT, DT, SUB, TOP, TIP_R, SHAPES,
                   normalize, program)
from robot import F_MARK, F_STAR, ik, rollout

DATA = ROOT.parents[1] / "cose" / "datasets" / "quickdraw_345_raw_1000"


def source(folder, category, key_id):
    """Read a single category in the local raw subset. Never write to the dataset."""
    entries = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["files"]
    if category not in entries:
        raise ValueError(f"Unknown Quick, Draw! category: {category!r}")
    entry = entries[category]
    path = folder / entry["file"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"File differs from the dataset manifest: {path.name}")
    for line in raw.splitlines():
        item = json.loads(line)
        if key_id is not None and str(item["key_id"]) != key_id:
            continue
        if item["word"] != category:
            raise ValueError(f"Unexpected word {item['word']!r} in {path.name}")
        return item, entry
    raise ValueError(f"No {category!r} drawing with key_id {key_id}")


def stats(run):
    draw = np.repeat(run["phase"] == DRAW, SUB)
    travel = np.repeat(run["phase"] == TRAVEL, SUB)
    on = run["mark"]
    if not np.isfinite(run["ink_uv"][on]).all():
        raise ValueError("Mark without a measured contact point")
    # Signed tilt of the pen in the cylinder cross-section. Not total rotation.
    axes = run["axis"][draw]
    angle = np.degrees(np.arctan2(-axes[:, 1], -axes[:, 2]))
    gaps = np.flatnonzero(np.diff(np.r_[False, draw & ~on, False]))
    longest = (gaps[1::2] - gaps[::2]).max(initial=0)
    return dict(steps=len(on), seconds=round(len(on)*DT, 6),
                draw_tilt_range_deg=round(float(np.ptp(angle)), 4),
                draw_steps=int(draw.sum()), draw_steps_below_threshold=int((draw & ~on).sum()),
                longest_draw_gap_ms=round(float(longest)*DT*1000, 6),
                travel_mark_steps=int((travel & on).sum()),
                other_contact_steps=int(run["other_contact"].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--category", default="fish")
    parser.add_argument("--key-id", help="Use the first record if omitted")
    parser.add_argument("--shapes", nargs="+", choices=SHAPES, default=["plane", "cylinder"])
    parser.add_argument("--output", type=Path, default=ROOT.parent / "output" / "pilot")
    args = parser.parse_args()

    item, entry = source(args.data_root, args.category, args.key_id)
    curves = normalize(item)
    key = str(item["key_id"])
    output = args.output / key
    output.mkdir(parents=True, exist_ok=True)
    info = dict(category=item["word"], key_id=key, strokes=len(curves),
                source="Quick, Draw! Dataset, Google, Inc.", source_url=entry["source_url"],
                license_url=entry["license_url"], subset_file=entry["file"],
                subset_sha256=entry["sha256"], mujoco=mj.__version__,
                span_m=SPAN, threshold_N=F_MARK, target_N=F_STAR, dt_s=DT,
                steps_per_control=SUB, case="nominal", feedback=True)
    for shape in args.shapes:
        prog = program(curves, shape)
        result = rollout(shape, "nominal", prog, ik(shape, prog), feedback=True)
        report = dict(**info, shape=shape, **stats(result))
        np.savez_compressed(output / f"{shape}.npz", **result,
                            time_s=np.arange(len(result["fn"]))*DT,
                            control_time_s=np.arange(len(result["phase"]))*DT*SUB,
                            surface_origin=TOP, surface_radius=R if shape != "plane" else np.nan,
                            tip_radius=TIP_R, source_xyt_json=json.dumps(item["drawing"]),
                            metadata_json=json.dumps(report))
        (output / f"{shape}.json").write_text(json.dumps(report, indent=2)+"\n",
                                                encoding="utf-8")
        print(shape, key, stats(result), flush=True)


if __name__ == "__main__":
    main()
