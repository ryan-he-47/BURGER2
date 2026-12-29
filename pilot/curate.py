"""Audit and select rigid scans independently of the task prompt."""
import json
import numpy as np
from scans import (DEFAULT_OUT, NAMES, MANIFEST, FINGER_CLEARANCE_MM, STEP, SPAN,
                   geometry, read_mesh, find_patch, patch_texture)
from grip_screen import screen
from texture_screen import evaluate_texture


def audit(key, out):
    v, f, uv, tex = read_mesh(key)
    entry = dict(asset=key, **MANIFEST[key], geometry=geometry(v, f), accepted_patch=False)
    g = entry["geometry"]
    if (not (g["watertight"] and g["oriented"]) or g["components"] != 1 or
            g["degenerate"] or g["signed_volume_ml"] <= 0 or
            not (48 <= max(g["extents_mm"]) <= 350)):
        return dict(entry, reason="geometry_or_scale")
    entry["opening_only"] = screen(v, f, clearance_mm=FINGER_CLEARANCE_MM)
    best, tests = find_patch(v, f)
    entry.update(candidates=len(tests), passing=sum(t.get("eligible", False) for t in tests))
    (out / f"{key}.json").write_text(json.dumps(tests, indent=2), encoding="utf8")
    span = SPAN
    if best is None:
        span = .028
        best, small = find_patch(v, f, span)
        entry.update(small_candidates=len(small), small_passing=sum(t.get("eligible", False) for t in small))
        (out / f"{key}_small.json").write_text(json.dumps(small, indent=2), encoding="utf8")
    if best is None:
        return dict(entry, reason="no_continuous_patch")
    _, center, R, z, choice = best
    if tex is None:
        appearance = dict(recommendation="neutral", reason="no_texture")
    else:
        if uv.shape != (len(v), 2) or not np.isfinite(uv).all():
            return dict(entry, reason="invalid_uv")
        rgb, valid = patch_texture((v-center)@R.T, f, uv, tex, span)
        appearance = evaluate_texture(rgb, valid, mm_per_px=.25)
        if not valid.all():
            return dict(entry, reason="subgrid_gap")
    np.savez_compressed(out/f"{key}.npz", anchor=center, rotation=R, z=z, step=STEP,
                        span=span, sha256=entry["sha256"])
    entry.update(accepted_patch=True, span_mm=round(1e3*span), patch=choice, appearance=appearance)
    return entry


def main():
    out = DEFAULT_OUT / "patches"
    out.mkdir(parents=True, exist_ok=True)
    catalog = {}
    for key in NAMES:
        try:
            e = catalog[key] = audit(key, out)
        except (ValueError, OSError, IndexError, AttributeError) as exc:
            # Quarantine invalid sources. Never silently replace the original mesh.
            e = catalog[key] = dict(asset=key, **MANIFEST[key], accepted_patch=False,
                        reason="invalid_source", detail=str(exc))
        print(key, e.get("geometry",{}).get("extents_mm"), e.get("passing"), e.get("reason", e.get("patch")),
              e.get("opening_only"), e.get("appearance"), flush=True)
    (DEFAULT_OUT / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
