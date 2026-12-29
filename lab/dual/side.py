"""Paired roll-at-reset stress test. The cradle is refit BEFORE reset."""
import argparse
from dataclasses import replace
from collections import Counter
from rig import DEFAULTS, OUT
from synthesize import Engine, brief
from tasks import load_source, condition, json_lines


def suite(degrees, asset, modes, cats, dest):
    base = replace(DEFAULTS[asset], roll_deg=degrees)
    out = dest/f"roll_{degrees:+03d}"
    engine = Engine(base, out)
    samples = []
    for cat in cats:
        spec = condition(asset, cat, "large", "center")
        src = load_source(cat)
        for mode in modes:
            e = engine.execute(spec, src, mode)
            row = dict(tilt=degrees, asset=asset, mode=mode, category=cat, id=e["id"],
                       accepted=e["accepted"], failure=e["failed"], error=e.get("error"),
                       metrics=e.get("metrics"), replay=e.get("replay"))
            samples.append(row)
            print(degrees,brief(e),flush=True)
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roll", nargs="+", type=int, default=[-50,50])
    parser.add_argument("--asset", nargs="+", choices=DEFAULTS, default=list(DEFAULTS))
    parser.add_argument("--categories", nargs="+", default=["fish", "worm"])
    parser.add_argument("--modes", nargs="+", default=["hold", "present", "track"])
    parser.add_argument("--out", type=type(OUT), default=OUT/"side")
    opt = parser.parse_args()
    rows = []
    for deg in opt.roll:
        for key in opt.asset:
            rows += suite(deg, key, opt.modes, opt.categories, opt.out)
            json_lines(opt.out/("results_"+"_".join(opt.asset)+".jsonl"), rows)
    print(Counter((e["mode"], e["accepted"]) for e in rows))
