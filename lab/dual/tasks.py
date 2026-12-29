"""Source and intention are independent of the robot controller and of paraphrases."""
import json
import hashlib
from pathlib import Path
import numpy as np
from rig import DEFAULTS
from bundle import SAMPLES, write_json
from record import DATA, source
from build import condition, place, POS, SIZES
from svg_source import parse

ART = Path(__file__).with_name("motifs")


def load_source(cat, uid=None, *, data_root=DATA):
    if uid is None and (ART/f"{cat}.svg").is_file():
        b = (ART/f"{cat}.svg").read_bytes()
        return dict(origin="project-svg", category=cat, key_id=hashlib.sha256(b).hexdigest(),
                    xy=parse(b), time_ms=None, y_down=True, order="author",
                    provenance=dict(file=f"lab/dual/motifs/{cat}.svg", creator="BURGER2 project"))
    item, entry = source(data_root, cat, SAMPLES.get(cat) if uid is None else uid)
    return dict(origin="quickdraw", category=cat, key_id=str(item["key_id"]),
                xy=[np.array([x, y]).T.tolist() for x, y, _ in item["drawing"]],
                time_ms=[t for _, _, t in item["drawing"]], y_down=True, order="human",
                provenance=dict(url=entry["source_url"], license=entry["license_url"],
                                attribution="Google, Inc.", subset_sha256=entry["sha256"],
                                recognized=bool(item["recognized"])))


def scenarios(group):
    """Fully enumerated before physics. Paired scenes share the same start state per asset."""
    if group == "pilot":
        for asset in DEFAULTS:
            for cat in ("fish", "smiley face", "worm", "heart"):
                yield condition(asset, cat, "large", "center"), "track"
    elif group == "grid":
        for asset in DEFAULTS:
            for cat in SAMPLES:
                for s in SIZES:
                    for pos in POS:
                        yield condition(asset, cat, s, pos), "track"
    elif group == "variety":
        for asset in DEFAULTS:
            for cat in ("star", "flower", "sun", "lightning", "cloud", "cat", "butterfly", "tree"):
                yield condition(asset, cat, "medium", "center"), "track"
    elif group == "control":
        for asset in DEFAULTS:
            for cat in ("fish", "smiley face", "worm", "heart"):
                for mode in ("hold", "between", "frozen_pen"):
                    yield condition(asset, cat, "large", "center"), mode
    else:
        raise ValueError(group)


def task_id(spec, src, mode):
    key = (spec["asset"], spec["category"], spec["size"], spec["position"], mode, src["key_id"][:10])
    return "_".join(key).replace(" ", "-")


def curves(p, src, spec):
    if src["category"] != spec["category"] or p.key != spec["asset"]:
        raise ValueError("incompatible asset or semantic category")
    t = place(p, src, spec)
    return t, np.split(t["uv"], t["offsets"][1:-1])


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def json_lines(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".jsonl.part")
    with tmp.open("w", encoding="utf8") as out:
        for row in rows:
            print(json.dumps(row, allow_nan=False, ensure_ascii=False), file=out)
    tmp.replace(path)
