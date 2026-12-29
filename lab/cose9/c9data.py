"""Resolve legacy identities and store plain numeric vector panels. No sibling writes."""
from __future__ import annotations
from pathlib import Path
import os, sys, json, hashlib, time
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COSE = Path(os.environ.get("COSE_ROOT", ROOT.parent/"cose")).resolve()
for folder in [COSE, *(ROOT/"lab"/x for x in ("sketch","scale","dual","layout")), ROOT/"pilot"]:
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
from sketch_data import meta, dump, emit, lines, sha, normalized, digest
CKPT = COSE / "tmp_outputs/st_uni_dc/ckpt_270000.pt"
CHECKSUM = "17cc6a2f9f0c618a8a05b5a80f03fd6fce2ead16323b7dbe5bf1121090c6422e"
LETTERS = COSE / "datasets/handwritten_letters/letter_database.npz"
RAW = COSE / "datasets/quickdraw_345_raw_1000"
CACHE = COSE / "datasets/quick_draw/.cache_9cls_resampled/.cache"
CATS = ("ant","bird","cat","donut","elephant","fish","giraffe","hammer","pizza")
OUT = ROOT/"output/cose9"
TMP = ROOT/"tmp/cose9"
SEED = 261227
CAP = 76
SPLITS = dict(train=4096, valid=1024, test=1024)
MODES = {"greedy":None,"density":None,"t035":.35,"t050":.5,"t075":.75,"t100":1.}
GLYPHS = [173, 647, 997]
REPS = 32
for path in (TMP,OUT):
    path.mkdir(exist_ok=True,parents=True)

def filehash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def pack(path, diagrams):
    """Two levels of offsets. Empty diagrams are preserved."""
    strokes = [s for d in diagrams for s in d]
    np.savez_compressed(path, xy=np.concatenate(strokes).astype("<f4"),
        stroke_ptr=np.cumsum([0]+list(map(len,strokes))), diagram_ptr=np.cumsum([0]+list(map(len,diagrams))))

def unpack(path):
    with np.load(path,allow_pickle=False) as a:
        xy,s,d = a['xy'],a['stroke_ptr'],a['diagram_ptr']
    assert d[0]==s[0]==0 and s[-1]==len(xy) and d[-1]==len(s)-1
    assert (np.diff(d)>=0).all() and (np.diff(s)>0).all() and np.isfinite(xy).all()
    strokes = [xy[i:j] for i,j in zip(s,s[1:])]
    return [strokes[i:j] for i,j in zip(d,d[1:])]

def unpack_split(split):
    return lines(TMP/(split+".jsonl")), unpack(TMP/(split+".npz"))

def legacy_xy(ink,lens):
    return [s[:l,:2] for s,l in zip(ink,lens)]

def key(ink,lens):
    # Valid XY points and boundaries only. Excludes original/derived padding and timestamps.
    return hashlib.blake2b(np.asarray(lens,'<i4').tobytes()+np.concatenate(legacy_xy(ink,lens)).astype('<f4',copy=False).tobytes(),digest_size=16).digest()

def make_raw():
    from src.precache import size_normalization,resample_stroke,resample_stroke_to_cap,diagram_to_strokes
    rows,diagrams,lookup,hashes = [],[],{},{}
    for cat in CATS:
        p = RAW/f"full_raw_{cat}.ndjson"
        hashes[p.name]=filehash(p)
        raw=lines(p)
        assert len(raw)==1000
        for i,r in enumerate(raw):
            assert r["word"]==cat
            drawing = size_normalization(r["drawing"])
            drawing = [resample_stroke_to_cap(resample_stroke(s,20.), CAP) for s in drawing]
            ink,lens=diagram_to_strokes(drawing)
            keep = lens>4
            valid = bool(r["recognized"] and keep.sum()>=4)
            sel=ink[keep],lens[keep]
            if valid:
                lookup.setdefault((cat,key(*sel)),[]).append(len(rows))
            rows.append(dict(index=len(rows),category=cat,key_id=str(r["key_id"]),line=i+1,
                recognized=bool(r["recognized"]),raw_strokes=len(keep),scored_strokes=int(keep.sum()),
                short_indices=np.flatnonzero(~keep).tolist(),eligible_cache=valid,matched=[]))
            diagrams.append(legacy_xy(*sel))
        print("source",cat)
    assert len(rows)==len({r['key_id'] for r in rows})
    pack(TMP/"raw.npz",diagrams)
    return rows,lookup,hashes

def prepare():
    info=meta(CACHE/"meta.json")
    assert tuple(info["category_names"])==CATS and info["n_drawings_total"]==650264
    raw,lookup,hashes=make_raw()
    report={}
    for name,n in SPLITS.items():
        p=CACHE/f"precached_{name}.npz"
        hashes[p.name]=filehash(p)
        # Only the local, trusted legacy cache uses object arrays.
        with np.load(p,allow_pickle=True) as dat:
            labels=dat["labels"].tolist()
            inks,lens=dat["inks"],dat["lenses"]
        print(name,len(inks),inks[0].shape,lens[0])
        assert set(labels)==set(CATS) and len(labels)==len(inks)==len(lens)
        excluded=set()
        count=Counter()
        sizes={c:[] for c in CATS}
        panel=[]
        for i,(label,a,l) in enumerate(zip(labels,inks,lens)):
            sizes[label].append(len(l))
            q=(label,key(a,l))
            if q in lookup:
                excluded.add(i)
                for j in lookup[q]:
                    raw[j]["matched"].append(dict(split=name,index=i))
            elif count[label]<n:
                panel.append(i)
                count[label]+=1
        assert len(panel)==len(CATS)*n
        records=[dict(index=j,cache_index=i,category=labels[i],strokes=len(lens[i])) for j,i in enumerate(panel)]
        pack(TMP/(name+".npz"),[legacy_xy(inks[i],lens[i]) for i in panel])
        emit(TMP/(name+".jsonl"),records)
        report[name]=dict(total=len(labels),raw_geometry_matches=len(excluded),sample=len(panel),
            max_points=int(max(map(np.max,lens))),
            by_class={c:dict(total=len(v),p10_p50_p90=np.quantile(v,[.1,.5,.9]).tolist()) for c,v in sizes.items()})
        assert report[name]['max_points']==CAP
        del inks,lens
        print(name,report[name]["raw_geometry_matches"],"matches",len(panel),"panel")
    emit(TMP/"raw.jsonl",raw)
    count=Counter("ineligible" if not r["eligible_cache"] else "+".join(m["split"] for m in r["matched"]) or "unmatched" for r in raw)
    print(dict(count))
    dump(OUT/"inventory.json",dict(cache=info,splits=report,raw=dict(total=len(raw),recognized=sum(r["recognized"] for r in raw),
        shortened=sum(bool(r["short_indices"]) for r in raw),empty=sum(r["scored_strokes"]==0 for r in raw),matches=dict(count)),
        sha256={**hashes,LETTERS.name:filehash(LETTERS),CKPT.name:filehash(CKPT)}))
    assert not count["unmatched"],"preprocessing mismatch: do not assume overlap"

if __name__=="__main__":
    prepare()
