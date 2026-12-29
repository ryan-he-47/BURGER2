"""Suggest one split for inspection. Never mutate the source, even when a flag fires."""
from stress9 import *
from scipy.special import ndtri

def distributions():
    ref=lines(OUT/"lift_cases.jsonl")
    val=[r for r in ref if r["split"]=="valid"]
    assert all(not r["corrupt"] for r in val)
    v={k:np.sort([q[k] for x in val for q in x["candidates"]]) for k in ("gain","jump")}
    t=meta(OUT/"lift.json")["combined"]["threshold"]
    return v,t

def review(m,rows,ds):
    refs,t=distributions()
    good=[i for i,r in enumerate(rows) if r["percentile"] is not None]
    results=[dict(index=r["index"],category=r["category"],key_id=r["key_id"],checked=False,
              flag=None,proposal=None) for r in rows]
    query=[];labels=[];pending=[]
    for idx in good:
        d=ds[idx]
        r=rows[idx]
        for gap,i,j in candidates(d):
            pending.append((idx,i,j,gap))
            query.append(d[:i]+[d[i][:j],d[i][j:]]+d[i+1:])
            labels.append(r["category"])
    if pending:
        vals=loss(m,query,labels)
        for (idx,i,j,gap),after in zip(pending,vals):
            row=rows[idx]
            gain=row["glyph_nll"][0]-float(after)
            both=float(sum(ndtri((np.searchsorted(refs[k],value)+.5)/(len(refs[k])+1))
                           for k,value in zip(("gain","jump"),(gain,gap))))
            q=results[idx]
            original=[n for n in range(row["raw_strokes"]) if n not in row["short_indices"]][i]
            if q["proposal"] is None or both>q["proposal"]["combined"]:
                q.update(checked=True,flag=both>t,proposal=dict(original_stroke=original,view_stroke=i,
                    resampled_split_before=j,combined=both,jump=gap,gain=gain))
    return results

def main():
    rows=lines(OUT/"raw.jsonl")
    ds=unpack(TMP/"raw.npz")
    m=FrozenST()
    result=review(m,rows,ds)
    emit(OUT/"review_lifts.jsonl",result)
    index=[]
    flags=Counter()
    for r,q in zip(rows,result):
        assert r["key_id"]==q["key_id"]
        tags=[]
        if r["short_indices"]:
            tags.append("inspect_omitted_marks")
        if q["flag"]:
            tags.append("inspect_pen_lift")
        if not r["probe_match"]:
            tags.append("inspect_label")
        if r["route"]=="review":
            tags.append("inspect_tail")
        if r["z"] is None:
            tags.append("outside_calibration")
        flags.update(tags)
        index.append(dict(category=r["category"],key_id=r["key_id"],line=r["line"],route=r["route"],
                  percentile=r["percentile"],checks=tags,match=r["matched"],source_file=f'full_raw_{r["category"]}.ndjson'))
    emit(OUT/"manifest.jsonl",index)
    info=dict(n=len(rows),checked=sum(r["checked"] for r in result),flags=dict(flags),
        threshold=meta(OUT/"lift.json")["combined"]["threshold"],
        typical_without_flags=sum(not r["checks"] and r["route"]=="typical" for r in index))
    dump(OUT/"review.json",info)
    print(info)

if __name__=="__main__":
    main()
