"""Counterfactual demonstrations with one instruction factor changed at a time."""
from registry import *
from counterpairs import contrasts
from station import Layout,build
from teacher import trial
from scan_rig import RayProbe
from robot import model
from annotate import guard
from scipy.spatial import cKDTree

def compare(base,other):
    def ink(home):
        with np.load(home/"ink.npz") as f:
            return f["uv"].copy()
    a,b=ink(base),ink(other)
    def diff(x,y):
        v=np.unique(np.floor(x/.0002),axis=0,return_index=True)[1]
        return float((cKDTree(y).query(x[v])[0]>.00075).mean())
    with np.load(base/"dynamics.npz") as x,np.load(other/"dynamics.npz") as y:
        np.testing.assert_array_equal(x["qpos"][0],y["qpos"][0])
        np.testing.assert_array_equal(x["qvel"][0],y["qvel"][0])
        c,d=x["ctrl"],y["ctrl"]
        n=min(len(c),len(d))
        first=int(np.flatnonzero((c[:n]!=d[:n]).any(axis=1))[0])
    return dict(initial_equal=True,first_command_difference_s=first*.002,
                unique_base_ink=diff(a,b),unique_changed_ink=diff(b,a))

def run():
    root=DEST/"contrasts"
    result=[]
    for base in rows("tasks"):
        t=base["lex"]
        if not ((t["category"]=="whale" and t["position"]=="middle left")
              or (t["category"]=="bee" and t["position"]=="top center")):
            continue
        p=Patch(t["asset"])
        cfg=DEFAULTS[p.key]
        m=build(cfg,p,Layout())
        probe=RayProbe(model(p,"nominal"))
        src_base=DEST/"same/episodes"/base["id"]
        for changed in contrasts(t):
            axis=changed["axis"]
            if axis=="asset":
                continue
            task=changed["target"]
            assert [k for k in t if task[k]!=t[k]]==[axis]
            for l in ("zh","en"):
                assert not guard(changed[l],l,task)
                assert guard(changed[l],l,t)
            spec=intent(**task)
            src=load_source(task["category"])
            if axis!="category":
                assert src["key_id"]==base["source_id"]
            tgt,strokes=curves(p,src,spec)
            eid=base["id"]+"__cf_"+axis
            dest=root/"episodes"/eid
            if (dest/"entry.json").is_file():
                e=read_json(dest/"entry.json")
                assert e["spec"]==spec
            else:
                e=trial(root,eid,cfg,p,Layout(),src,tgt,strokes,spec,m=m,probe=probe)
            item=dict(id=eid,base=base["id"],original={l:lex.canonical(l,t) for l in ("zh","en")},
                      **changed,passed=e["accepted"],failed=e["failed"])
            if e["accepted"]:
                item.update(compare(src_base,dest))
            result.append(item)
            json_lines(root/"pairs.jsonl",result)
    assert len(result)==6
    print("passed",sum(r["passed"] for r in result),"out of",len(result))

if __name__=="__main__":
    run()
