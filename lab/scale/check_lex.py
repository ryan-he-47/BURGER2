"""Exhaustive check for fallback phrases and role binding. No generated validation examples in training."""
from itertools import product
from collections import Counter
from registry import lex,DEST,write_json,read_json,hash_file,ROOT
from annotate import guard
def check():
    counts=Counter()
    failed=[]
    for a,c,p,s,l in product(lex.ASSETS,lex.CATEGORIES,lex.POSITIONS,lex.SIZES,("zh","en")):
        t=dict(asset=a,category=c,position=p,size=s)
        x=lex.canonical(l,t)
        errors=guard(x,l,t)
        if errors:
            counts.update(errors)
            if len(failed)<8:
                failed.append(dict(text=x,t=t,lang=l,errors=errors))
        counts["n"]+=1
        counts["failed"]+=int(bool(errors))
    write_json(DEST/"lexcheck.json",dict(counts=dict(counts),first_errors=failed,
             catalog=hash_file(ROOT/"lab/labels/scalelex/catalog.json"),
             validator=hash_file(ROOT/"lab/labels/scalelex/_validator.py")))
    print(counts)
    for row in failed[:4]:
        print(row["text"],row["errors"])
    if failed:
        raise AssertionError("broken canonical entries")
if __name__=="__main__":
    check()
