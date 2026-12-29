from photos import *
def test():
    for item in rows("contrasts/pairs")[::3]:
        base=item["base"]
        col=[]
        for rid,rig in ((base,"same"),(item["id"],"contrasts")):
            root=DEST/rig
            with Session(root,read_json(root/"episodes"/rid/"entry.json"),480,360) as v:
                first=v.render(0,"head")
                last=len(v.a["fn"])-1
                v.render(last,"close");v.render(last,"head")
                after=v.render(0,"head")
                second=v.render(0,"head")
                for tag,img in (("first",first),("after",after),("second",second)):
                    f=np.asarray(img,dtype=int)
                    delta=abs(f-(col[0] if col else f))
                    print(rid,tag,hash_bytes(img.tobytes())[:8],delta.max(),delta.mean(),int((delta>0).sum()))
                    col.append(f)
                    img.save(DEST/"photos"/rid/(tag+".png"))
            model.cache_clear()
if __name__=="__main__":
    test()
