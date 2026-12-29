"""Same raster diagnostic for human strokes and both generators."""
from c9data import *
from PIL import Image,ImageDraw
import torch, torch.nn as nn, torch.nn.functional as F
from nets import Probe,augment,initialize,fast,DEVICE
import math

def raster9(d):
    if not d or np.ptp(np.concatenate(d),axis=0).max()<=0:
        return np.zeros((48,48),np.uint8)
    a=Image.new("L",(96,96))
    brush=ImageDraw.Draw(a)
    for s in normalized(d):
        xy=np.rint(5+s*84).astype(int).ravel().tolist()
        if len(xy)<4:
            xy*=2
        brush.line(xy,fill=255,width=3,joint="curve")
    return np.asarray(a.resize((48,48),Image.Resampling.LANCZOS))

def rasterize(diagrams):
    return np.stack([raster9(d) for d in diagrams])

def model9():
    p=Probe()
    p.out[-1]=nn.Linear(p.out[-1].in_features,len(CATS))
    return p.to(DEVICE,memory_format=torch.channels_last)

def load_probe():
    p=model9()
    state=torch.load(OUT/"probe9.pt",weights_only=True,map_location="cpu")
    assert tuple(state["classes"])==CATS
    p.load_state_dict(state["weights"])
    return p.eval()

def image_tensor(x):
    return torch.as_tensor(x[:,None],device=DEVICE,dtype=torch.float32)/255.

@torch.inference_mode()
def infer(p,x):
    h=[]
    for i in range(0,len(x),256):
        a=image_tensor(x[i:i+256])
        logits=p(a)
        h.append(logits.softmax(-1).cpu().numpy())
    return np.vstack(h)

def load_raster(name):
    rows=lines(TMP/(name+".jsonl"))
    f=TMP/f"{name}_im.npy"
    stamp=filehash(TMP/f"{name}.npz")+filehash(Path(__file__))
    if not f.exists() or not f.with_suffix(".key").exists() or f.with_suffix(".key").read_text()!=stamp:
        print("raster",name,len(rows))
        np.save(f,rasterize(unpack(TMP/f"{name}.npz")))
        f.with_suffix(".key").write_text(stamp)
    return np.array([CATS.index(r["category"]) for r in rows]),np.load(f)

def fit():
    initialize(SEED)
    p=model9()
    y,x=load_raster("train")
    vy,vx=load_raster("valid")
    x,vx=image_tensor(x),image_tensor(vx)
    y,vy=[torch.as_tensor(a,device=DEVICE,dtype=torch.long) for a in (y,vy)]
    lr=.002
    opt=torch.optim.AdamW(p.parameters(),lr=lr,betas=(.9,.99),weight_decay=.035,fused=DEVICE=="cuda")
    epochs,batch=20,256
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,lr,epochs=epochs,steps_per_epoch=math.ceil(len(x)/batch),
                                             pct_start=.12,div_factor=12,final_div_factor=10,cycle_momentum=False)
    report=dict(classes=CATS,seed=SEED,params=sum(x.numel() for x in p.parameters()),batch=batch,
        train=len(x),validation=len(vx),valid_hash=filehash(TMP/"valid.npz"),train_hash=filehash(TMP/"train.npz"),
        epochs=[],criterion="lowest validation cross-entropy",peak_lr=lr)
    best=float("inf")
    start=time.perf_counter()
    for i in range(1,epochs+1):
        p.train()
        for idx in torch.randperm(len(x),device=DEVICE).split(batch):
            opt.zero_grad(set_to_none=True)
            with fast():
                logits=p(augment(x[idx]).contiguous(memory_format=torch.channels_last))
            loss=F.cross_entropy(logits.float(),y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(p.parameters(),1.)
            opt.step()
            schedule.step()
        p.eval()
        with torch.inference_mode():
            out=torch.cat([p(a) for a in vx.split(batch)])
            ce=F.cross_entropy(out,vy).item()
            acc=(out.argmax(1)==vy).float().mean().item()
        item=dict(epoch=i,nll=ce,accuracy=acc)
        if ce<best:
            best=ce
            report.update(best=item)
            torch.save(dict(weights=p.state_dict(),classes=CATS),OUT/"probe9.pt")
        report["epochs"].append(item)
        print(i,round(ce,5),round(acc,5),round(time.perf_counter()-start,2))
    y,x=load_raster("test")
    pred=infer(load_probe(),x)
    bycat={c:float((pred.argmax(1)[y==i]==i).mean()) for i,c in enumerate(CATS)}
    report["test"]=dict(n=len(y),accuracy=float((pred.argmax(1)==y).mean()),by_class=bycat)
    report["sha256"]=filehash(OUT/"probe9.pt")
    dump(OUT/"probe.json",report)
    print(report["test"])

if __name__=="__main__":
    fit()
