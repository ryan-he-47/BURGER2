"""Inference adapter for the handwriting-conditioned ST checkpoint. No training API."""
from c9data import *
import torch
from src.st.config_st import STConfig
from src.st.model import STModel, gmm_nll
from src.st.sampling import gmm_density_mode
from src.composite import TextLayoutConfig,typeset_text
from src.letter_database import LetterDatabase

CENTRE = np.array([.5,.6],np.float32)
SCALE = .6
DEV = os.environ.get("C9_DEVICE","cuda" if torch.cuda.is_available() else "cpu")

def fit_box(d):
    a=np.concatenate(d)
    lo=a.min(0)
    hi=a.max(0)
    scale=1/max(float((hi-lo).max()),1e-6)
    mid=(hi+lo)*.5
    return [(s-mid)*scale+.5 for s in d]

def chunks(n,batch):
    for i in range(0,n,batch):
        yield slice(i,min(n,i+batch))

def select_gmm(mu,sg,pi,mode,rng):
    if mode=="density":
        flat=mu.flatten(0,-3) if mu.ndim>3 else mu
        width=sg.reshape_as(flat)
        prob=pi.reshape(flat.shape[:-1])
        result=[gmm_density_mode(flat[k],width[k],prob[k],n_iter=64)
                for k in chunks(len(flat),2048 if mu.size(-1)==2 else 288)]
        return torch.cat(result).reshape(*mu.shape[:-2],mu.size(-1))
    if mode=="greedy":
        idx=pi.argmax(-1,keepdim=True)
        return mu.gather(-2,idx.unsqueeze(-1).expand(*idx.shape,mu.size(-1))).squeeze(-2)
    t=MODES[mode]
    assert mu.ndim==3 and t>0
    prob=(pi.clamp(min=1e-12).log()/t).softmax(-1)
    idx=torch.multinomial(prob,1,generator=rng).squeeze(-1)
    i=torch.arange(len(mu),device=mu.device)
    a=mu[i,idx]
    return a+sg[i,idx]*t*torch.randn(a.shape,device=mu.device,generator=rng)

class FrozenST:
    def __init__(self):
        assert filehash(CKPT)==CHECKSUM
        state=torch.load(CKPT,map_location="cpu",weights_only=True)
        self.cfg=c=STConfig()
        vars(c).update(state["cfg"])
        assert state["step"]==270000 and c.unified_emb and c.coord_dim==2 and not c.use_terminator
        assert c.latent_units==16 and c.r_pe_mode=="none" and c.gmm_r==32
        self.model=m=STModel(c)
        m.load_state_dict(state["model"],strict=True)
        m.requires_grad_(False).to(DEV).eval()
        self.layout=TextLayoutConfig(text_scale=.09,letter_spacing=.02,line_height=.12,pos_jitter=.01)
        self.db=LetterDatabase(str(LETTERS))
        self.info=dict(step=state["step"],sha256=CHECKSUM,letter_database_sha256=filehash(LETTERS),
            parameters=sum(x.numel() for x in m.parameters()),library=str(torch.__version__),
            device=DEV,adapter="c9model.FrozenST",trained_eos=c.use_terminator,latent_width=c.latent_units,
            mixtures=c.gmm_r,encoder_max=c.max_stroke_len,temporal_stride=c.temporal_resampling_factor,
            r_sigma_mode=c.r_sigma_floor_mode,graphic_shuffle=c.p_shuffle_graphic,dc=c.dct_dc)
        assert self.info["parameters"]==21828166
        self.prefixes={}
        self.hand={}
        self.prompts([(c,s) for c in CATS for s in GLYPHS])

    def prompts(self,items):
        missing=list(dict.fromkeys(k for k in items if k not in self.prefixes))
        if missing:
            paths=[]
            for c,s in missing:
                ink,n,_,_=typeset_text(c,self.db,self.layout,np.random.RandomState(s))
                d=legacy_xy(ink,n)
                assert d and max(n)<=self.cfg.max_stroke_len
                self.hand[c,s]=d
                paths.append(d)
            self.prefixes.update(zip(missing,self.encode(paths,graphic=False)))
        return [self.prefixes[k] for k in items]

    @torch.inference_mode()
    def encode(self,diagrams,graphic=True,batch=768):
        if not diagrams:
            return []
        lengths=[len(d) for d in diagrams]
        assert min(lengths)>0
        strokes=[s for d in diagrams for s in (fit_box(d) if graphic else d)]
        lens=np.asarray([len(s) for s in strokes],np.int64)
        assert lens.min()>0 and lens.max()<=self.cfg.max_stroke_len
        # Historical UI consumes the rendered label directly. Graphic strokes use the 76-point cache.
        group=np.argsort(lens,kind="stable")
        out=np.empty((len(strokes),self.cfg.latent_units),np.float32)
        for k in chunks(len(strokes),batch):
            g=group[k]
            x=np.zeros((len(g),lens[g[-1]],2),np.float32)
            for j,i in enumerate(g):
                x[j,:lens[i]]=strokes[i]
            z=self.model.encoder(torch.as_tensor((x-CENTRE)/SCALE,device=DEV),
                                 torch.as_tensor(lens[g],device=DEV))
            out[g]=z.cpu().numpy()
        return np.split(out,np.cumsum(lengths)[:-1])

    def tensors(self,pre,gr):
        a=np.array([len(z) for z in pre])
        n=a+np.array([len(z) for z in gr])
        seq=np.zeros((len(n),int(n.max()),self.cfg.latent_units),np.float32)
        for i,(p,g) in enumerate(zip(pre,gr)):
            seq[i,:a[i]]=p
            if len(g):
                seq[i,a[i]:n[i]]=g
        return (torch.as_tensor(seq,device=DEV),torch.as_tensor(a,device=DEV),torch.as_tensor(n,device=DEV))

    def predict(self,z,a,n):
        b,l,_=z.shape
        pos=torch.arange(l,device=z.device)
        sid=(pos[None,:]>=a[:,None]).long()
        tgt=(pos[None,:]+1>=a[:,None]).long()
        pad=pos[None,:]>=n[:,None]
        start=z.new_zeros((b,l,2))
        return self.model.r_pred(z,start,sid,pad,tgt_sid=tgt)[:3]

    @torch.inference_mode()
    def nll(self,emb,labels,seeds=GLYPHS,batch=240):
        """Rows are variable-length arrays [G, S]. Only the S graphic tokens are targets."""
        assert len(emb)==len(labels)
        if not emb:
            return []
        keys=[(c,s) for c in labels for s in seeds]
        ps=self.prompts(keys)
        gs=[g for g in emb for _ in seeds]
        ordered=sorted(range(len(gs)),key=lambda j:len(gs[j])+len(ps[j]))
        ans=[None]*len(gs)
        for k in chunks(len(gs),batch):
            ids=ordered[k]
            z,a,n=self.tensors([ps[i] for i in ids],[gs[i] for i in ids])
            mu,sg,pi=self.predict(z,a,n)
            j=torch.arange(z.size(1),device=z.device)
            ii,jj=torch.where((j[None,:]>=a[:,None]) & (j[None,:]<n[:,None]))
            loss=gmm_nll(z[ii,jj],mu[ii,jj-1],sg[ii,jj-1],pi[ii,jj-1],reduction="none")
            buf=z.new_zeros(z.shape[:2])
            buf[ii,jj-a[ii]]=loss
            result=buf.cpu().numpy()
            assert np.isfinite(result).all()
            for r,i in enumerate(ids):
                ans[i]=result[r,:len(gs[i])].copy()
        return [np.stack(ans[i:i+len(seeds)]) for i in range(0,len(ans),len(seeds))]

    @torch.inference_mode()
    def generate(self,keys,budgets,mode,seed):
        assert len(keys)==len(budgets) and min(budgets)>0
        rng=torch.Generator(device=DEV).manual_seed(seed)
        ps=self.prompts(keys)
        z,a,n=self.tensors(ps,[[]]*len(ps))
        b=len(keys)
        z=torch.nn.functional.pad(z,(0,0,0,max(budgets)))
        steps=[]; probs=[]
        i=torch.arange(b,device=DEV)
        for t in range(max(budgets)):
            m,s,p=self.predict(z[:,:z.size(1)-max(budgets)+t],a,n)
            mu,sg,pi=[x[i,n-1] for x in (m,s,p)]
            lam=select_gmm(mu,sg,pi,mode,rng)
            z[i,n]=lam
            steps.append(lam)
            probs.append(pi.max(-1).values)
            n=n+1
        keep=torch.arange(len(steps),device=DEV)[None,:]<torch.as_tensor(budgets,device=DEV)[:,None]
        flat=torch.stack(steps,1)[keep]
        tau=torch.linspace(0,1,48,device=DEV)
        decoded=[]
        for k in chunks(len(flat),256):
            x=flat[k]
            mix=self.model.decoder(x,tau.expand(len(x),-1))
            y=select_gmm(*mix,"density" if mode=="density" else "greedy",rng)
            decoded.append(y.cpu().numpy()*SCALE+CENTRE)
        xy=np.concatenate(decoded)
        assert np.isfinite(xy).all() and xy.shape==(sum(budgets),48,2)
        cuts=np.cumsum(budgets)[:-1]
        return ([list(item) for item in np.split(xy,cuts)],np.split(flat.cpu().numpy(),cuts),
                np.split(torch.stack(probs,1)[keep].cpu().numpy(),cuts))

    @torch.inference_mode()
    def validate(self):
        from src.composite import fit_graphic_to_box
        rows,ds=unpack_split("test")
        ds=ds[:12]
        cats=[r["category"] for r in rows[:12]]
        emb=self.encode(ds)
        loss=self.nll(emb,cats)
        single=self.nll(emb,cats,batch=1)
        err=max(float(np.abs(l-r).max()) for l,r in zip(loss,single))
        assert err<.01,err
        pre=self.prompts([(c,GLYPHS[0]) for c in cats])
        z,a,n=self.tensors(pre,emb)
        mu,sg,pi=self.predict(z,a,n)
        z2,a2,n2=self.tensors(pre,[[]]*len(cats))
        m2,s2,p2=self.predict(z2,a2,n2)
        idx=torch.arange(len(cats),device=DEV)
        future=float((mu[idx,a-1]-m2[idx,a2-1]).abs().max())
        assert future<1e-4 and (pi.sum(-1)-1).abs().max()<1e-5
        s0=gmm_nll(z[idx,a],m2[idx,a2-1],s2[idx,a2-1],p2[idx,a2-1],reduction="none")
        first=float(np.abs(s0.cpu().numpy()-[r[0,0] for r in loss]).max())
        assert first<.003
        box=[]
        for d in ds:
            lens=np.array(list(map(len,d)))
            x=np.zeros((len(d),max(lens),4),np.float32)
            for i,s in enumerate(d):
                x[i,:len(s),:2]=s
            orig,_=fit_graphic_to_box(x,lens,np.random.RandomState(0),self.layout,augment=False)
            box.append(max(float(np.abs(s-v).max()) for s,v in zip(legacy_xy(orig,lens),fit_box(d))))
        assert max(box)<1e-5
        info=dict(**self.info,checks=dict(batch_single_max_delta=err,first_stroke_max_delta=first,
            future_exclusion_max_mu_delta=future,layout_max_delta=max(box),diagrams=len(ds)))
        dump(OUT/"checkpoint.json",info)
        return info

if __name__=="__main__":
    print(FrozenST().validate())
