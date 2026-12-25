"""Step 1c: trace every image (stacks T / H1 / H2, synthetic S0..): Steger at 2 scales -> joint blurred-bar ribbon fit -> births on the
residual (2 rounds) -> trace_<tag>.npz. usage: gc_trace.py <tag> ... ; tag = T, H1, H2, or S<k> (synthetic, built by gc_synth.py)"""
from gc_common import *
import pickle, mc2_gpu; (None if mc2_gpu._held else mc2_gpu.acquire("goal95 trace"))
import torch, gc_steger as ST, gc_ribbon as RB, gc_link as LK
SC=(1.5,2.2,3.)
def lammax(I): return np.max([ST.ridge(I,s)["lam"] for s in SC],0)
def cut_link(cs,L,mask):
    p=[q for c in cs for q in LK.turn_cut(c)]; return LK.link(p,L,mask)
dev="cuda"; torch.manual_seed(0)
def noise_lam(sd_img,s):
    n=cv2.GaussianBlur(np.random.default_rng(0).normal(size=(300,300)),(0,0),.6); n/=n.std(); return float(ST.ridge(n*sd_img,s)["lam"].std())
def overlap(P,cs,r=3.,ang=25):
    """fraction of P already covered (within r px, same direction) by the curves cs"""
    if not cs: return np.zeros(len(P),bool)
    A=np.concatenate(cs); TA=np.concatenate([np.gradient(c,axis=0) for c in cs]); TA/=np.linalg.norm(TA,axis=1,keepdims=True)+1e-9; t=np.gradient(P,axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-9
    d=np.linalg.norm(P[:,None]-A[None],axis=2); c=np.abs(t@TA.T)>np.cos(np.radians(ang)); return ((d<r)&c).any(1)
def detect(I,mask,have,hi,lo,scales,minlen):
    new=[]
    for s in scales:
        for t in ST.link(ST.ridge(I,s),mask,hi,lo,minlen=minlen):
            P=ST.resample(cv2.GaussianBlur(t["P"].astype(np.float64),(1,5),1.5) if len(t["P"])>6 else t["P"]); cov=overlap(P,have+new)
            # keep the uncovered runs >= minlen
            i=0
            while i<len(P):
                if cov[i]: i+=1; continue
                j=i
                while j<len(P) and not cov[j]: j+=1
                if j-i>=minlen: new.append(P[i:j])
                i=j
    return new
def run(I,mask,tag,hi=3.,lo=1.2,rounds=3):
    """hi / lo: scale-normalised curvature in grey (a 6 px bar of contrast A blurred by 2 px gives ~0.6 A at s = 2)"""
    y1=int(np.where(mask.any(1))[0].max())+12; I=I[:y1]; mask=mask[:y1]; It=torch.as_tensor(I,device=dev,dtype=torch.float32); M=torch.as_tensor(mask,device=dev,dtype=torch.float32); fill=I
    cur=detect(fill,mask,[],hi,lo,SC,14); print(tag,"Steger curves",len(cur),"px",sum(map(len,cur)),flush=True); st0=[c.copy() for c in cur]
    L0=lammax(I); cur,nj=cut_link(cur,L0,mask); print(tag,'after cut + link',len(cur),'joins',nj,flush=True)
    for r in range(rounds+1):
        t=time.time(); f=RB.fit(It,M,cur,its=300 if r<rounds else 600); res=np.where(mask,I-f["model"],0); rs=float(np.median(np.abs(res[mask]))*1.4826); print(tag,"round",r,"curves",len(cur),"robust rms",round(rs,2),"rms",round(float(res[mask].std()),2),f"{time.time()-t:.0f}s",flush=True)
        if r==rounds: break
        keep=[]                                                                  # drop dead parts (contrast < 2 grey), keep runs >= 12 px
        for P,c in zip(f["P"],f["con"]):
            if len(P)>20: P,c=LK.trim_ends(P,c)
            i=0; ok=c>2.
            while i<len(P):
                if not ok[i]: i+=1; continue
                j=i
                while j<len(P) and ok[j]: j+=1
                if j-i>=12: keep.append(ST.resample(P[i:j]))
                i=j
        cur=keep+detect(res,mask,keep,hi*.8,lo,SC,14); cur,nj=cut_link(cur,L0,mask); cur=[c for c in cur if len(c)>=12]; print(tag,'   births + link ->',len(cur),'joins',nj,flush=True)
    f.update(steger=st0,I=I,mask=mask,resid=res); pickle.dump(f,open(OUT+f"trace_{tag}.pkl","wb")); return f
def load(tag):
    if tag[0] in "SP": z=np.load(OUT+f"synth_{tag}.npz"); return z["I"],z["mask"]
    if tag[0]=="M":                                           # multi-pose stack by its first frame; band moved by the coarse section shifts
        z=np.load(OUT+"mstack.npz"); m=json.loads(str(z["meta"])); i=[r["g0"] for r in m].index(int(tag[1:])); I=z["S"][i]; sh=json.load(open(OUT+"mreg0.json"))[i]; dy=np.interp(np.arange(DA.W),[210,610,965,1225],[x[2] for x in sh]); b=DA.border531()+dy; yy=np.arange(I.shape[0])[:,None]; return I,(yy>=b[None]-330)&(yy<=b[None]+15)&~DA.sparkle(I,np.zeros(I.shape,bool))
    z=np.load(OUT+f"stack_{tag}.npz"); I=z["mean"]; sp=DA.sparkle(I,np.zeros(I.shape,bool)); return I,DA.band_mask()[:I.shape[0]]&~sp&(z["n"]>=3)
if __name__=="__main__":
    for tag in sys.argv[1:]:
        I,m=load(tag); run(I,m,tag); mc2_gpu.between()
