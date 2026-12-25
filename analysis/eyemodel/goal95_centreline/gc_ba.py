"""Step 4c, SMOOTH-WARP version. gc_parallax.py: between OPEN lid heights the lash complex moves as one piece (no height-dependent motion: 0 +- 1 px against 5-24 px predicted by a
lid rotation), so these poses carry NO depth; a pose = 16 numbers (cubic-order polynomial image warp of the whole lash layer). They share the image SHAPE of every lash.
Original header (rotation version, abandoned):
Step 4c: MULTI-POSE fit. One 3D strand per traced lash, seen in many denoised lid poses over the hour. Shared: image curve on T (offsets), depth cubic z(s), width, darkness.
Per pose: lid rotation about the globe centre + translation (6 numbers), a darkness gain, a cubic background field (28 px knots: cannot hold a lash). Photometric loss in the
ribbon image model (gc_ribbon) on all poses jointly; poses enter from the nearest lid height outward. HELD-OUT time blocks never touch the strands: only their 6 pose numbers +
gain + background are fitted. NOTHING here resolves the absolute lid angle: poses are relative to f531.
usage: gc_ba.py <out tag> [its per stage] ; env DEPTH=0 (control: depth stays the single-pose prior), SEED, SMOKE=1"""
from gc_metric import *
import mc2_gpu; mc2_gpu.acquire("goal95 multipose")
import torch, math, gc_ribbon as RB, gc_3d as G3
from gc_ribbon import enc,dec,Phi,Field,F_,PSF,defoc
from gc_trace import load
dev="cuda"; TAG=sys.argv[1]; ITS=int(sys.argv[2]) if len(sys.argv)>2 else 250; DEPTH=os.environ.get("DEPTH","0")=="1"; ONLYT=os.environ.get("ONLYT")=="1"; DYN=os.environ.get("DYN")=="1"; SMOKE=os.environ.get("SMOKE")=="1"; SEED=int(os.environ.get("SEED","0")); torch.manual_seed(SEED); rng=np.random.default_rng(SEED); HH=700; W=DA.W; T_=lambda a:torch.as_tensor(np.asarray(a),device=dev,dtype=torch.float32)
CF=G3.F; C=T_(CF.pos); fw,rt,up=T_(CF.fwd),T_(CF.rt),T_(CF.up)
def rayt(q): sx=W-1-q[:,0]; sy=G3.SC.H-q[:,1]; return fw+((sx-W/2)/CF.F)[:,None]*rt+((sy-G3.SC.H/2)/CF.F)[:,None]*up
def proj(P): v=P-C; z=v@fw; return torch.stack([W-1-W/2-CF.F*(v@rt)/z,G3.SC.H/2-CF.F*(v@up)/z],1),z
def rot(r): a=r.norm()+1e-9; k=r/a; K=torch.stack([torch.stack([k[0]*0,-k[2],k[1]]),torch.stack([k[2],k[0]*0,-k[0]]),torch.stack([-k[1],k[0],k[0]*0])]); return torch.eye(3,device=dev)+torch.sin(a)*K+(1-torch.cos(a))*K@K
# ------------------------------------------------------------- strands from the T traces
R=np.load(OUT+"rootline.npz"); Al=np.load(OUT+"alpha_mean.npy"); f=pickle.load(open(OUT+"trace_T.pkl","rb")); keep=[]
for c in traces("T")[1]:
    if c["hug"] or c["med"]<2 or c["len"]<14 or c["alpha"]<.15: continue
    q=c["P"] if not SEED else c["P"]+rng.normal(0,.3,2); r=G3.root(q,R["px"],260.)
    if r is not None: keep.append((c,)+r)
if SMOKE: keep=keep[:25]
cur=[resample(k[1],2.) for k in keep]; n=[len(c) for c in cur]; N=len(cur); off=np.r_[0,np.cumsum(n)]; M_=off[-1]; hid=np.array([k[2]/len(k[1]) for k in keep]); _,zi,_,_,_=G3.lift([k[1] for k in keep],[R["z"][k[4]] for k in keep],[k[2] for k in keep]); z0=T_([R["z"][k[4]] for k in keep]); tN=np.linspace(0,1,G3.NP); BN=np.stack([tN,tN**2,tN**3],1); qz0=T_(np.linalg.lstsq(BN,(zi-zi[:,:1]).T,rcond=None)[0].T)
if SEED: qz0=qz0*T_(np.exp(rng.normal(0,.25,(N,1))))
U0=T_(np.concatenate(cur)); cid=torch.repeat_interleave(torch.arange(N,device=dev),torch.as_tensor(n,device=dev)); ar=torch.arange(M_,device=dev); first=torch.zeros(M_,dtype=torch.bool,device=dev); first[off[:-1]]=True; last=torch.zeros_like(first); last[off[1:]-1]=True; nx=torch.where(last,ar,ar+1); pv=torch.where(first,ar,ar-1); tt=torch.cat([torch.linspace(0,1,k,device=dev) for k in n])
Tn=U0[nx]-U0[pv]; Tn=Tn/Tn.norm(dim=1,keepdim=True).clamp(min=1e-6); Nn=torch.stack([-Tn[:,1],Tn[:,0]],1); hidp=tt<T_(hid)[cid]-.02
def sparse(fn,step):
    r,c,v,o=[],[],[],0
    for i,k in enumerate(n): B=fn(k,step,"cpu"); a=B.nonzero(); r.append(a[:,0]+int(off[i])); c.append(a[:,1]+o); v.append(B[a[:,0],a[:,1]]); o+=B.shape[1]
    return torch.sparse_coo_tensor(torch.stack([torch.cat(r),torch.cat(c)]),torch.cat(v),(M_,o)).coalesce().to(dev),o
So,mo=sparse(RB.crm,5.); Sa,ma=sparse(RB.hat,6.); p=lambda *s:torch.zeros(*s,device=dev,requires_grad=True); o=p(mo,1); o1=p(mo,1); la=p(ma,1); dz=p(N,3); lw=p(N,2)
with torch.no_grad(): la-=1.5; h_=torch.sparse.mm(Sa.t(),hidp.float()[:,None]); la-=2.*(h_>.5*torch.sparse.mm(Sa.t(),torch.ones(M_,1,device=dev)))
def dynpen(): a=torch.sparse.mm(So,o1)[:,0]; d=a[nx]-2*a+a[pv]; d=torch.where(first|last,torch.zeros_like(d),d); return 400*(d**2).sum()+.02*((a/3)**2).sum()
def geom3():
    of=torch.sparse.mm(So,o)[:,0]; u=U0+of[:,None]*Nn; b=torch.stack([tt,tt**2,tt**3],1); z=z0[cid]+(b*(qz0+4*dz)[cid]).sum(1); return C+rayt(u)*z[:,None],of
TW=float(os.environ.get("TW","3")); sub=T_(np.stack([off[i]+np.linspace(0,n[i]-1,10).round() for i in range(N)])).long()
def turn(X): Y=X[sub]; e=Y[:,1:]-Y[:,:-1]; e=e/e.norm(dim=-1,keepdim=True).clamp(min=1e-6); return torch.acos((e[:,1:]*e[:,:-1]).sum(-1).clamp(-1+1e-6,1-1e-6)).sum(1)
y_l=float(dec(torch.tensor(8.))); RW=12; g_=torch.stack(torch.meshgrid(torch.arange(-RW,RW+1,device=dev),torch.arange(-RW,RW+1,device=dev),indexing="ij"),-1).reshape(-1,2)
def pairs(q):
    q=q.detach(); b=q.round().long(); px=b[:,None,0]+g_[None,:,1]; py=b[:,None,1]+g_[None,:,0]; d2=(px-q[:,None,0])**2+(py-q[:,None,1])**2; ok=(px>=0)&(px<W)&(py>=0)&(py<HH)&(d2<RW*RW); j=ar[:,None].expand_as(px)[ok]; px,py,d2=px[ok],py[ok],d2[ok]; key=cid[j]*(HH*W)+py*W+px
    u,inv=torch.unique(key,return_inverse=True); best=torch.full((len(u),),1e9,device=dev).scatter_reduce(0,inv,d2,"amin"); hit=torch.where(d2<=best[inv])[0]; jj=torch.zeros(len(u),dtype=torch.long,device=dev); jj[inv[hit]]=j[hit]; pix=u%(HH*W); return jj,pix,torch.stack([(pix%W).float(),(pix//W).float()],1)
def rend(P,z,pr,gain,xb=0.):
    jj,pix,xy=pr; t=P[nx]-P[pv]; t=t/t.norm(dim=1,keepdim=True).clamp(min=1e-6); r=xy-P[jj]; tj=t[jj]; d=-r[:,0]*tj[:,1]+r[:,1]*tj[:,0]; u=(r*tj).sum(1); ws=torch.exp((.35*lw[cid]*torch.stack([1-tt,tt],1)).sum(1)).clamp(.2,2.); w=(ws*.09*F_/z)[jj]; s=torch.sqrt(PSF**2+defoc(z)**2+xb**2)[jj]; a=torch.sigmoid(torch.sparse.mm(Sa,la)[:,0]+gain)[jj]; pf=Phi((d+w/2)/s)-Phi((d-w/2)/s); cap=torch.where(last[jj],Phi(-u/s),torch.where(first[jj],Phi(u/s),torch.ones_like(u))); return torch.exp(torch.zeros(HH*W,device=dev).index_add(0,pix,torch.log1p(-(a*pf*cap).clamp(max=.98)))).reshape(HH,W)
def PB(q): x,y=q[:,0]/700-1,q[:,1]/300-1; return torch.stack([torch.ones_like(x),x,y,x*x,x*y,y*y,x**3,x*x*y],1)
DV=None      # override of the per-lash sideways term, px per 50 px of lid shift (control arms: shuffled across lashes / zero)
class View:
    def __init__(s,nm,I,g0,held,c0,sp): s.nm,s.g0,s.held=nm,g0,held; s.I=T_(np.pad(I,((0,HH-I.shape[0]),(0,0)),mode="edge") if I.shape[0]<HH else I[:HH]); s.ok=T_(np.pad(~sp,((0,HH-sp.shape[0]),(0,0))) if sp.shape[0]<HH else ~sp[:HH]); s.c0=T_(c0); s.c=p(8,2); s.g=p(1); s.bg=None
    def P2(s,X):
        q,z=proj(X); w=(s.c0+10*s.c); out=q+PB(q)@w
        if DYN and s.nm!="T": out=out+Nn*((torch.sparse.mm(So,o1) if DV is None else DV)*(w[0,1]/50.))        # per-lash normal motion LINEAR in lid height (shared by all poses; learned on train poses only)
        return out,z
    def setup(s,X):
        with torch.no_grad(): q,_=s.P2(X)
        s.pr=pairs(q); m=torch.zeros(HH*W,device=dev); m[s.pr[1]]=1.; m=torch.nn.functional.max_pool2d(m.reshape(1,1,HH,W),25,1,12)[0,0]; s.M=m*s.ok
        if s.bg is None: s.bg=Field(s.I,s.M,28)
    def loss(s,X,xb=0.,I=None):
        q,z=s.P2(X); T=rend(q,z,s.pr,s.g,xb); B=s.bg(); r=(enc(B*T+y_l*(1-T))-(s.I if I is None else I))/1.5; return ((torch.sqrt(1+r*r)-1)*s.M).sum()/s.M.sum()*1e4+2*s.bg.pen()+.05*(s.c**2).sum()+.5*s.g.pow(2).sum()
    def rms(s,X):
        with torch.no_grad(): q,z=s.P2(X); T=rend(q,z,s.pr,s.g); m=enc(s.bg()*T+y_l*(1-T)); return float(torch.sqrt((((m-s.I)**2)*s.M).sum()/s.M.sum()))
def gk(I,s): a=cv2.GaussianBlur(I.cpu().numpy(),(0,0),s); return T_(a)
def pose_fit(v,X,its=(120,80,80),lr=1.):
    X=X.detach()
    for xb,k in zip((4.,2.,0.),its):
        I=gk(v.I,xb) if xb else v.I; op=torch.optim.Adam([dict(params=[v.c],lr=.02*lr),dict(params=[v.g],lr=.03),dict(params=v.bg.parameters() if v.bg else [],lr=.02)])
        for i in range(k):
            if i%20==0: v.setup(X)
            if i==0: op=torch.optim.Adam([dict(params=[v.c],lr=.02*lr),dict(params=[v.g],lr=.03),dict(params=v.bg.parameters(),lr=.02)])
            L=v.loss(X,xb,I); op.zero_grad(); L.backward(); op.step()
def init_pose(sh,X,seat):
    """polynomial through the 4 coarse section shifts (constant + slope in x); refined photometrically coarse to fine"""
    x=np.array([210,610,965,1225])/700-1; w=np.array([max(v-.25,.01) for v,_,_ in sh]); A=np.stack([x*0+1,x],1); c=np.zeros((8,2)); s_=np.array([[a,b] for _,a,b in sh],float); med=np.median(s_[w>.05],0) if (w>.05).any() else np.median(s_,0); w=w*(np.abs(s_-med).max(1)<25)+1e-4; c[[0,1]]=np.linalg.lstsq(np.r_[A*w[:,None],[[0,.05]]],np.r_[s_*w[:,None],[[0,0]]],rcond=None)[0]; return c
def main():
    t0=time.time(); X,_=geom3(); S=np.load(OUT+"mstack.npz"); meta=json.loads(str(S["meta"])); sh=json.load(open(OUT+"mreg0.json")); I,m=load("T"); T0=View("T",I,48686,0,np.zeros((8,2)),DA.sparkle(I,np.zeros(I.shape,bool))); cand=[]; ex=[]
    for i,(r,q) in enumerate(zip(meta,sh)):
        good=[x for x in q if x[0]>=.3]; dy=np.median([x[2] for x in good]) if good else 0
        if len(good)<2 or np.ptp([x[2] for x in good])>40: ex.append((r["g0"],"no consistent match of the lash band to f531")); continue
        cand.append((abs(dy),dy,i,r))
    cand.sort(key=lambda c:c[0]); print("stacks",len(meta),"usable",len(cand),"excluded",len(ex),flush=True); HB=[int(b) for b in os.environ.get("HELDBLK","").split(",") if b]      # 2026-12-25: ODD 5-min blocks are reserved for the blinded raters (raters/PREREG.md): never read here. Folds over EVEN blocks
    cand=[c for c in cand if (c[3]["g0"]//9000)%2==0 and (c[3]["g0"]+60)//9000==(c[3]["g0"]//9000)]
    for c in cand: c[3]["held"]=int(c[3]["g0"]//9000 in HB)
    tr=[c for c in cand if not c[3]["held"] and c[3]["g0"]>=12200]; he=[c for c in cand if c[3]["held"]]
    if SMOKE: tr,he=tr[:2],he[:1]
    if os.environ.get('SIDE'): sd=int(os.environ['SIDE']); tr=[c for c in tr if c[1]*sd>25]; print('only lid shifts of sign',sd,[(c[3]['g0'],float(c[1])) for c in tr],flush=True)      # slopes from one side of f531 only
    if ONLYT: tr=[]                                       # control: shape from the T pose alone, same evaluation
    mk=lambda c: View(str(c[3]["g0"]),S["S"][c[2]],c[3]["g0"],c[3]["held"],init_pose(sh[c[2]],geom3()[0],c[3]['g0']<12200),DA.sparkle(S["S"][c[2]],np.zeros(S["S"][c[2]].shape,bool)))
    act=[T0]; T0.setup(X)
    def joint(its,lr=1.):
        ps=[dict(params=[o],lr=.03*lr)]+([dict(params=[o1],lr=.05*lr)] if DYN else [])+[dict(params=[la],lr=.04*lr),dict(params=[lw],lr=.02*lr)]+([dict(params=[dz],lr=.02*lr)] if DEPTH else []); pv_=[dict(params=[v.c],lr=.003*lr) for v in act[1:]]+[dict(params=[v.g],lr=.02*lr) for v in act]+[dict(params=list(v.bg.parameters()),lr=.01*lr) for v in act]; op=torch.optim.Adam(ps+pv_); ac=[]
        for it in range(its):
            if it%20==0:
                with torch.no_grad(): X,_=geom3()
                [v.setup(X) for v in act]
            X,of=geom3(); sel=[act[0]]+[act[i] for i in rng.choice(np.arange(1,len(act)),min(3,len(act)-1),replace=False)] if len(act)>1 else act; L=0
            for k,v in enumerate(sel): L=L+v.loss(X)*(1. if k==0 else (len(act)-1)/max(len(sel)-1,1)/2)
            d2=of[nx]-2*of+of[pv]; d2=torch.where(first|last,torch.zeros_like(d2),d2); e=X[nx]-X; l=e.norm(dim=1); Ls=torch.zeros(N,device=dev).index_add(0,cid,l); b=torch.stack([tt,tt**2,tt**3],1)
            L=L+400*(d2**2).sum()+.02*((of/3)**2).sum()+(dynpen() if DYN else 0)+3*(((Ls-7.3)/1.)**2).sum()/2+.5*(dz**2).sum()+.5*(lw**2).sum()+.01*(la**2).sum()+TW*(torch.relu(turn(X)-.36)**2/.15**2/2).sum()+20*(torch.relu(13.36-X.norm(dim=1))**2).sum(); op.zero_grad(); L.backward(); op.step(); ac.append(float(L.detach()))
        print(f"   joint {len(act)} poses loss {np.mean(ac[-30:]):.0f} {time.time()-t0:.0f}s",flush=True)
    joint(ITS); print("T rms",T0.rms(geom3()[0])); lim=[15,30,45,65,85,105,125,160]
    for k,a in enumerate(lim):
        new=[c for c in tr if (0 if k==0 else lim[k-1])<c[0]<=a]
        for c in new:
            v=mk(c); pose_fit(v,geom3()[0]); act.append(v); print("  +",c[3]["g0"],"dy",c[1],"warp const",(v.c0+10*v.c)[0].detach().cpu().numpy().round(1),"rms",round(v.rms(geom3()[0].detach()),2),flush=True)
        if new: joint(ITS)
        mc2_gpu.between()
    global DV
    joint(2*ITS,.4); X=geom3()[0].detach(); arms=[("",None)]
    if DYN and os.environ.get("ARMS")=="1":                     # same shared strands, held poses refitted: term shuffled across lashes (2 draws) and switched off
        d=torch.sparse.mm(So,o1)[:,0].detach().cpu().numpy(); pr_=[d[off[i]:off[i+1]] for i in range(N)]
        for q in (1,2): pm=np.random.default_rng(900+q).permutation(N); arms.append((f"_shuf{q}",T_(np.concatenate([np.interp(np.linspace(0,1,n[i]),np.linspace(0,1,n[pm[i]]),pr_[pm[i]]) for i in range(N)]))[:,None]))
        arms.append(("_off",torch.zeros(M_,1,device=dev)))
    if os.environ.get("NOHELD")=="1": he=[]
    for sfx,DV in arms:
        hv=[]
        for c in he: v=mk(c); pose_fit(v,X); v.setup(X); hv.append(v); print("  HELD"+sfx,c[3]["g0"],"dy",c[1],"rms",round(v.rms(X),2),flush=True)
        sp=lambda a:[a[off[i]:off[i+1]].cpu().numpy() for i in range(N)]; X24=np.array([np.stack([np.interp(np.linspace(0,1,24),np.linspace(0,1,len(x)),x[:,k]) for k in range(3)],1) for x in sp(X)],np.float32); a=torch.sigmoid(torch.sparse.mm(Sa,la)[:,0]).detach(); a24=np.array([np.interp(np.linspace(0,1,24),np.linspace(0,1,len(x)),x) for x in sp(a)],np.float32); ws=torch.exp((.35*lw[cid]*torch.stack([1-tt,tt],1)).sum(1)).clamp(.2,2.).detach(); w24=np.array([np.interp(np.linspace(0,1,24),np.linspace(0,1,len(x)),x) for x in sp(ws)],np.float32)*.045
        d=np.diff(X24,axis=1); l=np.linalg.norm(d,axis=2); e=d/l[...,None]; tu=np.arccos(np.clip((e[:,1:]*e[:,:-1]).sum(2),-1,1)).sum(1); print("length p10/50/90",np.percentile(l.sum(1),[10,50,90]).round(2),"turn",np.percentile(tu,[10,50,90]).round(2),"depth change vs prior mm",np.percentile((4*dz.detach().sum(1).abs()).cpu().numpy(),[10,50,90]).round(2))
        pickle.dump(dict(P3=X24,rho_pv=a24,R=w24,hidden_share=hid,o1=[x for x in (torch.sparse.mm(So,o1)[:,0].detach().split(n))] and [x.cpu().numpy() for x in torch.sparse.mm(So,o1)[:,0].detach().split(n)],trace_id=[k[0]["id"] for k in keep],views=[dict(nm=v.nm,g0=v.g0,held=v.held,c=(v.c0+10*v.c).detach().cpu().numpy(),px=[x for x in sp(v.P2(X)[0].detach())],rms=v.rms(X),mask=v.M.cpu().numpy()>0) for v in act+hv],excluded=ex,length=l.sum(1),turn=tu),open(OUT+f"ba_{TAG}{sfx}.pkl","wb")); np.savez(OUT+f"strands3d_{TAG}{sfx}.npz",P3=X24,px=G3.F.proj(X24)[0].astype(np.float32),rho_pv=a24,R=w24,hidden_share=hid); print("saved",f"{time.time()-t0:.0f}s")
main()
