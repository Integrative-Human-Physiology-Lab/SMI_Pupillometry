# each lash gets a freer height profile (root height, tip height, bend), shared height gain .2 mm / 100 px kept; all chosen on the other lid heights, tested on the one left out. same for misplaced lashes
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/shared_motion.py").read().split("base={k")[0])
P0={k:list(L.P[k]) for k in KS}
def grid(roots,rises):return torch.stack([r+(h-r)*u**b for r in roots for b in rises for h in HT.tolist()])
SETS={"root 1.36, straight":grid([1.36],[1.]),"+ bend":grid([1.36],[.5,.7,1.,1.5,2.,3.]),"+ root height":grid([.6,1.,1.36,1.8],[1.]),"+ both":grid([.6,1.,1.36,1.8],[.5,.7,1.,1.5,2.,3.])}
def run(k,Q):
    e=np.full((len(Q),8),np.nan)
    for i in use:
        p=L.P[k][i]
        if p is None:continue
        E_=[]
        for q in torch.split(Q,256):
            s=cast(lift(T(p)[None].expand(len(q),24,2),q+.2*z[i]*u[None]),LP["near"]);o,m,v=dist(s,i);w=(v&(m>.3)).float();c=v.float().sum(1);ee=((o.abs()*w)+7.*(v.float()-w)).sum(1)/c.clamp(min=1);E_.append(torch.where(c>=5,ee,torch.full_like(ee,float("nan"))))
        e[:,i]=torch.cat(E_).cpu().numpy()
    r=[];f=[]
    for i in use:
        j=[q for q in use if q!=i];ok=np.isfinite(e[:,j]).sum(1)>=4
        if not ok.any():continue
        m=np.where(ok,np.nanmean(e[:,j],1),np.inf);b=int(m.argmin())
        if np.isfinite(e[b,i]):r.append(e[b,i]);f.append(m[b])
    return (np.mean(r),np.mean(f)) if r else (np.nan,np.nan)
def slide(dx):
    for k in KS:L.P[k]=[None if p is None else np.c_[p[:,0]+dx,p[:,1]-np.interp(p[0,0],np.arange(787),L.lid[i])+np.interp(p[0,0]+dx,np.arange(787),L.lid[i])] for i,p in enumerate(P0[k])]
for nm,Q in SETS.items():
    slide(0);R=np.array([run(k,Q) for k in KS]);W=[]
    for dx in(-106,-90,-74,-58,-42,30,46,62,78,94):slide(dx);W.append(np.nanmean([run(k,Q)[0] for k in KS]))
    print("%-20s left-out %.2f px (fitted %.2f) |"%(nm,R[:,0].mean(),R[:,1].mean())," ".join("%s %.2f"%(k[6:],x) for k,x in zip(KS,R[:,0])),"| misplaced median %.2f best %.2f"%(np.median(W),min(W)),flush=True)
