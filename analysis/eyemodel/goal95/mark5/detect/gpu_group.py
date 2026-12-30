# all lashes moved TOGETHER (same slide / mirror / turn): group score = the picture's streak ridge collected by the union of their shadows (each half-res pixel counts once), each lash's height chosen on the other lid heights. real group against ~1600 misplaced groups
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from gpu_means import *
import gpu_means as GM
KS=[k for k in L.P if k!="50040:4"];mids=np.median([p[12,0] for k in KS for p in L.P[k] if p is not None])
def groupplaces(q):
    J=[(d,0,t) for t in(-15,0,15) for d in range(-170,171) if abs(d)>=30]+[(d,1,t) for t in(-15,0,15) for d in range(-120,121)];A=np.full((1+len(J),n,24,2),np.nan,np.float32)
    for i,p in enumerate(q):
        if p is None:continue
        lid=lambda x:np.interp(x,np.arange(787),L.lid[i]);A[0,i]=p;x,r=p[:,0],p[0,0]
        for a,(dx,mr,tt) in enumerate(J):
            X,R=(2*mids-x+dx,2*mids-r+dx) if mr else (x+dx,r+dx);z=np.c_[X,p[:,1]-lid(r)+lid(R)]
            if tt:c,s=np.cos(np.radians(tt)),np.sin(np.radians(tt));z=(z-z[0])@np.array([[c,s],[-s,c]])+z[0]
            A[a+1,i]=z
    return A,J
B=None;hits=[]
for k in KS:
    A,J=groupplaces(L.P[k]);A=T(A);Z=[score(x) for x in torch.split(A,24)];S,N=(torch.cat([z[i] for z in Z]).sum(1) for i in(0,1));have=torch.isfinite(A).all(-1).all(-1);X=torch.nan_to_num(A,nan=-999.)
    for i in range(n):
        j=[q for q in range(n) if q!=i];c=S[...,j].sum(-1)/torch.sqrt(N[...,j].sum(-1)+20);c=torch.where(N[...,j].sum(-1)<20,torch.full_like(c,-9e9),c);b=c.argmax(1);h=PR[b];good=(c.gather(1,b[:,None])[:,0]>0)&have[:,i]
        for l in("near","far"):
            s=cast(lift(X[:,i],h),LP[l])/2;t=torch.gradient(s,dim=1)[0];t=t/t.norm(dim=-1,keepdim=True).clamp(min=1e-6);r=s.round().long();g=(r[...,0]>=0)&(r[...,0]<394)&(r[...,1]>=0)&(r[...,1]<540)&good[:,None];x=r[...,0].clamp(0,393);y=r[...,1].clamp(0,539);kk=K[i][:,y,x];g=g&(kk[3]>0);aa,bb,cc=kk[0],kk[1],kk[2];tx,ty=t[...,0],t[...,1];v=10*(-(aa*ty**2+bb*tx**2-2*cc*tx*ty)+(aa*tx**2+bb*ty**2+2*cc*tx*ty));pid=torch.arange(len(A),device=dv)[:,None].expand_as(x);cell=(pid*n+i)*(135*99)+(y//4)*99+x//4;hits.append((cell[g],v[g]))
c=torch.cat([h[0] for h in hits]);v=torch.cat([h[1] for h in hits]);np_=len(A);u,inv=torch.unique(c,return_inverse=True);m=torch.zeros(len(u),device=dv).index_add_(0,inv,v)/torch.zeros(len(u),device=dv).index_add_(0,inv,torch.ones_like(v));pid=torch.div(u,n*135*99,rounding_mode="floor");tot=torch.zeros(np_,device=dv).index_add_(0,pid,m);cnt=torch.zeros(np_,device=dv).index_add_(0,pid,torch.ones_like(m))
tot,cnt=tot.cpu().numpy(),cnt.cpu().numpy();mean=tot/np.maximum(cnt,1);ok=cnt>=.4*cnt[0];w=ok.copy();w[0]=False
for nm,x in(("mean ridge per covered cell",mean),("total ridge",tot)):print(nm,"real %.2f | wrong median %.2f 95%% %.2f best %.2f | p %.4f (%d)"%(x[0],np.median(x[w]),np.percentile(x[w],95),x[w].max(),(1+(x[w]>=x[0]).sum())/(1+w.sum()),w.sum()))
o=np.argsort(-np.where(w,mean,-9))[:8];print("best wrong groups (slide, mirrored, turn):",[J[a-1]+(round(float(mean[a]),2),) for a in o],"cells real",cnt[0],"median",np.median(cnt[w]))
