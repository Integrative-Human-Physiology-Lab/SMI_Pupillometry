# GPU: every lash on the clean averages: lamp (near, far, both from the same height) x tip height x rise, leave one lid height out, direction-aware ridge score, ~2400 wrong placements per lash (slid 1 px steps, mirrored, turned +-15 deg)
import sys,time;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect","C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2"]
import mc2_gpu;mc2_gpu.acquire("gpu_means")
import torch,numpy as np,pickle,cv2,lid_means_fit as L;E,SH,n=L.E,L.SH,L.n;dv="cuda";T=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float32,device=dv)
W_,H_,FF=E.G["W"],E.G["H"],E.G["F"];POS,FW,RT,UP,C=map(T,(E.POS,E.FW,E.RT,E.UP,E.BALL));LP={l:T(E.G["L"][l]) for l in("near","far")};K=[]
for d,ok in zip(L.D,L.OK):
    g=cv2.GaussianBlur(d.astype(np.float32),(0,0),3.);gy,gx=np.gradient(g);K.append(np.stack([np.gradient(gx,axis=1),np.gradient(gy,axis=0),np.gradient(gx,axis=0),ok.astype(np.float32)]))
K=T(np.stack(K))
def lift(P,h):
    sx=W_-1-(P[...,0]+665);sy=H_-P[...,1];v=FW+RT*((sx-W_/2)/FF)[...,None]+UP*((sy-H_/2)/FF)[...,None];v=v/v.norm(dim=-1,keepdim=True);c=POS-C;q=(v*c).sum(-1);r=12+h;return c+v*(-q-torch.sqrt((q*q-(c*c).sum()+r*r).clamp(min=1e-3)))[...,None]
def cam(X):c=X+C-POS;z=(c*FW).sum(-1);return torch.stack([W_-1-(W_/2+FF*(c*RT).sum(-1)/z)-665,H_-(H_/2+FF*(c*UP).sum(-1)/z)],-1)
def cast(X,Lp):v=X-Lp;v=v/v.norm(dim=-1,keepdim=True);q=(v*Lp).sum(-1);D=q*q-(Lp*Lp).sum()+144;o=cam(Lp+v*(-q-torch.sqrt(D.clamp(min=0)))[...,None]);return torch.where((D>0)[...,None],o,torch.full_like(o,-999.))
TIP=T(np.arange(1.5,8.01,.05));RI=(1.,2.);u=torch.linspace(0,1,24,device=dv);PR=torch.stack([1.36+(TIP-1.36)[:,None]*u[None]**r for r in RI]).reshape(-1,24);nc=len(PR)
def score(Q):   # Q (B,n,24,2), nan = missing -> S,N (B,2 lamps,nc,n)
    B=len(Q);have=torch.isfinite(Q).all(-1).all(-1);Q=torch.nan_to_num(Q,nan=-999.);X=lift(Q[:,None],PR[None,:,None,:].expand(B,nc,n,24));o=[];m=[]
    for l in("near","far"):
        s=cast(X,LP[l])/2;t=torch.gradient(s,dim=3)[0];t=t/t.norm(dim=-1,keepdim=True).clamp(min=1e-6);r=s.round().long();g=(r[...,0]>=0)&(r[...,0]<394)&(r[...,1]>=0)&(r[...,1]<540)&have[:,None,:,None];x=r[...,0].clamp(0,393);y=r[...,1].clamp(0,539);i=torch.arange(n,device=dv)[None,None,:,None].expand_as(x);k=K[i,:,y,x];g=g&(k[...,3]>0);a,b,c=k[...,0],k[...,1],k[...,2];tx,ty=t[...,0],t[...,1];v=-(a*ty**2+b*tx**2-2*c*tx*ty)+(a*tx**2+b*ty**2+2*c*tx*ty);o.append((10*v*g).sum(-1));m.append(g.sum(-1).float())
    return torch.stack(o,1),torch.stack(m,1)
def loo(S,N,only=None):   # -> held-out score, chosen (lamp set, profile) per left-out lid height
    S=torch.cat([S,S.sum(1,keepdim=True)],1);N=torch.cat([N,N.sum(1,keepdim=True)],1);B=len(S)
    if only is not None:S,N=S[:,only:only+1],N[:,only:only+1]
    num=den=0;ch=[]
    for i in range(n):
        j=[q for q in range(n) if q!=i];c=S[...,j].sum(-1)/torch.sqrt(N[...,j].sum(-1)+20);c=torch.where(N[...,j].sum(-1)<20,torch.full_like(c,-9e9),c).reshape(B,-1);b=c.argmax(1);good=c.gather(1,b[:,None])[:,0]>-1e9;num=num+S[...,i].reshape(B,-1).gather(1,b[:,None])[:,0]*good;den=den+N[...,i].reshape(B,-1).gather(1,b[:,None])[:,0]*good;ch.append(b)
    return torch.where(den>=12,num/den.clamp(min=1),torch.full_like(num,float("nan"))),torch.stack(ch,1)
def places(q):
    mid=np.median([p[12,0] for p in q if p is not None]);J=[(d,0,t) for t in(-15,0,15) for d in range(-170,171,1) if abs(d)>=30]+[(d,1,t) for t in(-15,0,15) for d in range(-120,121)]
    A=np.full((1+len(J),n,24,2),np.nan,np.float32)
    for i,p in enumerate(q):
        if p is None:continue
        lid=lambda x:np.interp(x,np.arange(787),L.lid[i]);A[0,i]=p
        for a,(dx,mr,tt) in enumerate(J):
            x,r=p[:,0],p[0,0];X,R=(2*mid-x+dx,2*mid-r+dx) if mr else (x+dx,r+dx);z=np.c_[X,p[:,1]-lid(r)+lid(R)]
            if tt:c,s=np.cos(np.radians(tt)),np.sin(np.radians(tt));z=(z-z[0])@np.array([[c,s],[-s,c]])+z[0]
            A[a+1,i]=z
    return A
if __name__=="__main__":
    p=L.P["50006:14"][2];h=1.36+1.44*np.linspace(0,1,24);a=SH.cast(E.lift(p,h),np.array(E.G["L"]["far"],float),L.AX);b=cast(lift(T(p),T(h)),LP["far"]).cpu().numpy();print("GPU against old geometry: max difference %.4f px"%abs(a-b).max());t=time.time();O=[];nm=("near","far","both")
    dec=lambda j:(nm[int(j)//nc],round(float(TIP[int(j)%nc%len(TIP)]),2),int(RI[int(j)%nc//len(TIP)]))
    # lash 14 also drawn out to its visible end (same slope of height): tip = height at the END of the old line kept as unknown
    import os
    for k,q in L.P.items():
        A=T(places(q));Z=[score(x) for x in torch.split(A,24)];S,N=(torch.cat([z[i] for z in Z]) for i in(0,1));v,ch=loo(S,N);r=[]
        for only in(None,0,1,2):v1,_=loo(S,N,only);v1=v1.cpu().numpy();w=v1[1:][np.isfinite(v1[1:])];r.append((float(v1[0]),(1+(w>=v1[0]).sum())/(1+len(w)) if np.isfinite(v1[0]) and len(w)>200 else 1.,len(w)))
        O.append((r[0][1],k,r,[dec(j) for j in ch[0].tolist()]))
    O.sort(key=lambda o:o[0]);print("%.0f s | GPU peak %d MB"%(time.time()-t,torch.cuda.max_memory_allocated()//2**20));print("lash | free lamp: score, p (placements) | near only p | far only p | both lamps p | chosen per left-out lid height")
    for _,k,r,c in O:print(k,"%+.2f p %.4f (%d) | %.3f | %.3f | %.3f |"%(*r[0],r[1][1],r[2][1],r[3][1]),c)
    pickle.dump(O,open("detect/gpu_means.pkl","wb"))
