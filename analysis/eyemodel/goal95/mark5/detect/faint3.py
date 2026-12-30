# faint2 with the stripe filter on the GPU; settings (score Z, least darkness MIN, stripe length LEN) swept with planted stripes and a noise-only control; clip 4 not used for this
import sys,os,time,pickle;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))];sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2")
import numpy as np,cv2,torch,torch.nn.functional as TF
import faint as A,faint2 as B,lash_all as L
dev="cuda" if torch.cuda.is_available() else "cpu";WID=(4,7,11,16);ANG=np.arange(-60,61,8);S=2
def bank(l):
    K=[]
    for w in WID:
        for a in ANG:K+= [cv2.resize(m,None,fx=1/S,fy=1/S,interpolation=3) for m in A.ker(a,w,l+w)]
    n=max(k.shape[0] for k in K)|1;o=[]
    for k in K:p=(n-k.shape[0])//2;q=n-k.shape[0]-p;k=np.pad(k,((p,q),(p,q)));o.append(k/k.sum())
    k=torch.tensor(np.array(o),dtype=torch.float32,device=dev);return torch.fft.rfft2(k,s=(540+n,394+n)),n
BK={}
def filt(g,bad,l):
    if l not in BK:BK[l]=bank(l)
    Fk,n=BK[l];ok=cv2.resize((~bad).astype(np.float32),(394,540),interpolation=3);q=cv2.resize(np.where(bad,0,g).astype(np.float32),(394,540),interpolation=3);t=torch.tensor(np.array([q,ok]),device=dev);Ft=torch.fft.rfft2(t,s=(540+n,394+n));out=[]
    for i in range(0,Fk.shape[0],24):
        o=torch.fft.irfft2(Ft[:,None]*Fk[None,i:i+24],s=(540+n,394+n))[:,:,n//2:n//2+540,n//2:n//2+394];v=torch.where(o[1]>.45,o[0]/o[1].clamp(min=1e-3),torch.nan).view(-1,3,540,394);out.append(torch.minimum(v[:,1],v[:,2])-v[:,0]);del o,v
    return torch.cat(out)
def prep(f,plant=None):
    F=A.load(f,plant);g,b=A.stack(F);r=dict(g=g,b=b,n=len(F))
    if len(F)>=4:g0,b0=A.stack(F,0);g1,b1=A.stack(F,1);r["d"]=np.where(b0|b1,0,(g0-g1)/2).astype(np.float32);r["db"]=b0|b1
    return r
def score(r,z,l,noise=False):
    zt=torch.tensor(z,device=dev);R=filt(1+r["d"] if noise else r["g"],r["db"] if noise else r["b"],l)
    if "d" in r:D=filt(1+r["d"],r["db"],l);D=torch.where(zt,D,torch.nan);sd=1.48*torch.nanmedian(D.abs().flatten(1),1)[0]
    else:sd=torch.full((R.shape[0],),.006,device=dev)
    sd=torch.nan_to_num(sd,nan=.006).clamp(min=.0012);s=torch.nan_to_num(torch.where(zt,R,torch.nan)/sd[:,None,None],nan=-9);v,i=s.max(0);return v.cpu().numpy(),torch.nan_to_num(R).gather(0,i[None])[0].cpu().numpy()
def geo(f):
    l=B.lashm(f);o=B.old(f)&~l;z=cv2.resize(B.zone(f).astype(np.uint8),(394,540),interpolation=0)>0;h=cv2.dilate((l|o).astype(np.uint8),np.ones((3,3)));return l,o,z,cv2.dilate(h,np.ones((41,15)),anchor=(7,40))>0
def marks(v,d,G,Z,MIN):
    l,o,z,reach=G;on=(cv2.resize(((v>Z)&(d>MIN)).astype(np.float32),(787,1080))>.5)&~l;k,Lb,St,_=cv2.connectedComponentsWithStats(on.astype(np.uint8));ok=np.zeros(k,bool)
    for i in range(1,k):
        x0,y0,w,h,ar=St[i]
        if ar<150 or h<26 or w>1.8*h:continue
        t=Lb[y0:y0+max(12,h//4),x0:x0+w]==i;ok[i]=(reach[y0:y0+t.shape[0],x0:x0+w]&t).any()
    return ok[Lb]
def spots(f,G,rng,b,n):
    l,o,z,_=G;zf=cv2.resize(z.astype(np.uint8),(787,1080),interpolation=0)>0;lo=L.lidband(f)[1];P=[]
    for _ in range(400):
        cx=rng.uniform(150,690);i=int(cx);e=int(lo[i])-150;ys=np.nonzero(l[:max(e,1),i])[0]
        if len(ys)<5:continue
        y0=ys.max();q=(slice(y0+10,y0+75),slice(i-12,i+26))
        if y0+95<lo[i]-55 and (zf&~b)[q].mean()>.9 and o[q].mean()<.05:
            P.append((cx,y0))
            if len(P)==n:break
    return P
if __name__=="__main__":
    import mc2_gpu;mc2_gpu.acquire("faint shadows mark5")
    try:
        t=time.time();rng=np.random.default_rng(0);y,x=np.mgrid[0:1080,0:787].astype(np.float32);FS=[f for c,f in L.V.L if c in(0,1,2,4)][::7];SET=[(Z,M) for Z in(2.5,3,3.5,4,5) for M in(.003,.005,.008,.012)];O={};n=0
        for f in FS:
            G=geo(f);r=prep(f)
            if r["n"]<6:continue
            P=spots(f,G,rng,r["b"],2);base={}
            for l in(44,70):
                v,d=score(r,G[2],l);vn,dn=score(r,G[2],l,True)
                for s in SET:base[l,s]=marks(v,d,G,*s);O.setdefault((l,s,"noise"),[]).append(marks(vn,dn,G,*s).sum());O.setdefault((l,s,"area"),[]).append(base[l,s].sum())
            for cx,y0 in P:
                n+=1
                for p in(.01,.02,.03,.05):
                    m=np.exp(-.5*((x-cx-.15*(y-y0))/5.)**2)*np.clip((y-y0+20)/10,0,1)*np.clip((y0+100-y)/20,0,1);core=(m>.6)&(y>y0+10)&(y<y0+75);rp=prep(f,(1-p*m).astype(np.float32))
                    for l in(44,70):
                        v,d=score(rp,G[2],l)
                        for s in SET:h=marks(v,d,G,*s);O.setdefault((l,s,p),[]).append((h&core).sum()/core.sum()>=.5 and (base[l,s]&core).sum()/core.sum()<.3)
        print("frames",len(FS),"planted places",n,"device",dev,"%.0f s"%(time.time()-t));print("len  Z   MIN | found at 1 2 3 5 % | marks on noise only (px) | marks on real frames (px)")
        for l in(44,70):
            for s in SET:print(l,s,"|",*["%3.0f"%(100*np.mean(O[l,s,p])) for p in(.01,.02,.03,.05)],"| %6.0f | %6.0f"%(np.mean(O[l,s,"noise"]),np.mean(O[l,s,"area"])))
    finally:mc2_gpu.release()
