# iris ring as truth: fixed shape per moment, only its place moves. Ring edge = half level between iris and white on each ray; error near the lid = lid / lash / shadow
import json,pickle,os,sys,time,numpy as np,cv2
from multiprocessing import Pool
from collections import defaultdict,Counter
from scipy.ndimage import map_coordinates as mc
TH=np.radians(np.r_[np.arange(-50,231,1.)]);C_,S_=np.cos(TH),np.sin(TH);ZP=np.load("../../../fullrec/frames.npz",allow_pickle=True)["pupil_full"];RD=np.arange(-60,61.)
def ring(g,c,r):
    """edge offset on each ray from circle (c, r)"""
    V=mc(g,[c[1]+(r+RD[:,None])*S_,c[0]+(r+RD[:,None])*C_],order=1,mode="constant",cval=np.nan);V=cv2.GaussianBlur(np.nan_to_num(V,nan=-1).astype(np.float32),(3,9),1.2,sigmaY=2);bad=(V<0).any(0);D=np.zeros_like(V);D[14:-14]=np.stack([V[i+3:i+15].mean(0)-V[i-14:i-2].mean(0) for i in range(14,len(RD)-14)]);k=D.argmax(0);m=D[k,np.arange(len(TH))];lo=np.array([V[max(0,a-22):max(1,a-8),j].mean() for j,a in enumerate(k)]);hi=np.array([V[a+8:a+22,j].mean() for j,a in enumerate(k)]);e=np.full(len(TH),np.nan)
    for j,a in enumerate(k):
        if bad[j] or m[j]<8 or a<16 or a>len(RD)-17:continue
        h=(lo[j]+hi[j])/2;s=V[a-10:a+11,j]>h;x=np.flatnonzero(s[1:]&~s[:-1])
        if len(x):i=a-10+x[np.abs(x-10).argmin()];e[j]=RD[i]+(h-V[i,j])/(V[i+1,j]-V[i,j]+1e-6)
    return e
def one(a):
    k,f,o=a;cv2.setNumThreads(1);u=cv2.imread(f"new_full/{f}.png",0);g=cv2.medianBlur(np.minimum(u,170).astype(np.uint8),5).astype(np.float32);c=np.array(ZP[f],float)-[235,0]
    if not np.isfinite(c).all():return k,f,None
    r=386.
    for it in range(8):
        e=ring(g,c,r);n=np.isfinite(e)
        if n.sum()<70:return k,f,None
        A=np.c_[np.ones(len(TH)),C_,S_];w=n.copy();q=np.zeros(3)
        for _ in range(6):
            q=np.linalg.lstsq(A[w],e[w],rcond=None)[0];d=np.abs(e-A@q);w=n&(np.nan_to_num(d,nan=99)<max(6,2.5*np.nanmedian(d[w])))
        c=c+np.clip(q[1:],-25,25);r=float(np.clip(r+np.clip(q[0],-10,10),340,430))
    e=ring(g,c,r);x,y=c[0]+(r+e)*C_,c[1]+(r+e)*S_;lid=o;gap=y-np.polyval(lid,x) if lid is not None else np.nan*x;return k,f,dict(c=c,r=r,v=r+e,gap=gap)
if __name__=="__main__":
    t0=time.time();LD=pickle.load(open("detect/edge_lid.pkl","rb"));L={f:(np.polyfit(*(lambda x:(x,x*0))(np.arange(3.)),1) if 0 else None) for _,f,_,_ in LD}
    # lid line comes back from the pupil run: gap = y - lid(x) along the pupil edge
    for k,f,o,_ in LD:
        if o is None:continue
        v=o["v"];g=np.isfinite(v);x=o["c"][0]+v*np.cos(o["t"]);y=o["c"][1]+v*np.sin(o["t"]);L[f]=np.polyfit(x[g],(y-o["gap"])[g],2)
    J=[(k,f,L[f]) for k,f,o,_ in LD if L[f] is not None]
    with Pool(6) as p:Z=p.map(one,J,chunksize=8)
    pickle.dump(Z,open("detect/iris_lid.pkl","wb"));C=defaultdict(list);[C[k].append(o) for k,f,o in Z if o];print("%.0f s, ring found in %d of %d"%(time.time()-t0,sum(z[2] is not None for z in Z),len(Z)),"| radius median %.0f, spread within a moment %.1f px"%(np.median([z[2]["r"] for z in Z if z[2]]),np.median([np.std([o["r"] for o in q]) for q in C.values() if len(q)>10])))
    S=[]
    for k,q in C.items():
        if len(q)<15:continue
        V=np.array([o["v"] for o in q]);G=np.array([o["gap"] for o in q]);A=np.c_[C_,S_];far=np.where(G>150,V,np.nan);ref=np.nanmedian(far,0);E=np.full_like(V,np.nan)
        for _ in range(4):
            E[:]=np.nan
            for i in range(len(V)):
                g=np.isfinite(V[i])&np.isfinite(ref)&(G[i]>150)
                if g.sum()<60:continue
                w=np.ones(g.sum());d=(V[i]-ref)[g]
                for _ in range(4):p=np.linalg.lstsq(A[g]*w[:,None],d*w,rcond=None)[0];rr=abs(d-A[g]@p);w=1/np.maximum(rr,1.)**.5
                E[i]=V[i]-A@p
            n=(np.isfinite(E)&(G>150)).sum(0);ref=np.nanmedian(np.where(G>150,E,np.nan),0);ref[n<5]=np.nan
        S.append((k,E-ref,G))
    B=np.array([10,25,45,70,100,150,250,700]);E=np.concatenate([s[1].ravel() for s in S]);G=np.concatenate([s[2].ravel() for s in S]);side=np.concatenate([np.tile(C_>0,len(s[1])) for s in S]);print(len(S),"moments")
    for nm,m in(("nose side (right)",side),("temple side (left)",~side)):
        print(nm)
        for a,b in zip(B[:-1],B[1:]):
            e=E[m&(G>=a)&(G<b)];e=e[np.isfinite(e)];per=[np.nanmedian(x[(np.tile(C_>0,(len(x),1))==(nm[0]=="n"))&(g>=a)&(g<b)]) for _,x,g in S if (np.isfinite(x)&(np.tile(C_>0,(len(x),1))==(nm[0]=="n"))&(g>=a)&(g<b)).sum()>15]
            print("   %3d-%3d px below the lid: n %5d"%(a,b,len(e)),"shift %+.2f, usual error %.2f, > 5 px off %.0f%% | %d moments, same sign %d"%(np.median(e),np.median(abs(e)),100*(abs(e)>5).mean(),len(per),sum(np.sign(per)==np.sign(np.median(e)))) if len(e)>50 else "")
