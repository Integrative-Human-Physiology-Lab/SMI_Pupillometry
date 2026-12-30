# control for who_casts.py: same search on fake streaks (the real one slid sideways / mirrored / tilted, same ride with the lid)
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import pickle,numpy as np,gaze,fan_eye as E,shadow_heights as SH;from multiprocessing import Pool
def prep():
    E.BALL[:]=np.array(E.G["T"][0])+[-2.78,0,0];B=pickle.load(open("detect/streak14.pkl","rb"));V=pickle.load(open("detect/fan_data.pkl","rb"))[0];good=pickle.load(open("clean/detect/fan_data.pkl","rb"))[0];F=sorted(B);AX=dict(zip(F,gaze.clip_axes(0,F)));H=np.arange(1.5,9.01,.15);u=np.linspace(0,1,24);C=[]
    for k in V:
        if k not in good:continue
        P={f:SH.rs(V[k][f] if V[k][f][0,1]<=V[k][f][-1,1] else V[k][f][::-1]) for f in F if f in V[k]}
        if min(sum(f in P for f in h) for h in(F[:len(F)//2],F[len(F)//2:]))<6:continue
        for l in("near","far"):
            for r in(1.,2.):
                S=np.full((len(H),len(F),60,2),np.nan)
                for i,f in enumerate(F):
                    if f in P:
                        for j,h in enumerate(H):
                            s=SH.cast(E.lift(P[f],1.36+(h-1.36)*u**r),np.array(E.G["L"][l],float),AX[f]);s=s[s[:,0]>-900]
                            if len(s)>3:S[j,i]=SH.rs(s,60)
                C.append((k,l,r,S))
    return B,F,H,C
def best(B,F,H,C):
    b=np.stack([B[f] for f in F])[:,2:-2];a=np.arange(len(F))<len(F)//2;R=[]
    for k,l,r,S in C:
        d=np.sqrt(((b[None,:,:,None]-S[:,:,None])**2).sum(-1));m=np.where(np.isfinite(d).all(3),np.nan_to_num(d,nan=99).min(3),40.);T=np.minimum(np.sqrt((m**2).mean(2)),40.);has=np.isfinite(S[:,:,0,0]).any(0);x,y=a&has,~a&has;ja,jb=T[:,x].mean(1).argmin(),T[:,y].mean(1).argmin();R.append((.5*(T[ja][y].mean()+T[jb][x].mean()),k,l,r,H[ja],H[jb]))
    return min(R)
def job(a):
    D=prep_();B,F,H,C=D;kind,dx=a;Z={}
    c=np.mean([B[f].mean(0) for f in F],0)
    for f in F:
        b=B[f].copy();m=b.mean(0)
        if kind=="mirror":b[:,0]=2*m[0]-b[:,0]
        if kind in("tilt+","tilt-"):t=np.radians(35 if kind=="tilt+" else -35);b=(b-m)@np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])+m
        b[:,0]+=dx;b[:,1]+=.45*dx*(abs(dx)>0)*.5;Z[f]=b
    return a,best(Z,F,H,C)
_D=None
def prep_():
    global _D
    if _D is None:_D=prep()
    return _D
if __name__=="__main__":
    J=[(k,d) for k in("same","mirror","tilt+","tilt-") for d in(-120,-90,-60,-40,-20,0,20,40,60,90,120,150)]
    with Pool(4) as p:R=dict(p.map(job,J,chunksize=3))
    r=R["same",0];print("real: %.2f px"%r[0],r[1:]);w=[]
    for k in("same","mirror","tilt+","tilt-"):print(k,[(d,round(R[k,d][0],1)) for q,d in J if q==k])
    w=np.array([v[0] for (k,d),v in R.items() if (k,d)!=("same",0)]);print("fakes: best %.2f median %.2f, as good as real %d of %d"%(w.min(),np.median(w),(w<=r[0]).sum(),len(w)))
