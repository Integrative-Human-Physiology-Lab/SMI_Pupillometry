"""round trip over stepping stones: open frame of blink a -> down height by height, every step in ANOTHER blink -> low lid -> up over other stones -> open frame of blink b. compared with laying a on b directly (open on open).
same trip frame by frame inside one blink for comparison. chance = the same trips compared with the direct answer of a wrong start (slide drawn at random +-60 px)."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
from stones import lines
from concurrent.futures import ProcessPoolExecutor
B=[(c,f,S.H[f]) for c in rt.FF for f in rt.FF[c] if len(S.C[f])>=12]
def reg(f,g,wide=True):
    P=lines(f);Q=lines(g);D=Q.reshape(-1,2);dd=(D,np.concatenate([rt.dirs(q) for q in Q]),np.repeat(np.arange(len(Q)),NP),cKDTree(D));U=range(-60,61,15) if wide else(-8,0,8)
    return max((rt.lay(P,dd,rt.mv(f,g,np.array([u,e,l])),np.ones(len(P)),(14,9,6,5)) for u in U for e in(-.2,0,.2) for l in(-.25,0,.25)),key=lambda r:r[1])
def go(f,c,target,rng,used,step=(12,45)):
    M=np.eye(3);sg=1 if target>S.H[f] else -1;n=0;sc=[]
    while sg*(target-S.H[f])>12 and n<40:
        L=[x for x in B if x[0]!=c and x[1] not in used and step[0]<=sg*(x[2]-S.H[f])<=step[1]] or [x for x in B if x[0]!=c and x[1] not in used and 3<=sg*(x[2]-S.H[f])<=90]
        if not L:return None
        L=[L[i] for i in rng.permutation(len(L))[:6]];r=max(((*reg(f,x[1]),x) for x in L),key=lambda r:r[1]);M=r[0]@M;sc.append(r[1]);c,f,_=r[2];used.add(f);n+=1
    return M,c,f,n,min(sc) if sc else 0
def trip(a):
    ca,cb,low,seed=a;rng=np.random.default_rng(seed);fa=rt.FF[ca][3+seed%5];fb=rt.FF[cb][3+seed%4];P=lines(fa);D,sd=reg(fa,fb);used={fa,fb};x=go(fa,ca,low,rng,used)
    if x is None:return None
    y=go(x[2],x[1],S.H[fb],rng,used)
    if y is None:return None
    z,s=reg(y[2],fb);M=z@y[0]@x[0];e=rt.ap(M,P).mean(1)-rt.ap(D,P).mean(1);w=[np.hypot(*(rt.ap(rt.mv(fa,fb,np.array([u,0,0])),P).mean(1)-rt.ap(D,P).mean(1)).T) for u in rng.uniform(-60,60,5)];return low,np.median(np.hypot(*e.T)),np.median(np.abs(e[:,0])),x[3]+y[3],np.median(w),sd,min(x[4],y[4])
def inside(c):
    F=rt.FF[c];f0,f1=F[3],F[-3];D,sd=reg(f0,f1);M=np.eye(3);P=lines(f0);k=[f for f in F[3:-2] if len(S.C[f])>=12]
    for a,b in zip(k,k[1:]):M=reg(a,b)[0]@M
    return np.median(np.hypot(*(rt.ap(M,P).mean(1)-rt.ap(D,P).mean(1)).T))
if __name__=="__main__":
    cs=sorted(rt.FF);r=np.random.default_rng(8);J=[(*r.choice(cs,2,replace=False),low,int(s)) for low in(330,480,620,780) for s in range(24)]
    with ProcessPoolExecutor(8) as ex:I=list(ex.map(inside,cs));print("one blink, frame by frame, open to open: miss px median %.0f, within 10 px %d of %d"%(np.median(I),(np.array(I)<10).sum(),len(I)),flush=True);R=np.array([x for x in ex.map(trip,J) if x is not None])
    for low in(330,480,620,780):
        q=R[R[:,0]==low]
        if len(q):print("down to %d px: %d trips of %d, %.0f steps | miss px median %.1f, 75%% %.0f, sideways %.1f | within 5 px %.2f, within 10 px %.2f | chance median %.0f, within 10 px %.2f"%(low,len(q),24,q[:,3].mean(),np.median(q[:,1]),np.percentile(q[:,1],75),np.median(q[:,2]),(q[:,1]<5).mean(),(q[:,1]<10).mean(),np.median(q[:,4]),(q[:,4]<10).mean()))
    print("LOOPDONE")
