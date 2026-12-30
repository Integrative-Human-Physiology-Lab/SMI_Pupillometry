"""Lashes on the measured CURVED lid line instead of the straight line through it (Valentin 2026-12-30). Same exam as exam.py: 30 % of the found lines hidden from the tracker; covered = a tracked lash lies on the hidden line. Saved version = bend None. python run.py tracker/bend_test.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from exam import *
V={"saved (straight line)":{},"curve, lash rides on its root":dict(bend="root"),"curve, every point":dict(bend="point")}
def one(a):
    n,c=a;F=rt.FF[c];dr={f:{i for i,h in enumerate(rt.hid[f]) if h} for f in F};T=C.run(c,dr,**V[n]);TT=C.run(c,**V[n]);v=HF.pic(c,TT);h0=np.median([S.H[f] for f in F[2:14]]);o=[]
    for i,f in enumerate(F):
        if i<4 or not rt.hid[f].any():continue
        P=[t.h[f] for t in T if f in t.h and sum(g!=f for g in t.seen)>=3]
        if len(P)<5:continue
        slow=abs(S.H[f]-S.H[F[i-1]])<=C.FAST;d=S.H[f]-h0;k=0 if i>rt.LOW[c]+4 and slow else 1 if d>60 else 2 if i<rt.LOW[c] else 3
        o.append((k,d,rt.hidden(f,P),np.mean([rt.hidden(f,P,s) for s in rt.SH])))
    return n,c,np.array(o,float),v,len(TT)
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex:X=list(ex.map(one,[(n,c) for n in V for c in sorted(rt.FF)]))
    N=list(V);G={(q[0],q[1]):q for q in X};cs=sorted(rt.FF);nm=("after the blink, slow frames","IN the blink, lid > 1 mm down","before the blink")
    for k in(2,1,0):
        print(nm[k])
        for n in N:
            a=np.concatenate([G[n,c][2] for c in cs]);a=a[a[:,0]==k];m=np.nanmean(a[:,2:],0);print("  %-32s covered %.3f | pushed sideways (chance) %.3f | %d frames"%(n,*m,len(a)),end="")
            if n!=N[0]:
                f=lambda n,c:(lambda a:np.nanmean(a[a[:,0]==k,2]) if (a[:,0]==k).any() else np.nan)(G[n,c][2]);d=np.array([f(n,c)-f(N[0],c) for c in cs]);d=d[np.isfinite(d)];g=np.random.default_rng(0);pm=np.abs((d*g.choice([-1,1],(20000,len(d)))).mean(1));print(" | per blink %+.3f, better %d worse %d of %d, p %.3f"%(d.mean(),(d>0).sum(),(d<0).sum(),len(d),(pm>=abs(d.mean())-1e-12).mean()),end="")
            print()
    a0=np.concatenate([G[N[0],c][2] for c in cs]);print("in the blink, by lid drop px:")
    for lo,hi in((60,150),(150,300),(300,900)):
        print("  %d-%d: "%(lo,hi)+" | ".join("%s %.3f (chance %.3f)"%(n[:12],*(lambda a:np.nanmean(a[(a[:,0]==1)&(a[:,1]>=lo)&(a[:,1]<hi),2:],0))(np.concatenate([G[n,c][2] for c in cs]))) for n in N))
    for n in N:v=np.array(sum([G[n,c][3] for c in cs],[])).reshape(-1,2);print("same lash on both sides of the blink (picture): %-32s itself wins %.3f of %d | lashes %d"%(n,(v[:,0]>v[:,1]).mean(),len(v),sum(G[n,c][4] for c in cs)))
    print("BENDDONE")
