# how far above its known place must a lamp be to throw traced lashes onto lines 1-3? lines cover y 510-665; lash heights 0-10 mm
import warnings;warnings.filterwarnings("ignore")
from c2cast import *
f=42625;NM=["Line 1","Line 2","Line 3"];US=[0,5,10,15,20,25,30,40,50]
def cost(p,P,q,u,lamp):
    s=castH(P,hh(q),u,lamp)
    if np.isnan(s).any():return 99.
    return np.hypot(*(p[:,None]-rs(s,60)[None]).transpose(2,0,1)).min(1).mean()
for lamp in("near","temporal"):
    for u in US:
        o=[]
        for n in NM:
            b=[]
            for l,d in S2.items():
                P=d[f]
                if np.hypot(*np.diff(P,axis=0).T).sum()<30:continue
                r=DE(lambda q:cost(LN[n],P,q,u,lamp)+.05*abs(q[2]),[(0,8),(0,10),(-2,2)],maxiter=25,popsize=7,seed=0,polish=False);b.append((round(float(r.fun),1),l,r.x.round(1).tolist()))
            b.sort(key=lambda t:t[0]);o.append(b[:3])
        print(lamp,"+%d mm"%u,"|",*[n+": "+", ".join("%s %.1fpx %s"%(t[1],t[0],t[2]) for t in b)+" |" for n,b in zip(NM,o)],flush=True)
