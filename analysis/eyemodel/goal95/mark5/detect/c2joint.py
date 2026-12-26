# one lamp height for all three lines; best lash per line, different lashes, left-to-right order kept. near and far version of the nasal lamp
import warnings;warnings.filterwarnings("ignore")
from c2lamp_core import *
import itertools
nz=np.array(g["T"][1])
for lamp in("near","far"):
    for u in((8,12,14,16,18,20,22,24,26,28,32) if lamp=="near" else (20,28,36,44,52,60,70)):
        B={}
        for n in NM:
            for l,d in S2.items():
                P=d[f]
                if np.hypot(*np.diff(P,axis=0).T).sum()<30:continue
                r=DE(lambda q:cost(LN[n],P,q,u,lamp)+.05*abs(q[2]),[(0,8),(0,10),(-2,2)],maxiter=25,popsize=7,seed=0,polish=False);B[n,l]=(r.fun,r.x.round(1).tolist())
        ls=[l for l in S2 if ("Line 1",l) in B];b=sorted((B["Line 1",a][0]+B["Line 2",c][0]+B["Line 3",e][0],a,c,e) for a,c,e in itertools.permutations(ls,3))[:2]
        L=np.array(g["L"][lamp])+[0,u,0]-nz;el=np.degrees(np.arctan2(L[1],np.hypot(L[0],L[2])));print(lamp,"+%d mm = %.0f deg above eye level"%(u,el),[("%.1f px"%(s/3),a,c,e) for s,a,c,e in b],[B[n,l][1] for n,l in zip(NM,b[0][1:])],flush=True)
