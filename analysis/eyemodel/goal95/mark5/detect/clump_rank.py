# clump_fit.py unchanged, many more wrong placements. RULE (written before the run): score = honest pick (light chosen on the two fitted frames, scored on the third, mean of 3). p = (1 + fakes >= real) / (1 + fakes) over ALL fakes: shifts, mirrored, mirrored + shifts. Supported if p <= .05.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import area_fit as A
SH=[s for a in(25,40,55,70,85,100,115) for s in(a,-a)];C0=dict(A.SHIFT);A.SHIFT.clear()
import clump_fit as C
import numpy as np,pickle
from multiprocessing import Pool
IDS={0:("real",0,0)};n=10
for s in SH:IDS[n]=("shift",s,0);n+=1
for s in(0,30,-30,60,-60,90,-90,115,-115,45,-45,75):IDS[n]=("mirror",s,1);n+=1
_LA=A.LA;BASE={f:{h:[q.copy() for q in v] for h,v in _LA[f].items()} for f in A.FR}
def place(i):
    k,s,m=IDS[i]
    for f in A.FR:
        c=np.mean([w[0][:,0].mean() for w in BASE[f].values()])
        for h,v in BASE[f].items():
            for j,q in enumerate(v):p=q.copy();p[:,0]=(2*c-p[:,0] if m else p[:,0])+s;_LA[f][h][j]=p
def job(j):g,i=j;place(i);r=C.cone((g,0));return g,i,r[2],r[3]
if __name__=="__main__":
    G=[("dir",(a,e)) for a in range(-70,1,10) for e in range(0,51,10)]
    with Pool(7) as P:R=P.map(job,[(g,i) for i in IDS for g in G],chunksize=4)
    pickle.dump((IDS,R),open("detect/clump_rank.pkl","wb"));S={}
    for i in IDS:
        Q=[r for r in R if r[1]==i];v=np.array([[q[1] for q in r[2]] for r in Q]);t=[v[int(np.argmax([r[2][k][0] for r in Q])),k] for k in range(3)];S[i]=(np.mean(t),v.mean(1).max(),np.sort(v.mean(1))[-5:].mean(),max(np.mean(r[3]) for r in Q),t)
    for k,n in((0,"honest pick"),(1,"best light on unseen"),(2,"best 5"),(3,"fitted")):
        x=np.array([S[i][k] for i in IDS if i]);print("%-22s real %.2f | fakes median %.2f, 90th %.2f, max %.2f | p = %.3f"%(n,S[0][k],np.median(x),np.percentile(x,90),x.max(),(1+(x>=S[0][k]).sum())/(1+len(x))))
    print("by placement (honest pick):"," ".join("%s%+d:%.2f"%(IDS[i][0][0],IDS[i][1],S[i][0]) for i in sorted(IDS,key=lambda i:-S[i][0])))
