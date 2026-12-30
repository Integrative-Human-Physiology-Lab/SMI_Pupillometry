# Each version gets its best height (h0, h1, bulge) at one of three lamp heights, chosen on even frames, scored on odd frames, against the same shadow moved sideways.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from shadow_score import *
FR=[str(f) for f in range(42612,42620)];D={f:json.load(open(f"_test/grid_{f}.json")) for f in FR};N=[(u,a,b,c) for u in(0,9,18) for a in(1.2,1.5,1.8,2.1,2.4,2.8) for b in(3,3.6,4.2,4.8,5.4,6) for c in(-.9,-.3,.3)]
def sc(f,L,dx=0):
    v=one(f,[[ [z[0]/2,z[1]/2] if z else None for z in q] for q in L],dx);return v.mean() if len(v)>=25 else np.nan
A,B=FR[::2],FR[1::2];res={}
for k in D[FR[0]]:
    S=np.array([[sc(f,D[f][k][i]) for f in A] for i in range(len(N))]);S=np.where(np.isfinite(S).all(1),np.nanmean(np.nan_to_num(S),1),-9)
    for iu,u in enumerate((0,9,18)):
        s=S[iu*108:(iu+1)*108];j=iu*108+int(s.argmax());t=[sc(f,D[f][k][j]) for f in B];c=np.array([[sc(f,D[f][k][j],d) for f in B] for d in SH]);c=np.nanmean(c,1)
        res[f"{k}|{u}"]=dict(up=u,h=N[j][1:],fit=round(float(s.max()),2),test=round(float(np.nanmean(t)),2),moved=round(float(np.nanmean(c)),2),best_moved=round(float(np.nanmax(c)),2))
for k,v in sorted(res.items(),key=lambda q:(q[1]["up"],-q[1]["test"])):print(f"{k:58s}",v)
json.dump(res,open("detect/shadow_fit.json","w"),indent=1)
