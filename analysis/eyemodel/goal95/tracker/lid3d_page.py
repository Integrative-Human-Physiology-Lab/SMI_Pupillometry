"""3D lid as a follower on the review page (8773): the lashes found in open frame 12, lifted to 3D, carried to every frame by the 3D lid alone. bright = lies on a line found in that frame. run after REVIEW/mk_inventory.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lidpatch import *
O=os.environ["LASH_DATA"]+"/centreline/review/data.json";D=json.load(open(O));N="3D lid carries the lashes of frame 12";V={};L={};r1=lambda q:[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q]
for c,F in (rt.FF.items() if isinstance(rt.FF,dict) else enumerate(rt.FF)):
    fa=F[11];LA=[(p,s) for p,s in lashes(fa) if np.hypot(*np.diff(p,axis=0).T).sum()>25];LA.sort(key=lambda q:q[0][:,0].mean());X=np.array([raise_(p,s,(A0,0)) for p,s in LA]);L0=lidline(fa);V[str(c)]={};L[str(c)]={};H=[]
    for f in F:
        dd=tree([rt.res(np.asarray(q["pts"],float),NP) for q in S.C[f]]) if len(S.C[f]) else None
        if dd is None:V[str(c)][str(f)]=[None]*len(LA);L[str(c)][str(f)]=[0]*len(LA);continue
        sc,m=pose3(X,dd,L0,f);p=proj(movem(X,m));e,d,v=near(p,dd);on=((np.abs(e)<3)&(d<6)&(v>.92)).reshape(len(LA),-1).mean(1)>=.5;V[str(c)][str(f)]=[r1(q) for q in p];L[str(c)][str(f)]=[int(o) for o in on];H.append(on.mean())
    H=np.array(H);print("clip",c+1,len(LA),"lashes | on a found line: open %.2f, blink %.2f, after %.2f"%(H[:20].mean(),H[21:28].mean(),H[32:].mean()),flush=True)
D["versions"]={N:V,**{k:v for k,v in D["versions"].items() if k!=N}};D["live"]={N:L,**{k:v for k,v in D["live"].items() if k!=N}};json.dump(D,open(O,"w"));print("written")
