# round 2+: known = 22 + accepted candidates. evidence = same vote per opening, but counted against each place's own surroundings, and hairs linked with a high start / low follow threshold. noise level from scrambled openings
import sys,pickle
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_missing.py").read().split("def pieces(")[0]
s=s.replace("known=np.zeros","CN=[np.asarray(c,float) for c in pickle.load(open('detect/lash_cand.pkl','rb'))]\nknown=np.zeros").replace("for c in C];dk=","for c in C+CN];dk=")
exec(s)
from scipy.ndimage import gaussian_filter1d as gf
sh2=[tuple(g.integers(8,20,2)*g.choice([-1,1],2)) for _ in range(ne)];NB_=votes(b,sh2);bd=np.zeros((H,W),bool);bd[8:-8,8:-8]=1
def find(V,VV,hi_,lo_,far=2.6):
    P=V.max(0);m=(P>=lo_)&(dk>far)&bd;sk=skeletonize(m);l=label(sk,connectivity=2);o=[]
    for q in regionprops(l):
        yx=q.coords;v=P[yx[:,0],yx[:,1]]
        if len(yx)<16 or (v>=hi_).sum()<6:continue
        e=yx-yx.mean(0);d=np.linalg.svd(e,full_matrices=False)[2][0];x=yx[np.argsort(e@d)][:,::-1].astype(float);x=gf(x,3,axis=0,mode="nearest");ln=np.hypot(*(x[-1]-x[0]));arc=np.hypot(*np.diff(x,axis=0).T).sum()
        if ln<15 or ln/max(arc,1)<.85:continue
        w=cv2.dilate(VV.max(0),K)[yx[:,0],yx[:,1]];o.append((x+lo,float(v.mean()),float(w.mean()),float(np.interp(0,[0],[0]))))
    return o
print("votes near the fan: real median %.2f, scrambled %.2f"%(np.median(VA.max(0)[dk<25]),np.median(NA.max(0)[dk<25])))
best=None
for hi_,lo_ in((.35,.28),(.30,.24),(.27,.21),(.24,.18)):
    R1=find(VA,VB,hi_,lo_);ok=[q for q in R1 if q[2]>=lo_];N1=find(NA,VB,hi_,lo_);nk=[q for q in N1 if q[2]>=lo_];N2=find(NA,NB_,hi_,lo_);n2=[q for q in N2 if q[2]>=lo_]
    print("start %.2f follow %.2f: new pieces %d, also in half 2 %d (length %d px) | scrambled half 1: %d, passing in real half 2 %d, in scrambled half 2 %d"%(hi_,lo_,len(R1),len(ok),sum(len(q[0]) for q in ok),len(N1),len(nk),len(n2)))
    if len(nk)<=.1*max(len(ok),1):best=(hi_,lo_,ok)
print("taken:",best[:2],len(best[2]));pickle.dump(best,open("detect/lash_round2.pkl","wb"));ok=best[2]
import random
h=62200;X=np.concatenate(OUT[h]["X"]);c=np.linalg.lstsq(np.c_[A,np.ones(len(A))],X,rcond=None)[0];I=cv2.createCLAHE(3,(6,6)).apply(cv2.imread(f"fresh2/{h}.png",0));x0,y0=(X.min(0)-40).astype(int).clip(0);Z=2.6;B=cv2.cvtColor(cv2.resize(I[y0:y0+330,x0:x0+560],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);O=B.copy();dr=lambda x,col:cv2.polylines(O,[(((np.c_[x,np.ones(len(x))]@c)-[x0,y0])*Z*8).round().astype(np.int32)],False,col,1,cv2.LINE_AA,3)
[dr(x,(170,170,170)) for x in C];[dr(x,(80,230,80)) for x in CN]
for i,q in enumerate(ok):dr(q[0],(40,220,255))
cv2.imwrite("nets/lash_round2.png",np.vstack([B,O]))
