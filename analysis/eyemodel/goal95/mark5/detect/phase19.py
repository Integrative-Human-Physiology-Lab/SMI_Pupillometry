import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from link19 import *
from feat import im
import cv2
S1=json.load(open("detect/f1c.json"));S2=json.load(open("detect/f2c.json"))["42610"];print("frame 1 has",list(S1),"frame 2 has",list(S2))
for t,S in(("frame 1",S1),("frame 2",S2)):
    S={k:np.array(v) for k,v in S.items()};n5=[n for n in("64","65","66","67","68","71") if n in S];R=[]
    for c in itertools.combinations([str(i) for i in range(33,42)],len(n5)):
        pr=list(zip(n5,c));s,mv=fit(S,pr,1);R.append((s.cost,pr))
    R.sort(key=lambda r:r[0]);T=[]
    for _,pr in R[:14]:
        l=loo(S,pr);s,mv=fit(S,pr,0);J=np.eye(2)+s.x[2:].reshape(2,2)/100;T.append((*l,[b for _,b in pr],J.round(2).tolist(),(s.x[:2]*10).round().tolist()))
    T.sort(key=lambda r:r[0]);print("from",t,n5);[print("  %.1f px"%r[0],r[2],r[1],"warp",r[3],"shift",r[4]) for r in T[:5]]
R=[]
for f,y0,S in((1,None,S1),(2,None,S2),(19,None,F)):
    P=np.vstack([np.array(v) for v in S.values()]);x0,y0=380,int(np.array(S["66"] if "66" in S else S["38"])[:,1].mean()-115);T=[]
    for k,p in enumerate((cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),cv2.imread(f"v/lashnet/{42608+f}.png",0))):
        u=cv2.resize(cv2.cvtColor(p,8)[y0:y0+230,x0:x0+407],None,fx=2.4,fy=2.4,interpolation=2)
        if k:
            for n,q in S.items():q=((np.array(q)-[x0,y0]+.5)*2.4).astype(np.int32);cv2.polylines(u,[q],0,(60,160,255),1,16);cv2.putText(u,n,tuple(int(a) for a in q[-1]),0,.55,(80,255,80),1,16)
        T.append(u)
    cv2.putText(T[0],"frame %d"%f,(6,26),0,.9,(80,255,255),2);R.append(np.hstack(T))
cv2.imwrite("nets/chk.png",np.vstack(R))
