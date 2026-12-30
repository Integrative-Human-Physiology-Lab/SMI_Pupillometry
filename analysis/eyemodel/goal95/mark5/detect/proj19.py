# project the fixed 3D clump (shape from frames 1-11 + 40, never saw 19) into frame 19: only the lid moves (turn + penalised slide). Every order-preserving match; left-out lash predicted.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib,itertools
with contextlib.redirect_stdout(io.StringIO()):
    from joint3d2 import *
F={str(l["line"]):rs(np.array(l["pts"])-[900,0],120) for l in json.load(open("lines.json"))["lines"] if l.get("view")=="clip2_f19"}
def mot(X,c,n=60):
    fn=lambda m:np.concatenate([(lambda p:np.r_[near(p,F[b]).ravel(),.5*near(F[b][::8],p).ravel()])(place(x,m)) for x,b in zip(X,c)]+[4*m[3:]])
    b=None
    for t in((-.1,.15) if n>20 else (0,)):
        s=LS(fn,np.r_[t,0,0,0,0,0],loss="soft_l1",f_scale=3,max_nfev=n);b=s if b is None or s.cost<b.cost else b
    return b
for v_,file in(("shape v1","detect/joint3d_v1.json"),("shape v2","detect/joint3d_v2.json")):
    h=np.array(json.load(open(file))["h"]);hh=lambda q:np.clip(q[0]*(1-v)+q[1]*v+4*v*(1-v)*q[2],-.5,12)
    X={n:lift(L[n],hh(h[i]))[0] for i,n in enumerate(nm)}
    for S_ in(["64","65","66","67","68","71"],["65","66","67","68","71"]):
        R=sorted([(mot([X[n] for n in S_],c,12).cost,c) for c in itertools.combinations([str(i) for i in range(33,42)],len(S_))])[:10];T=[]
        for _,c in R:
            e=[]
            for k in range(len(S_)):
                s=mot([X[n] for i,n in enumerate(S_) if i!=k],[b for i,b in enumerate(c) if i!=k]);p=place(X[S_[k]],s.x);q=F[c[k]];e.append((np.hypot(*near(p,q).T).mean()+np.hypot(*near(q[::5],p).T).mean())/2)
            s=mot([X[n] for n in S_],c);T.append((np.mean(e),c,np.round(e,1).tolist(),round(float(np.degrees(np.linalg.norm(s.x[:3]))),1),round(float(np.linalg.norm(s.x[3:])),1)))
        T.sort(key=lambda r:r[0]);print(v_,S_);[print("  %.1f px"%r[0],*r[1:]) for r in T[:4]]
