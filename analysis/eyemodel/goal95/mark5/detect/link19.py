# which of the frame-19 lashes are our seven? every order-preserving match (skips allowed), left-out-lash error, from frame 40 and from frame 3
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib,itertools
with contextlib.redirect_stdout(io.StringIO()):
    from rigid import *
F={str(l["line"]):rs(np.array(l["pts"])-[900,0]) for l in json.load(open("lines.json"))["lines"] if l.get("view")=="clip2_f19"}
nm=["64","65","66","67","68","71","72"];A40=dict(zip(nm,json.load(open("detect/f40.json")).values()));A3=json.load(open("detect/f3c.json"))["42611"]
def d(P,Q):D=P[:,None]-Q[None];return D[np.arange(len(P)),(D**2).sum(2).argmin(1)]
def fit(S,pr,quick):
    c=np.vstack([S[a] for a,_ in pr]).mean(0);mv=lambda m,q:q+m[:2]*10+((q-c)/100)@np.reshape(m[2:],(2,2)).T
    fn=lambda m:np.concatenate([np.r_[d(mv(m,rs(S[a])),rs(F[b],120)).ravel(),.5*d(rs(F[b]),mv(m,rs(S[a],80))).ravel()] for a,b in pr]+[.03*m[2:]])
    q0=np.r_[(np.vstack([F[b] for _,b in pr]).mean(0)-np.vstack([S[a] for a,_ in pr]).mean(0))/10,0,0,0,0];s=LS(fn,q0,loss="soft_l1",f_scale=3,max_nfev=25 if quick else 80);return s,mv
def loo(S,pr):
    e=[]
    for k in range(len(pr)):
        s,mv=fit(S,[p for i,p in enumerate(pr) if i!=k],0);a,b=pr[k];x=mv(s.x,rs(S[a]));e.append((np.hypot(*d(x,rs(F[b],120)).T).mean()+np.hypot(*d(rs(F[b]),rs(x,120)).T).mean())/2)
    return np.mean(e),np.round(e,1).tolist()
for t,S in(("frame 40",A40),("frame 3",A3)):
    S={k:np.array(v) for k,v in S.items()};n5=["65","66","67","68","71"];R=[]   # five central lashes, any 5 of 33..41 in order
    for c in itertools.combinations([str(i) for i in range(33,42)],5):
        pr=list(zip(n5,c));R.append((fit(S,pr,1)[0].cost,pr))
    R.sort(key=lambda r:r[0]);T=sorted([(*loo(S,pr),[b for _,b in pr]) for _,pr in R[:14]],key=lambda r:r[0])
    print("from",t,"(65 66 67 68 71 ->)");[print("  %.1f px"%r[0],r[2],r[1]) for r in T[:6]]
