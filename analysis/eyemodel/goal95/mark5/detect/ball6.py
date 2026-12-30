# picture test: does the cast shadow of K / trident land on darker streaks? old / new ball, top height free / 1.36. Fitted on every other frame, scored on the rest; control = same shadow moved sideways
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):import kt5_3d as M
from kt5 import *
import boost2 as Bo
from scipy.optimize import differential_evolution
C0=np.array(GE["T"][4],float).copy();cx=lambda C:M.proj(np.array(C)[None])[0,0]
C1=C0.copy();s=(cx(C0+[1,0,0])-cx(C0));C1[0]+=(950-cx(C0))/s;print("centre",C0.round(2),cx(C0).round(),"->",C1.round(2),cx(C1).round())
fr=[f for f in sorted(M.O) if 42709<=f<=42723];k0,t0=M.O[M.f0];UU=[M.kb(k0),M.tb(t0)];S={}
for f in fr:
    r=Bo.make(f);g=np.where(r["b"],np.nan,r["g"]).astype(np.float32);b=r["b"].astype(np.float32);w=1-b;a=np.where(r["b"],0,r["g"]).astype(np.float32)
    B=lambda s:cv2.GaussianBlur(a,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.05)
    S[f]=(100*(B(12)-B(2.5)),r["b"])          # local darkness, percent
print("frames",[f-42699 for f in fr])
def score(p,j,F,dx=0):
    u=UU[j];h=np.maximum(0,p[0]+(p[1]-p[0])*u[:,1]+4*u[:,1]*(1-u[:,1])*p[2]+(u[:,0]-.5)*p[3]);v=[];n=0
    for f in F:
        q=M.O[f][j];c=cast(q,h,p[4],"near");ok=np.isfinite(c).all(1);i=np.round(c[ok]-[900-dx,0]).astype(int);i=i[(i[:,0]>=0)&(i[:,0]<787)&(i[:,1]>=0)&(i[:,1]<1080)];n+=len(q)
        if len(i):
            D,b=S[f];z=~b[i[:,1],i[:,0]];v+=D[i[:,1],i[:,0]][z].tolist()
    c=len(v)/n;return (float(np.mean(v)) if v else 0),c
for j,nm in((0,"K"),(1,"trident")):
    for bn,C in(("old",C0),("new",C1)):
        GE["T"][4]=list(C)
        for rt_ in(None,1.36):
            R=[]
            for sd in(0,1):
                bd=[(.0,3) if rt_ is None else (rt_-1e-6,rt_+1e-6),(1,9),(-3,3),(-4,4),(-6,6)]
                def cost(p):
                    d,c=score(p,j,fr[::2]);return -d*min(1,c/.35)   # at least 35 % of the shadow must be in clear view
                r=differential_evolution(cost,bd,seed=sd,maxiter=35,popsize=10,tol=1e-4,polish=False);p=r.x;d,c=score(p,j,fr[1::2]);ctl=[score(p,j,fr[1::2],dx)[0] for dx in(-60,-40,40,60)];R.append((p.round(1).tolist(),round(d,2),round(c,2),np.round(ctl,2).tolist()))
            print(nm,bn,"top","free" if rt_ is None else "1.36","| settings, darkness % on unseen frames, share in clear view, moved sideways:",*R,sep="\n     ",flush=True)
