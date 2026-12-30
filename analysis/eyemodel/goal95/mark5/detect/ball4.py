# old against corrected ball centre: (1) which lash heights give the K shadow Valentin approved; (2) K + trident lid motion, all heights free but one per lash root / tip, half the frames held out
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import kt5 as K5,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):import kt5_3d as M
from kt5 import *
from scipy.optimize import least_squares
F=M.F;pos,rt,fw=M.pos,M.rt,M.fw;C0=np.array(GE["T"][4],float);cx=lambda C:M.proj(C[None])[0]
C1=C0.copy()
for _ in range(5):C1[0]+=(cx(C1)[0]-942)/57.4*(1 if cx(C1+[.1,0,0])[0]<cx(C1)[0] else -1)
print("ball centre raw px old",cx(C0).round(),"new",cx(C1).round(),"mm",C0.round(2),C1.round(2))
def setC(C):
    GE["T"][4]=list(C);M.C[:]=C
# (1) K shadow lines saved by Valentin, frame 42718
J=json.load(open("marks.json"))["fit_clumpA_42718"];SL=[np.array(l,float) for l in J["lines"]]
KG=[np.array(q,float) for f_ in(42718,) for q in [np.array(h["p"]) for h in json.load(open("_test/k_42718.json"))["g"]]];KG=[q+([900,0] if q[:,0].max()<900 else 0) for q in KG];print("K lines",len(KG),"saved shadows",len(SL),[len(q) for q in KG][:5],[len(q) for q in SL][:5])
bx=box(KG);U=[bx(q) for q in KG]
def hm(p,u):return np.maximum(0,p[0]+(p[1]-p[0])*u[:,1]+4*u[:,1]*(1-u[:,1])*p[2]+(u[:,0]-.5)*p[3])
A=np.vstack(SL)
for nm,C in(("old",C0),("new",C1)):
    setC(C)
    def res(p):
        c=np.vstack([cast(q,hm(p,u),p[4],"near") for q,u in zip(KG,U)]);c=c[np.isfinite(c).all(1)]
        if len(c)<20:return np.full(len(A),60.)
        return np.minimum(np.hypot(*(A[:,None]-c[None]).transpose(2,0,1)).min(1),60)
    best=min((least_squares(res,s,bounds=([0,0,-3,-4,-20],[8,12,5,4,20]),diff_step=.02,loss="soft_l1",f_scale=4) for s in([1.4,4,0,0,-1],[.8,7.9,-2.5,-3.1,-1],[1.4,2.5,.5,0,3])),key=lambda r:r.cost);p=best.x;print(nm,"ball | K shadow reproduced to %.1f px"%np.sqrt(np.mean(res(p)**2)),"| root %.1f tip %.1f bulge %.1f tilt %.1f lamp %+.1f"%tuple(p))
    q=least_squares(lambda z:res(np.r_[1.36,z]),[4,0,0,0],bounds=([0,-3,-4,-20],[12,5,4,20]),diff_step=.02,loss="soft_l1",f_scale=4).x;print("    root fixed at 1.36: %.1f px"%np.sqrt(np.mean(res(np.r_[1.36,q])**2)),q.round(1))
# (2) lid motion
fr=sorted(M.O);tr,te=fr[::2],fr[1::2];k0,t0=M.O[M.f0];uk=M.kb(k0)[:,1];ut=M.tb(t0)[:,1]
def pose(C,X,Y,ax,f,p0):
    r=lambda p:np.r_[(M.proj((X-C)@M.rot(ax,p[0]).T+C)+[p[1],0]-M.O[f][0]).ravel()/np.sqrt(len(X)),(M.proj((Y-C)@M.rot(ax,p[0]).T+C)+[p[1],0]-M.O[f][1]).ravel()/np.sqrt(len(Y)),p[1]/20]
    s=least_squares(r,p0,x_scale=[.02,2],max_nfev=25);return np.sqrt(np.mean(r(s.x)[:-1]**2)*(len(X)+len(Y))/(len(X)+len(Y))*len(r(s.x)[:-1])/4),s.x
for nm,C in(("old",C0),("new",C1)):
    setC(C);O={}
    def tot(p,S):
        h=lambda a,b,u:np.maximum(a+(b-a)*u,.05);X=M.lift(k0,h(1.36,p[0],uk));Y=M.lift(t0,h(1.36,p[1],ut))
        if not(np.isfinite(X).all() and np.isfinite(Y).all()):return 99.
        return float(np.sqrt(np.mean([pose(C,X,Y,np.array([1,p[2],p[3]]),f,[0,0])[0]**2 for f in S])))
    from scipy.optimize import minimize
    r=min((minimize(tot,s,args=(tr[::3],),method="Nelder-Mead",options=dict(maxfev=90,xatol=.05,fatol=.02)) for s in([3,3,0,0],[5,2,0,0])),key=lambda r:r.fun);print(nm,"ball | lid motion: K tip %.1f trident tip %.1f axis %.2f %.2f | fitted frames %.1f px, frames left out %.1f px"%(*r.x,r.fun,tot(r.x,te[::2])),flush=True)
