# stiff clip-5 fit again, only with points that sit on a visible lash in that frame (line evidence there well above the same place moved sideways)
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):import kt5_3d as M
from kt5 import *
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation as Ro
C=np.array([-2.27,-.49,0]);M.C[:]=C;k0,t0=M.O[M.f0];uk,ut=M.kb(k0)[:,1],M.tb(t0)[:,1];X0=np.vstack([k0,t0]);nk=len(k0);u=np.r_[uk,ut];isk=np.arange(len(X0))<nk;V={}
for f in sorted(M.O):
    E=cv2.GaussianBlur(M.ev(f),(0,0),2);P=np.vstack(M.O[f])-[900,0];v=lambda dx:map_coordinates(E,[P[:,1],P[:,0]+dx],order=1);V[f]=v(0)>.12+np.median([v(d) for d in(-45,-30,-20,20,30,45)],0)
FR=sorted(M.O);print("visible share by frame: top third / rest",[(f-42699,round(V[f][u<.33].mean(),1),round(V[f][u>=.33].mean(),1)) for f in FR[::3]])
def P3(p):return np.vstack([M.lift(k0,np.maximum(1.36+(p[0]-1.36)*uk+4*uk*(1-uk)*p[1],.05)),M.lift(t0,np.maximum(1.36+(p[2]-1.36)*ut+4*ut*(1-ut)*p[3],.05))])
def go(X,f,cap,ev=None):
    m=V[f]&V[M.f0];Y=np.vstack(M.O[f]);w=np.where(isk,1/max(1,(m&isk).sum()),1/max(1,(m&~isk).sum()))*m/2
    def g(p,full=False):
        d=M.proj((X-C)@Ro.from_rotvec(p[:3]).as_matrix().T+C+p[3:])-Y
        return np.sqrt((w*(d**2).sum(1)).sum()) if full else np.r_[(d*np.sqrt(w)[:,None]).ravel(),.02*p[3:]]
    r=least_squares(g,np.zeros(6),bounds=(-np.r_[1,1,1,cap,cap,cap],np.r_[1,1,1,cap,cap,cap]),x_scale=np.r_[.02,.02,.02,.1,.1,.1],max_nfev=60);return g(r.x,True),r.x
tot=lambda p,F,cap:float(np.sqrt(np.mean([go(P3(p),f,cap)[0]**2 for f in F])))
from scipy.optimize import minimize
tr,te=FR[::4],FR[2::4]
for cap in(1.5,4):
    B=[]
    for s in([3,0,3,0],[6,0,6,0],[3,1,6,1]):
        r=minimize(tot,s,args=(tr,cap),method="Nelder-Mead",options=dict(maxfev=110,xatol=.05,fatol=.02,initial_simplex=np.array([s]+[np.add(s,1.2*np.eye(4)[i]) for i in range(4)])));B.append((round(r.fun,2),round(tot(r.x,te,cap),2),r.x.round(1).tolist()))
    print("slide up to",cap,"mm | fitted px, left-out px, [K tip, K bulge, trident tip, trident bulge]:",*B,sep="\n   ",flush=True)
    p=min(B)[2];print("   per frame",[(f-42699,round(e,1),np.degrees(x[:3]).round(0).tolist(),x[3:].round(1).tolist()) for f in FR[::4] for e,x in[go(P3(p),f,cap)]])
