# why does the stiff clip-5 fit miss by 8-9 px? error per frame, for lid motions of growing freedom; and what a flat (2D) motion of the tracked lines leaves over
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):import kt5_3d as M
from kt5 import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
C=np.array([-2.27,-.49,0]);M.C[:]=C;k0,t0=M.O[M.f0];uk,ut=M.kb(k0)[:,1],M.tb(t0)[:,1];X0=np.vstack([k0,t0]);w=np.r_[np.full(len(k0),1/len(k0)),np.full(len(t0),1/len(t0))]/2
rms=lambda d:np.sqrt((w*(d**2).sum(1)).sum())
def P3(tk,tt):return np.vstack([M.lift(k0,1.36+(tk-1.36)*uk),M.lift(t0,1.36+(tt-1.36)*ut)])
def go(X,Y,mode):
    n={"turn":2,"turn+tilt":4,"stiff body":6}[mode]
    def f(p,full=False):
        a=np.r_[p[0],0,0] if n==2 else p[:3];s=np.r_[p[1],0,0] if n==2 else np.r_[p[3],0,0] if n==4 else p[3:6];d=M.proj((X-C)@Ro.from_rotvec(a).as_matrix().T+C+s)-Y
        return rms(d) if full else np.r_[(d*np.sqrt(w)[:,None]).ravel(),.05*s]
    r=least_squares(f,np.zeros(n),x_scale=np.r_[np.full(n-(3 if n==6 else 1),.02),np.full(3 if n==6 else 1,.1)],max_nfev=80);return f(r.x,True),r.x
print("frame | moved px K, T | flat: shift, shift+turn, any straight stretch | 3D tips 3: turn only, free turn, stiff body")
A=[]
for f in sorted(M.O):
    Y=np.vstack(M.O[f]);mk,mt=[np.abs(a-b).mean(0).round(0).tolist() for a,b in zip(M.O[f],(k0,t0))]
    s=rms(X0+((Y-X0)*w[:,None]).sum(0)-Y);c0,c1=(X0*w[:,None]).sum(0),(Y*w[:,None]).sum(0);U,_,Vt=np.linalg.svd(((X0-c0)*w[:,None]).T@(Y-c1));e=rms((X0-c0)@(U@Vt)+c1-Y);B=np.c_[X0,np.ones(len(X0))];q=np.sqrt(w)[:,None];af=rms(B@np.linalg.lstsq(B*q,Y*q,rcond=None)[0]-Y)
    d=[go(P3(3,3),Y,m) for m in("turn","turn+tilt","stiff body")];A.append([s,e,af]+[v[0] for v in d]);print(f-42699,mk,mt,"| %.1f %.1f %.1f | %.1f %.1f %.1f"%tuple(A[-1]),"turn deg",np.degrees(d[0][1][0]).round(1),"stiff",np.degrees(d[2][1][:3]).round(0).tolist(),d[2][1][3:].round(1).tolist())
print("rms all frames",np.sqrt(np.mean(np.square(A),0)).round(1))
for tk in(2,3,5,8):print("K tip",tk,"| trident tip 2,3,5,8, stiff body:",[round(float(np.sqrt(np.mean([go(P3(tk,tt),np.vstack(M.O[f]),"stiff body")[0]**2 for f in sorted(M.O)[::2]]))),1) for tt in(2,3,5,8)])
