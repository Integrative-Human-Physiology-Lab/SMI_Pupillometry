"""How much does the lid TURN and how much does it SLIDE on our own clips? One number K = degrees of turn per mm of lid drop: 0 = pure slide, 4.3 = pure turn about the eyeball (old lid3d.py), ~2.1 = median of 24 real eyes (lid_edge3d.py).
Same lines, same frames for every K; score = share of the carried lash points that land within 3 px of a parallel found line. Control: lashes mirrored left-right. Also the free old model and the flat sheet.
python run.py tracker/lidslide_test.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lid3d import *
import time
R0=12+LID;KS=(0,1,2.1,3.2,4.3,6)
c0=EYE-[0,0,R0];sg=np.sign(((c0-EYE)@Ro.from_rotvec([.01,0,0]).as_matrix().T+EYE-c0)[1])     # sign of y when m[0] grows
def full(z,K):d,yaw,roll,sx=z;k=np.radians(K);return np.array([k*d,yaw,roll,sx,sg*(d-R0*k*d)])   # d = mm the edge moves (same direction as growing m[0])
SDZ=np.array([20.,.06,.06,.5])
def poseK(X,dd,L0,f,K,gates=(14,9,6,4)):
    best=None;lr=lambda z:(lambda q:(q[:,1]-topx(f,q[:,0]))/3.)(proj(movem(L0,full(z,K))))
    for yaw in(-.07,-.035,0,.035,.07):
        s=LS(lambda u:np.r_[lr(np.array([u[0],yaw,u[1],0])),u/[20,.1]],[0,0.]);z=np.array([s.x[0],yaw,s.x[1],0])
        for g in gates:
            for _ in range(3):
                p=proj(movem(X,full(z,K)));q=p.reshape(-1,2);A,T,_,kd=dd;dq,i=kd.query(q,k=4);t=rt.dirs(p).reshape(-1,2);vv=np.abs((T[i]*t[:,None]).sum(-1));j=(dq+40*(1-vv)).argmin(1);r=np.arange(len(q));i=i[r,j];n=np.c_[-T[i][:,1],T[i][:,0]];e=((A[i]-q)*n).sum(1);k=(dq[r,j]<g*1.6)&(np.abs(e)<g)&(vv[r,j]>(.85 if g>8 else .92))
                if k.sum()<20:break
                J=np.zeros((len(e),4));l0=lr(z);JL=np.zeros((len(l0),4))
                for a,h in enumerate((1e-3,1e-4,1e-4,1e-3)):zz=z.copy();zz[a]+=h;J[:,a]=((proj(movem(X,full(zz,K))).reshape(-1,2)-q)*n).sum(1)/h;JL[:,a]=(lr(zz)-l0)/h
                w=np.exp(-e**2/(2*(g*.6)**2))*k;z=z+np.linalg.solve((J*w[:,None]).T@J+JL.T@JL*2+np.diag(1/SDZ**2),(J*w[:,None]).T@e-JL.T@l0*2-z/SDZ**2)
        sc=share(proj(movem(X,full(z,K))),dd)
        if best is None or sc>best[0]:best=(sc,z)
    return best
def mirror(P,f):Q=P.copy();Q[...,0]=786-Q[...,0];Q[...,1]+=topx(f,P[...,0]*0+Q[...,0])-topx(f,786-Q[...,0]);return Q
if __name__=="__main__":
    t0=time.time();rows=[];skip={4,13}           # clips 5 and 14: known bad pictures
    for c,ff in rt.FF.items():
        if c in skip:continue
        n=[len(S.C[f]) for f in ff];a=int(np.argmax(n[:18]));fa=ff[a];LA=lashes(fa);P=np.array([p for p,_ in LA]);X=np.array([raise_(p,s,(A0,0)) for p,s in LA]);Pm=mirror(P,fa);Xm=np.array([raise_(*dist(p,fa),(A0,0)) for p in Pm]);L0=lidline(fa)
        for b in range(0,len(ff),2):
            if b==a or n[b]<8:continue
            fb=ff[b];dd=tree([rt.res(np.asarray(q["pts"],float),NP) for q in S.C[fb]]);mv=abs(S.H[fb]-S.H[fa])
            rows.append([c+1,b+1,mv]+[poseK(X,dd,L0,fb,K)[0] for K in KS]+[poseK(Xm,dd,L0,fb,K)[0] for K in(0,2.1,4.3)]+[pose3(X,dd,L0,fb)[0],share(rt.ap(flat(P,dd,fa,fb),P),dd)])
        print("clip",c+1,"ref frame",a+1,n[a],"lines, targets",sum(r[0]==c+1 for r in rows),"%.0f s"%(time.time()-t0),flush=True)
    A=np.array(rows,float);np.savez(os.path.join(os.environ["LASH_DATA"],"lidslide_test.npz"),rows=A,KS=KS)
    print("lid moved      n | "+" ".join("K=%-4s"%k for k in KS)+"| mirrored K0  K2.1  K4.3 | old free 3D | flat")
    for lo,hi in((0,15),(15,50),(50,110),(110,999)):
        k=(A[:,2]>=lo)&(A[:,2]<hi)
        if k.any():m=np.nanmean(A[k,3:],0);print("%3d-%3d px %4d | "%(lo,hi,k.sum())+" ".join("%.3f "%v for v in m[:6])+"| "+" ".join("%.3f"%v for v in m[6:9])+" | %.3f | %.3f"%tuple(m[9:]))
    k=A[:,2]>=50;cl=np.unique(A[k,0]);d=np.array([np.nanmean(A[k&(A[:,0]==c)][:,3:],0) for c in cl]);print("moved 50+ px, per clip best K:",{int(c):KS[int(np.argmax(v[:6]))] for c,v in zip(cl,d)});print("K 2.1 better than 4.3 in %d of %d clips; better than flat in %d"%((d[:,2]>d[:,4]).sum(),len(cl),(d[:,2]>d[:,10]).sum()))
