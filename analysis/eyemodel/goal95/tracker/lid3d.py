"""3D lid for the tracker: lid = shell turning about the eyeball centre (+ small slide), lash = its tracked line lifted off the eyeball. height above the eyeball = LID + a*s + b*s^2, s = mm from the lash line along the lash; a, b per lash (later: Kalman). swappable: the tracker only needs where(lash, pose).
two-frame test: python run.py tracker/lid3d.py clip refframe frame   (frames counted from 1)"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from hair3d import *
A0=.35
def topx(f,x):t=np.asarray(S.K.TOP[f],float);s=np.polyfit(np.arange(60),t[:60],1)[0];return np.where(x<0,t[0]+s*x,np.interp(x,np.arange(787),t[:787]))
def dist(P,f):     # mm from the lash line, along the lash (upper end starts at its drop below the line)
    P=np.asarray(P,float);P=P if P[0,1]-topx(f,P[0,0])<=P[-1,1]-topx(f,P[-1,0]) else P[::-1];d=max(0,(P[0,1]-topx(f,P[0,0]))*.8);return P,(d+np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))])/60
def raise_(P,s,ab):return lift(P,np.clip(LID+ab[0]*s+ab[1]*s*s,.05,9.))
def movem(X,m):    # many lashes: X (n,k,3) one pose
    return (X-EYE)@Ro.from_rotvec(m[:3]).as_matrix().T+EYE+np.r_[m[3:5],0]
def lidline(f):x=np.linspace(40,740,15);return lift(np.c_[x,topx(f,x)],np.full(15,LID))
def tree(D):A=np.concatenate(D);return A,np.concatenate([rt.dirs(q) for q in D]),np.repeat(np.arange(len(D)),[len(q) for q in D]),cKDTree(A)
def near(p,dd):    # nearest PARALLEL found point: offset across, distance, ok
    A,T,_,kd=dd;t=rt.dirs(p).reshape(-1,2);q=p.reshape(-1,2);d,i=kd.query(q,k=4);v=np.abs((T[i]*t[:,None]).sum(-1));j=(d+40*(1-v)).argmin(1);r=np.arange(len(q));i=i[r,j];n=np.c_[-T[i][:,1],T[i][:,0]];return ((A[i]-q)*n).sum(1),d[r,j],v[r,j]
def share(p,dd,g=3.):
    e,d,v=near(p,dd);q=p.reshape(-1,2);k=(q[:,0]>0)&(q[:,0]<787)&(q[:,1]>0)&(q[:,1]<1080);return ((np.abs(e)<g)&(d<g*2)&(v>.92))[k].mean() if k.sum()>8 else np.nan
SD=np.array([.25,.06,.06,.3,.3])      # rad, rad, rad, mm, mm: lid mostly turns up-down
def pose3(X,dd,L0,f,m0=None,gates=(14,9,6,4)):
    x=np.linspace(40,740,15);best=None;W=lambda m:proj(movem(L0,m));lr=lambda m:(lambda q:(q[:,1]-topx(f,q[:,0]))/3.)(W(m))
    for yaw in((-.07,-.045,-.022,0,.022,.045,.07) if m0 is None else (0,)):
        s=LS(lambda z:np.r_[lr(np.array([z[0],yaw,z[1],0,0])),z/[.5,.1]],[0,0.] if m0 is None else m0[[0,2]]);m=np.array([s.x[0],yaw,s.x[1],0,0]) if m0 is None else m0.copy()
        for g in gates:
            for _ in range(3):
                p=proj(movem(X,m));e,d,v=near(p,dd);k=(d<g*1.6)&(np.abs(e)<g)&(v>(.85 if g>8 else .92))
                if k.sum()<20:break
                J=np.zeros((len(e),5));h=1e-4;t=None
                A,T,_,kd=dd;q=p.reshape(-1,2);dq,i=kd.query(q,k=4);vv=np.abs((T[i]*rt.dirs(p).reshape(-1,2)[:,None]).sum(-1));j=(dq+40*(1-vv)).argmin(1);i=i[np.arange(len(q)),j];n=np.c_[-T[i][:,1],T[i][:,0]];l0=lr(m);JL=np.zeros((len(l0),5))
                for a in range(5):mm=m.copy();mm[a]+=h;J[:,a]=((proj(movem(X,mm)).reshape(-1,2)-q)*n).sum(1)/h;JL[:,a]=(lr(mm)-l0)/h
                w=np.exp(-e**2/(2*(g*.6)**2))*k;Ht=(J*w[:,None]).T@J+JL.T@JL*2+np.diag(1/SD**2);b=(J*w[:,None]).T@e-JL.T@l0*2-m/SD**2;m=m+np.linalg.solve(Ht,b)
        p=proj(movem(X,m));sc=share(p,dd)
        if best is None or sc>best[0]:best=(sc,m)
    return best
def flat(P,dd8,a,b):return max((rt.lay(P,dd8,rt.mv(a,b,np.array([u,e,l])),np.ones(len(P)),(14,9,6,5)) for u in range(-60,61,15) for e in(-.2,0,.2) for l in(-.25,0,.25)),key=lambda r:r[1])[0]
def lashes(f,skip=()):
    o=[]
    for q in S.C[f]:p,s=dist(rt.res(np.asarray(q["pts"],float),NP),f);o.append((p,s))
    return o
if __name__=="__main__":
    c,a,b=int(sys.argv[1])-1,int(sys.argv[2])-1,int(sys.argv[3])-1;fa,fb=rt.FF[c][a],rt.FF[c][b];LA=lashes(fa);P=np.array([p for p,_ in LA]);D=[rt.res(np.asarray(q["pts"],float),NP) for q in S.C[fb]];dd=tree(D);L0=lidline(fa);print("clip",c+1,"frame",a+1,"-> frame",b+1,"| lid",round(S.H[fa]),"->",round(S.H[fb]),"px |",len(P),"lines ->",len(D))
    import time
    for A in(0,.2,.35,.5,.8):
        X=np.array([raise_(p,s,(A,0)) for p,s in LA]);t=time.time();sc,m=pose3(X,dd,L0,fb);print("3D lid, rise %.2f mm per mm: on a line within 3 px %.2f | turn down %.1f, sideways %.1f, roll %.1f deg, slide %.2f %.2f mm | %.0f ms (7 starts)"%(A,sc,*np.degrees(m[:3]),*m[3:],1e3*(time.time()-t)))
    M=flat(P,dd,fa,fb);print("flat: %.2f"%share(rt.ap(M,P),dd));PM=P.copy();PM[...,0]=786-PM[...,0];PM[...,1]+=topx(fa,PM[...,0])-topx(fa,786-PM[...,0]);XM=np.array([raise_(*dist(p,fa),(A0,0)) for p in PM]);print("control, lashes mirrored left-right: 3D %.2f, flat %.2f"%(pose3(XM,dd,L0,fb)[0],share(rt.ap(flat(PM,dd,fa,fb),PM),dd)))
