# turn + slide (6 numbers per frame, same as the flat move). Fair test: in each frame the motion is fitted on 4 lashes and the 5th is predicted. Heights come from the OTHER frames only. Last 15 % of 66 and 68 ignored
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from rigid import *
N=["64","65","66","67","68"];FR=[1,3,4,5,6,7];cutn={"66","68"};L={n:rs(D[2][n]) for n in N};keep={n:(u<=.85 if n in cutn else u<=1) for n in N}
HH=lambda h:np.clip(h[0]*(1-u)+h[1]*u+4*u*(1-u)*h[2],-.5,12)
def pstiff(h,m,n):X,_=lift(L[n],HH(h));c=np.array([0,0,-13.])+T;return proj((X-T)@Ro.from_rotvec(m[:3]).as_matrix().T+T+m[3:])
def pflat(m,n):q=L[n];c=np.array([540,740]);return q+np.c_[(q-c)/100,np.ones(25)]@np.reshape(m,(2,3)).T
Q={(f,n):rs(D[f][n],200) for f in FR for n in N}
def rr(P,f,n):
    d=P[:,None]-Q[f,n][None];i=(d**2).sum(2).argmin(1);r=d[np.arange(25),i]*keep[n][:,None]
    e=P[0]-Q[f,n][0];return np.r_[r.ravel(),.5*e]
er=lambda P,f,n:float(np.hypot(*(lambda d:d[np.arange(25),(d**2).sum(2).argmin(1)])(P[:,None]-Q[f,n][None])[keep[n]].T).mean())
ls=lambda fn,z:LS(fn,z,loss="soft_l1",f_scale=3,max_nfev=80)
def heights(frames,sg):   # joint fit of heights + motions; sg = -1: heights mirrored through the eye surface is impossible, so control = lashes forced flat on eye
    best=None
    for h0 in((1.5,2,0),(1.5,5,0)):
        def fun(z):
            h=z[:15].reshape(5,3);o=[rr(pstiff(h[i],z[15+6*j:21+6*j],n),f,n) for j,f in enumerate(frames) for i,n in enumerate(N)];M=z[15:].reshape(-1,6);return np.concatenate(o+[1.5*np.r_[h[:,0]-1.5,(h[:,1]-3)*.3,h[:,2]*.7],4*M[:,3:].ravel()])
        z0=np.r_[list(h0)*5,np.concatenate([[(-.2 if f==1 else .15 if f==3 else .3),0,0,0,0,0] for f in frames])];s=ls(fun,z0)
        if best is None or s.cost<best.cost:best=s
    return best.x[:15].reshape(5,3),best.x[15:].reshape(-1,6)
def loo(f,h):
    a=[];b=[];c=[]
    for k,n in enumerate(N):
        tr=[i for i in range(5) if i!=k]
        def go(hh):
            s=min((ls(lambda m:np.concatenate([rr(pstiff(hh[i],m,N[i]),f,N[i]) for i in tr]+[4*m[3:]]),np.r_[t,0,0,0,0,0]) for t in((-.25,) if f==1 else (.15,.35))),key=lambda s:s.cost);return er(pstiff(hh[k],s.x,n),f,n)
        a.append(go(h));b.append(go(np.zeros((5,3))+.01));s=ls(lambda m:np.concatenate([rr(pflat(m,N[i]),f,N[i]) for i in tr]),np.zeros(6));c.append(er(pflat(s.x,n),f,n))
    return a,b,c
h,M=heights(FR,1);print("all frames together: heights root/tip/bulge",{n:x.round(1).tolist() for n,x in zip(N,h)});print("turn deg",np.degrees(np.linalg.norm(M[:,:3],axis=1)).round(1),"slide mm",np.linalg.norm(M[:,3:],axis=1).round(2));print("fit px per frame",[round(float(np.mean([er(pstiff(h[i],M[j],n),f,n) for i,n in enumerate(N)])),1) for j,f in enumerate(FR)],flush=True)
if __name__!="__main__":FR_=[]
else:FR_=FR
S=[]
for f in FR_:
    hh,_=heights([g for g in FR if (g!=f if f in(1,3) else g in(1,3))],1);a,b,c=loo(f,hh);S.append([np.mean(a),np.mean(b),np.mean(c)]);print("frame %d, left-out lash: stiff off the eye %.1f | stiff on the eye %.1f | flat %.1f px   per lash stiff %s flat %s"%(f,*S[-1],np.round(a,1).tolist(),np.round(c,1).tolist()),flush=True)
if S:print("mean",np.mean(S,0).round(1))
