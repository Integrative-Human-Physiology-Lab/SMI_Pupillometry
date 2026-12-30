# ONE 3D shape for all 7 lashes, one lid motion (turn + slide) per frame, all traced frames at once. Reference = frame 40 (sharp). Held-out tests: leave a whole frame's shape information out, and leave one lash out in that frame
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from rigid import *
import time
nm=["64","65","66","67","68","71","72"];C3=json.load(open("detect/f3c.json"));f40=dict(zip(nm,json.load(open("detect/f40.json")).values()))
DD={1:json.load(open("detect/f1c.json")),2:json.load(open("detect/f2c.json"))["42610"],**{k:C3[str(42608+k)] for k in range(3,12)},40:f40}
nK=16;v=np.linspace(0,1,nK);REF=40;L={n:rs(DD[REF][n],nK) for n in nm};Q={(f,n):rs(DD[f][n],160) for f in DD for n in nm if n in DD[f]}
HH=lambda h:np.clip(h[0]*(1-v)+h[1]*v+4*v*(1-v)*abs(h[2]),-.5,12)
# per lash an extension beyond / shortfall of the reference tip is not fitted: distances only from the model to the trace, plus roots
def P3(h,i):return lift(L[nm[i]],HH(h))[0]
def place(X,m):return proj((X-T)@Ro.from_rotvec(m[:3]).as_matrix().T+T+m[3:])
def near(P,q):d=P[:,None]-q[None];return d[np.arange(len(P)),(d**2).sum(2).argmin(1)]
ker=lambda f,i:np.where(v<=(.8 if nm[i] in("66","68") and f>=3 else 1),1.,0.)[:,None]
def rv(P,f,i):q=Q[f,nm[i]];return np.r_[(near(P,q)*ker(f,i)).ravel(),.5*(P[0]-q[0])]
er=lambda P,f,i:float(np.hypot(*near(P,Q[f,nm[i]])[ker(f,i)[:,0]>0].T).mean())
opt=lambda fn,z,n=60:LS(fn,z,loss="soft_l1",f_scale=3,max_nfev=n)
def motion(h,f,ids,flat=False):
    if flat:
        c=np.array([600,690]);S=[L[nm[i]] for i in ids];s=opt(lambda m:np.concatenate([rv(q+m[:2]*10+((q-c)/100)@np.reshape(m[2:],(2,2)).T,f,i) for q,i in zip(S,ids)]),np.r_[(np.vstack([Q[f,nm[i]] for i in ids]).mean(0)-np.vstack(S).mean(0))/10,0,0,0,0]);return s.x,s.cost
    X=[P3(h[i],i) for i in ids];b=None
    for t in((-.35,) if f<=2 else (0,.2)):
        s=opt(lambda m:np.concatenate([rv(place(x,m),f,i) for x,i in zip(X,ids)]+[4*m[3:]]),np.r_[t,0,0,0,0,0]);b=s if b is None or s.cost<b.cost else b
    return b.x,b.cost
def joint(FR,h,it=4):
    for k in range(it):   # alternate: motions given heights, then all heights and motions together once
        M={f:motion(h,f,[i for i in range(7) if (f,nm[i]) in Q])[0] for f in FR}
    z0=np.r_[h.ravel(),np.concatenate([M[f] for f in FR])]
    def fun(z):
        hh=z[:21].reshape(7,3);X=[P3(hh[i],i) for i in range(7)];o=[]
        for j,f in enumerate(FR):m=z[21+6*j:27+6*j];o+=[rv(place(X[i],m),f,i) for i in range(7) if (f,nm[i]) in Q]+[4*m[3:]]
        return np.concatenate(o+[1.5*np.r_[hh[:,0]-1.5,(hh[:,1]-3)*.3,hh[:,2]*.7]])
    s=opt(fun,z0,40);return s.x[:21].reshape(7,3),{f:s.x[21+6*j:27+6*j] for j,f in enumerate(FR)},s.cost
if __name__=="__main__":
    FR=[f for f in DD if f!=REF];best=None
    for h0 in((1.5,2.5,0),(1.5,5,0)):
        r=joint(FR,np.array([h0]*7,float),1)
        print("start",h0,"cost %.0f"%r[2],flush=True);best=r if best is None or r[2]<best[2] else best
    h,M,_=best;print("heights mm root/tip/bulge",{n:x.round(1).tolist() for n,x in zip(nm,h)});ids=lambda f:[i for i in range(7) if (f,nm[i]) in Q]
    print("px per frame",{f:round(float(np.mean([er(place(P3(h[i],i),M[f]),f,i) for i in ids(f)])),1) for f in FR});print("turn deg",{f:round(float(np.degrees(np.linalg.norm(M[f][:3]))),1) for f in FR},"slide mm",{f:round(float(np.linalg.norm(M[f][3:])),1) for f in FR},flush=True)
    json.dump(dict(h=h.tolist(),M={f:M[f].tolist() for f in FR}),open("detect/joint3d_v2.json","w"));R=[]
    for grp in((1,),(2,),(3,),tuple(range(4,12))):   # shape learned without these frames; motion from 6 lashes; the 7th predicted
        hh,_,_=joint([f for f in FR if f not in grp],h*0+np.array([1.5,4,0]),1)
        for f in (grp if len(grp)==1 else (4,7,11)):
            a=[];b=[];c=[]
            for k in ids(f):
                tr=[i for i in ids(f) if i!=k];a.append(er(place(P3(hh[k],k),motion(hh,f,tr)[0]),f,k));z=np.full((7,3),0)+[.05,.05,0];b.append(er(place(P3(z[k],k),motion(z,f,tr)[0]),f,k));m=motion(None,f,tr,True)[0];q=L[nm[k]];cc=np.array([600,690]);c.append(er(q+m[:2]*10+((q-cc)/100)@np.reshape(m[2:],(2,2)).T,f,k))
            R.append([np.mean(a),np.mean(b),np.mean(c)]);print("frame %2d unseen, left-out lash: 3D %.1f | flat on the eye %.1f | flat move %.1f"%(f,*R[-1]),np.round(a,1).tolist(),flush=True)
    print("mean",np.mean(R,0).round(1))
