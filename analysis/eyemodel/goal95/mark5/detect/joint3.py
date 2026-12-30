# all 7 lashes, one lid motion per frame, frames 1-17 + 40. Lash 66 = free smooth 3D curve incl. the upturned tip (tip end pinned in 14-16); the others as in v2. Then project into frame 19 (never used).
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib,itertools
with contextlib.redirect_stdout(io.StringIO()):
    from joint3d2 import *
    from feat import im
import cv2
from scipy.special import comb
ed={l["frame"]-42608:np.array(l["pts"])-[900,0] for l in json.load(open("lines.json"))["lines"] if l.get("edge")}
def retrace(f):   # column-wise best path on the curve network, starting on the old trace, slope limited
    n=cv2.GaussianBlur(cv2.imread(f"v/ucs/{42608+f}.png",0).astype(np.float32)/255,(0,0),1.2);q=Q[f,"66"];x0=int(q[-1,0]-45);xs=np.arange(x0,x0+66,2);i=np.abs(q[:,0]-x0)+(q[:,1]<q[:,1].max()-60)*99;y0=q[i.argmin(),1];ys=np.arange(int(y0)-18,int(y0)+19);C=n[np.ix_(ys,xs)];D=np.full(C.shape,-9.);D[18]=0;B=np.zeros(C.shape,int)
    for k in range(1,len(xs)):
        for j in range(len(ys)):
            a=np.arange(max(j-1,0),min(j+2,len(ys)));w=D[a,k-1]-.05*np.abs(a-j);B[j,k]=a[w.argmax()];D[j,k]=w.max()+C[j,k]
    j=D[:,-1].argmax();p=[]
    for k in range(len(xs)-1,-1,-1):p.append((xs[k],ys[j]));j=B[j,k]
    return np.vstack([q[:max(i.argmin()-2,3)],cv2.GaussianBlur(np.array(p[::-1],np.float64),(1,5),1.2)]),float(np.mean([n[y,x] for x,y in p]))
for f in range(6,11):
    q,s=retrace(f);Q[f,"66"]=rs(q,160);print("tip retraced in",f,"ends",q[-1].round().tolist(),"network %.2f"%s)
for f in range(12,18):Q[f,"66"]=rs(ed[f],160)
u=np.linspace(0,1,40);BZ=np.array([comb(4,k)*u**k*(1-u)**(4-k) for k in range(5)]).T
F=sorted({f for f,_ in Q if f<=17 or f==40});FM=[f for f in F if f!=40];n=len(FM);oth=[i for i in range(7) if i!=2]
S2=json.load(open("detect/joint3d_v2.json"));h=np.array(S2["h"]);X0=P3(h[2],2);C0=np.linalg.lstsq(BZ,np.c_[[np.interp(u,np.linspace(0,1,nK),X0[:,k]) for k in range(3)]].T,rcond=None)[0]
def shape(z):return {nm[i]:(BZ@z[18:33].reshape(5,3) if i==2 else P3(z[3*oth.index(i):3*oth.index(i)+3],i)) for i in range(7)}
def res66(p,f):
    q=Q[f,"66"];r=[near(q[::6],p).ravel()]
    if f<=11 or f==40:r.append(.5*(p[0]-q[0]))
    if f in(14,15,16):r.append(1.5*(p[-1]-q[-1]))
    return np.concatenate(r)
def fun(z):
    X=shape(z);o=[]
    for f in F:
        m=np.zeros(6) if f==40 else z[33+6*FM.index(f):39+6*FM.index(f)]
        for i,a in enumerate(nm):
            if (f,a) in Q:o.append(res66(place(X[a],m),f) if a=="66" else rv(place(X[a],m),f,i))
        o.append(4*m[3:])
    hh=z[:18].reshape(6,3);C=z[18:33].reshape(5,3);return np.concatenate(o+[1.5*np.r_[hh[:,0]-1.5,(hh[:,1]-3)*.3,hh[:,2]*.7],1.2*np.diff(C,2,axis=0).ravel()])
z0=np.r_[h[oth].ravel(),C0.ravel(),np.concatenate([S2["M"].get(str(f),(np.array(S2["M"]["11"])+[.3 if f>=13 else .1,0,0,0,0,0]).tolist()) for f in FM])]
s=LS(fun,z0,loss="soft_l1",f_scale=3,max_nfev=45);z=s.x;X=shape(z);mo=lambda f:np.zeros(6) if f==40 else z[33+6*FM.index(f):39+6*FM.index(f)]
e66={f:round(float(np.hypot(*near(Q[f,"66"][::6],place(X["66"],mo(f))).T).mean()),1) for f in F};eo={f:round(float(np.mean([er(place(X[a],mo(f)),f,i) for i,a in enumerate(nm) if a!="66" and (f,a) in Q])),1) for f in F if f<12 or f==40}
print("cost %.0f -> %.0f"%(2*0+.5*np.sum(fun(z0)**2),s.cost));print("66 px",e66);print("others px",eo);print("66 length mm %.1f"%np.linalg.norm(np.diff(X["66"],axis=0),axis=1).sum(),"heights",z[:18].reshape(6,3).round(1).tolist())
print("turn",{f:round(float(np.degrees(np.linalg.norm(mo(f)[:3]))),1) for f in FM},"slide",{f:round(float(np.linalg.norm(mo(f)[3:])),1) for f in FM},flush=True)
json.dump(dict(X={a:v_.tolist() for a,v_ in X.items()},M={str(f):mo(f).tolist() for f in F}),open("detect/joint3.json","w"))
F9={str(l["line"]):rs(np.array(l["pts"])-[900,0],120) for l in json.load(open("lines.json"))["lines"] if l.get("view")=="clip2_f19"}
pr=lambda a,p,b:np.r_[near(F9[b][::8],p).ravel()] if a=="66" else np.r_[near(p,F9[b]).ravel(),.5*near(F9[b][::8],p).ravel()]
def mot(A,c,k):
    b=None
    for t in((-.1,.15) if k>20 else (0,)):
        r=LS(lambda m:np.concatenate([pr(a,place(X[a],m),x) for a,x in zip(A,c)]+[4*m[3:]]),np.r_[t,0,0,0,0,0],loss="soft_l1",f_scale=3,max_nfev=k);b=r if b is None or r.cost<b.cost else b
    return b
for A in(["64","65","66","67","68","71"],["65","66","67","68","71"]):
    R=sorted([(mot(A,c,12).cost,c) for c in itertools.combinations([str(i) for i in range(33,42)],len(A))])[:10];T=[]
    for _,c in R:
        e=[]
        for k in range(len(A)):r=mot([a for a in A if a!=A[k]],[b for i,b in enumerate(c) if i!=k],60);p=place(X[A[k]],r.x);e.append(np.hypot(*near(F9[c[k]][::5],p).T).mean())
        r=mot(A,c,60);T.append((np.mean(e),c,np.round(e,1).tolist(),round(float(np.degrees(np.linalg.norm(r.x[:3]))),1),round(float(np.linalg.norm(r.x[3:])),1),r.cost.round()))
    T.sort(key=lambda r:r[0]);print("frame 19",A);[print("  %.1f px"%r[0],*r[1:]) for r in T[:5]]
R=[];zz=1.9
for f in(7,9,16,40):
    y0,x0=(560,440) if f==40 else (450,430) if f<12 else (340,430);b=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),8)[y0:y0+230,x0:x0+340],None,fx=zz,fy=zz,interpolation=2);w=b.copy();cv2.polylines(w,[((Q[f,"66"]-[x0,y0]+.5)*zz).astype(np.int32)],0,(80,220,255),2,16)
    for a in nm:cv2.polylines(w,[((place(X[a],mo(f))-[x0,y0]+.5)*zz).astype(np.int32)],0,(230,120,255) if a=="66" else (255,170,70),1,16)
    cv2.putText(b,"frame %d"%f,(6,22),0,.7,(80,255,255),2);R.append(np.hstack([b,w]))
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[:2]),np.hstack(R[2:])]))
