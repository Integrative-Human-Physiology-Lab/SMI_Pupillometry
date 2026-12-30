# open-eye frames 5..17 only (no contact with the lower lid). Three long lines: 66 (lower edge + tip), 71 = A, 72 = B, each a free smooth 3D curve; one lid motion per frame, frame 11 = reference.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
_p=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/joint3.py").read().split("u=np.linspace(0,1,40)")[0]
with contextlib.redirect_stdout(io.StringIO()):exec(_p)
from scipy.special import comb
TB=json.load(open("detect/triback.json"));FR=list(range(5,18));REF_=11;FM=[f for f in FR if f!=REF_];A=["66","71","72"]
O={(f,"66"):rs(Q[f,"66"],40) for f in FR};O.update({(f,a):rs(np.array(TB[k][str(f)]),40) for k,a in(("A","71"),("B","72")) for f in FR})
u=np.linspace(0,1,50);BZ=np.array([comb(4,k)*u**k*(1-u)**(4-k) for k in range(5)]).T
def d2c(q,p):   # traced points to the projected curve (as line segments)
    a=p[:-1];b=p[1:]-a;t=np.clip(((q[:,None]-a[None])*b[None]).sum(2)/((b**2).sum(1)[None]+1e-9),0,1);e=a[None]+t[...,None]*b[None]-q[:,None];return e[np.arange(len(q)),(e**2).sum(2).argmin(1)]
def lam(q,h0,h1):v_=np.linspace(0,1,len(q));return np.linalg.lstsq(BZ[np.linspace(0,49,len(q)).round().astype(int)],lift(q,h0*(1-v_)+h1*v_)[0],rcond=None)[0]
def fit(hide=(),eye=False,h=(1.5,5)):
    nC=15*len(A);C0=np.concatenate([lam(O[REF_,a],*( (.05,.05) if eye else h)).ravel() for a in A])
    mo=lambda z,f:np.zeros(6) if f==REF_ else z[nC+6*FM.index(f):nC+6*FM.index(f)+6]
    def fun(z):
        o=[]
        for i,a in enumerate(A):
            C=z[15*i:15*i+15].reshape(5,3);X=BZ@C;o.append(1.*np.diff(C,2,axis=0).ravel());r=np.linalg.norm(X-T,axis=1)-12
            o.append((20*(r-.05) if eye else 4*np.minimum(r,0)))   # on the eye (control) or never inside it
            for f in FR:
                if (f,a) in hide:continue
                p=place(X,mo(z,f));o.append(d2c(O[f,a][::2],p).ravel())
                if a=="66" and f in(14,15,16):o.append(p[-1]-O[f,a][-1])
                if a!="66" and f==REF_:o.append(.3*(p[0]-O[f,a][0]));o.append(.3*(p[-1]-O[f,a][-1]))
        for f in FM:o.append(4*mo(z,f)[3:])
        return np.concatenate(o)
    s=LS(fun,np.r_[C0,np.concatenate([np.r_[[.25 if f>12 else 0],np.zeros(5)] for f in FM])],loss="soft_l1",f_scale=3,max_nfev=50);z=s.x
    X={a:BZ@z[15*i:15*i+15].reshape(5,3) for i,a in enumerate(A)};return X,(lambda f:mo(z,f)),s.cost
err=lambda X,mo,f,a:round(float(np.hypot(*d2c(O[f,a],place(X[a],mo(f))).T).mean()),1)
def flat(hide_a,f):
    c=O[REF_,"66"].mean(0);mv=lambda m,q:q+m[:2]*10+((q-c)/100)@np.reshape(m[2:],(2,2)).T;L_=[a for a in A if a!=hide_a]
    r=LS(lambda m:np.concatenate([d2c(O[f,a][::2],mv(m,O[REF_,a])).ravel() for a in L_]+[.05*m[2:]]),np.r_[(O[f,"66"].mean(0)-c)/10,0,0,0,0],loss="soft_l1",f_scale=3);return round(float(np.hypot(*d2c(O[f,hide_a],mv(r.x,O[REF_,hide_a])).T).mean()),1)
if __name__=="__main__":
    best=None
    for h in((1.5,5),(1.5,2.5),(3,8)):
        r=fit(h=h);print("start",h,"cost %.0f"%r[2],flush=True);best=(r,h) if best is None or r[2]<best[0][2] else best
    (X,mo,c),h=best
    for a in A:print("all in",a,{f:err(X,mo,f,a) for f in FR},"height mm",(np.linalg.norm(X[a]-T,axis=1)-12)[[0,25,49]].round(1).tolist())
    print("turn",{f:round(float(np.degrees(np.linalg.norm(mo(f)[:3]))),1) for f in FM},"slide",{f:round(float(np.linalg.norm(mo(f)[3:])),1) for f in FM},flush=True)
    json.dump(dict(X={a:v_.tolist() for a,v_ in X.items()},M={str(f):mo(f).tolist() for f in FR}),open("detect/open3d.json","w"))
    HF=(13,14,15,16,17);S={"stiff 3D":[],"on the eye":[],"flat move":[]}
    for a in A:
        for lab,k in(("stiff 3D",{}),("on the eye",dict(eye=True))):
            r=fit(hide={(f,a) for f in HF},h=h,**k);e=[err(r[0],r[1],f,a) for f in HF];S[lab].append(np.mean(e));print("hidden",a,"in 13-17:",lab,e,flush=True)
        e=[flat(a,f) for f in HF];S["flat move"].append(np.mean(e));print("hidden",a,"in 13-17: flat move",e,flush=True)
    print("mean",{k:round(float(np.mean(v_)),1) for k,v_ in S.items()})
    R=[];zz=1.9
    for f in(7,11,13,16):
        y0,x0=(450,430) if f<12 else (380,430);b=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),8)[y0:y0+260,x0:x0+340],None,fx=zz,fy=zz,interpolation=2);w=b.copy()
        for a in A:cv2.polylines(w,[((place(X[a],mo(f))-[x0,y0]+.5)*zz).astype(np.int32)],0,{"66":(230,120,255),"71":(120,230,120),"72":(80,220,255)}[a],2,16)
        cv2.putText(b,"frame %d"%f,(6,22),0,.7,(80,255,255),2);R.append(np.hstack([b,w]))
    cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[:2]),np.hstack(R[2:])]))
