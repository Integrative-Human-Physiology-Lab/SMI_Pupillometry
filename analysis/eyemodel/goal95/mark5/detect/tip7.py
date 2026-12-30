# ONE stiff 3D curve for the group's lower edge (66), frames 1-11, 40 and the confirmed upturned tip in 13-17.
# Lid motion: one shared hinge axis through the eye centre, one angle per frame, small slide (mm, penalised). Control: tip mirrored to bend down.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from joint3d import *
    from feat import im
import cv2
from scipy.ndimage import map_coordinates as mc
P0=np.array(json.load(open("detect/tip16.json"))["marks"][0]["pts"])-[900,0]
def E(f):
    n=cv2.imread(f"v/ucs/{42608+f}.png",0).astype(np.float32)/255;a=cv2.GaussianBlur(np.log(np.minimum(im(42608+f),170).astype(np.float32)+8),(0,0),1.5);return cv2.GaussianBlur(n,(0,0),1.5)-.8*(a-cv2.GaussianBlur(a,(0,0),14))
c=P0.mean(0);TP={16:rs(P0,30)}
def carry(f,q):   # shift + rotation + scale from the neighbour frame
    e=E(f);g=lambda m:(q-q.mean(0))@np.array([[np.cos(m[2]),-np.sin(m[2])],[np.sin(m[2]),np.cos(m[2])]]).T*(1+m[3])+q.mean(0)+m[:2]
    s=lambda m:-mc(e,g(m).T[::-1],order=1).mean()+.002*(m[0]**2+m[1]**2)/9+.5*m[2]**2+.5*m[3]**2
    r=DE(s,[(-20,20),(-20,20),(-.25,.25),(-.15,.15)],seed=0,maxiter=80,popsize=12);return g(r.x),-s(r.x)
from scipy.optimize import differential_evolution as DE
for a,b in((15,16),(14,15),(13,14),(17,16)):TP[a],v_=carry(a,TP[b]);print("tip carried to",a,"score %.2f"%v_)
json.dump({k:q.round(2).tolist() for k,q in TP.items()},open("detect/tipfit_tr.json","w"))
from scipy.special import comb
u=np.linspace(0,1,40);BZ=np.array([comb(4,k)*u**k*(1-u)**(4-k) for k in range(5)]).T
def down(q):   # mirror the tip about the straight line through the band before it bends
    q=q.copy();i=int(np.argmax(q[:,1]));a=q[i];d=np.array([1.,.0]);r=q[i:]-a;q[i:]=a+2*np.outer(r@d,d)-r;return q
obs={f:Q[f,"66"] for f in DD}
def fit(tr,label):
    O={**obs,**{f:rs(q,160) for f,q in tr.items()}};F=sorted(O);n=len(F);X0=P3(np.array([1.7,6.5,.1]),2);C0=np.linalg.lstsq(BZ,rs(X0,40) if X0.shape[1]==2 else np.c_[[np.interp(u,np.linspace(0,1,len(X0)),X0[:,k]) for k in range(3)]].T,rcond=None)[0]
    def geo(z,j):
        ax=np.array([1,z[15],z[16]]);ax/=np.linalg.norm(ax);C=z[:15].reshape(5,3);R=Ro.from_rotvec(ax*z[17+j]).as_matrix();return proj((BZ@C-T)@R.T+T+z[17+n+3*j:20+n+3*j])
    def fun(z):
        o=[]
        for j,f in enumerate(F):
            p=geo(z,j);q=O[f];d=near(q[::5],p)   # every traced point must lie on the lash
            o+=[d.ravel(),.5*(p[0]-q[0]) if f<13 or f==40 else np.zeros(2),1.5*z[17+n+3*j:20+n+3*j]]
            if f==40:o.append([2*z[17+j]*50])
        C=z[:15].reshape(5,3);o.append(1.2*np.diff(C,2,axis=0).ravel());L_=np.linalg.norm(np.diff(BZ@C,axis=0),axis=1).sum();o.append([3*max(L_-14,0)]);return np.concatenate([np.ravel(a) for a in o])
    best=None
    for t in(.3,-.3):
        z=np.r_[C0.ravel(),0,0,[0 if f==40 else (t if f>=13 else .15) for f in F],np.zeros(3*n)];s=LS(fun,z,loss="soft_l1",f_scale=3,max_nfev=80);best=s if best is None or s.cost<best.cost else best
    z=best.x;e={f:round(float(np.hypot(*near(O[f][::5],geo(z,j)).T).mean()),1) for j,f in enumerate(F)};C=z[:15].reshape(5,3)
    print("\n"+label,"cost %.0f"%best.cost,"\n px",e,"\n mean old frames %.1f tip frames %.1f"%(np.mean([v for f,v in e.items() if f<13 or f==40]),np.mean([v for f,v in e.items() if 13<=f<40] or [np.nan])),"\n length mm %.1f"%np.linalg.norm(np.diff(BZ@C,axis=0),axis=1).sum(),"\n angle deg",{f:round(float(np.degrees(z[17+j])),1) for j,f in enumerate(F)},"\n slide mm",{f:round(float(np.linalg.norm(z[17+n+3*j:20+n+3*j])),1) for j,f in enumerate(F)},flush=True)
    return {f:geo(z,j) for j,f in enumerate(F)},O
G,O=fit({f:TP[f] for f in range(13,18)},"UPTURNED TIP (real)");G2,O2=fit({f:down(TP[f]) for f in range(13,18)},"TIP BENT DOWN (control)")
# prediction test: continuation of the lower edge past the traced end, frames 5..11, on the curve network and in the picture
R=[]
for f in range(5,12):
    n=cv2.GaussianBlur(cv2.imread(f"v/ucs/{42608+f}.png",0).astype(np.float32)/255,(0,0),1.5);o=[]
    a=cv2.GaussianBlur(np.log(np.minimum(im(42608+f),170).astype(np.float32)+8),(0,0),1.3)
    for g in(G,G2):
        q=rs(g[f],200);x1=O[f][-1,0]-(8 if f else 0);k=(q[:,0]>x1)&(q[:,0]<x1+60);p=q[k]
        s=lambda j,I:mc(I,[p[:,1]+j,p[:,0]],order=1);o.append((s(0,n).mean(),((s(-9,a)+s(9,a))/2-s(0,a)).mean()) if len(p)>5 else (np.nan,)*2)
    best=max(range(-16,17,2),key=lambda j:mc(n,[(lambda p:p[:,1]+j)(rs(G[f],200)[(rs(G[f],200)[:,0]>x1)&(rs(G[f],200)[:,0]<x1+60)]),rs(G[f],200)[(rs(G[f],200)[:,0]>x1)&(rs(G[f],200)[:,0]<x1+60)][:,0]],order=1).mean())
    print("frame",f,"traced end",O[f][-1].round().tolist(),"| network: upturned %.2f bent down %.2f | darkness: %.3f %.3f | best vertical offset of the upturned one %d px"%(o[0][0],o[1][0],o[0][1],o[1][1],best))
z=3
for f in(7,9):
    x0,y0=520,540;T=[]
    for p in(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),cv2.imread(f"v/ucs/{42608+f}.png",0)):
        u=cv2.resize(cv2.cvtColor(p,8)[y0:y0+130,x0:x0+200],None,fx=z,fy=z,interpolation=2);e=u.copy()
        for q,c_ in((G2[f],(90,90,255)),(G[f],(230,120,255)),(O[f],(80,220,255))):cv2.polylines(e,[((q-[x0,y0]+.5)*z).astype(np.int32)],0,c_,1,16)
        T+=[u,e]
    cv2.putText(T[0],"frame %d"%f,(6,22),0,.7,(80,255,255),2);R.append(np.vstack([np.hstack(T[:2]),np.hstack(T[2:])]))
cv2.imwrite("nets/chk.png",np.vstack(R))
