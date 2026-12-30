# stiff lashes on a lid that turns about the eye centre. Reference frame 2. Unknown: each lash's height above the eye (root, tip, bulge) and one rotation (3 numbers) per other frame.
# Compare with the flat move (affine, 6 numbers per frame) and with the same rotation but lashes lying ON the eye (heights 0..). Test: heights from frames 2+3 only, then predict frame 1, and the reverse
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import json,numpy as np
from scipy.optimize import least_squares as LS
from scipy.spatial.transform import Rotation as Ro
g=json.load(open("geom.json"));T=np.array(g["T"][1],float);pos,fw,rt,up=[np.array(g[k],float) for k in("pos","fwd","rt","up")];W,H,F_,R_=g["W"],g["H"],g["F"],g["R"]
def lift(p,h):   # crop px -> 3D point at height h above the eye sphere
    sx=W-1-(p[:,0]+900-235);sy=H-p[:,1];d=fw+rt*((sx-W/2)/F_)[:,None]+up*((sy-H/2)/F_)[:,None];d/=np.linalg.norm(d,axis=1)[:,None];o=pos-T;B=d@o;r=R_+h;q=B*B-o@o+r*r;return pos+d*(-B-np.sqrt(np.maximum(q,1e-9)))[:,None],q
def proj(X):
    c=X-pos;z=c@fw;return np.c_[W-1-(W/2+F_*(c@rt)/z)+235-900,H-(H/2+F_*(c@up)/z)]
def rs(q,n=25):
    q=np.array(q,float);s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.linspace(0,s[-1],n);return np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])]
D={1:json.load(open("detect/f1c.json")),2:json.load(open("detect/f2c.json"))["42610"],3:json.load(open("detect/f3c.json"))["42611"]};C3=json.load(open("detect/f3c.json"));[D.__setitem__(k,C3[str(42608+k)]) for k in(4,5,6,7)]
u=np.linspace(0,1,25)
def dist(P,Q):   # signed-free residual: vector from each predicted point to the nearest point of the traced curve
    Q=rs(Q,200);d=P[:,None]-Q[None];i=(d**2).sum(2).argmin(1);return d[np.arange(len(P)),i]
def resid(P,Q,ends):
    r=dist(P,Q);o=[r.ravel()]
    b=dist(rs(Q),P if len(P)>60 else rs(P,200));o.append(.5*b.ravel())   # both ways, so length counts
    return np.concatenate(o)
def model(N,frames,mode):
    L={n:rs(D[2][n]) for n in N};nh=0 if mode=="flat" else (3*len(N) if mode=="stiff" else 0)
    def hs(x,i):return np.clip(x[3*i]*(1-u)+x[3*i+1]*u+4*u*(1-u)*x[3*i+2],-.5,12) if mode=="stiff" else np.full(25,.01)
    def pred(x,j,i,n):
        if mode=="flat":M=x[6*j:6*j+6].reshape(2,3);q=L[n];c=np.array([540,740]);return q+np.c_[(q-c)/100,np.ones(25)]@M.T
        X,_=lift(L[n],hs(x,i));return proj((X-T)@Ro.from_rotvec(x[nh+3*j:nh+3*j+3]).as_matrix().T+T)
    return pred,nh,hs
def fit(N,frames,mode,x0h=None,fixh=False,lam=.3):
    pred,nh,hs=model(N,frames,mode);npf=6 if mode=="flat" else 3;best=None
    for sx in((0,) if mode=="flat" else (-.15,.15,.3)):
        for hh in((0,) if mode!="stiff" else ((1.5,2,0),(1.5,5,0),(1.,3,1.)) if x0h is None else (0,)):
            h0=[] if mode!="stiff" else (list(hh)*len(N) if x0h is None else list(x0h));r0=np.zeros(npf*len(frames))
            if mode!="flat":r0[0::3]=[sx*(1 if f>2 else -1) for f in frames]
            def fun(z):
                x=np.r_[h0,z] if fixh else z;o=[resid(pred(x,j,i,n),D[f][n],0) for j,f in enumerate(frames) for i,n in enumerate(N)]
                if mode=="stiff" and not fixh:h=x[:nh].reshape(-1,3);o.append(lam*np.r_[(h[:,0]-1.5),(h[:,1]-3)*.3,h[:,2]*.7]*5)
                return np.concatenate(o)
            z0=r0 if fixh else np.r_[h0,r0]
            try:s=LS(fun,z0,loss="soft_l1",f_scale=3,max_nfev=120)
            except Exception as e:continue
            x=np.r_[h0,s.x] if fixh else s.x
            if best is None or s.cost<best[0]:best=(s.cost,x)
    x=best[1];E={f:{n:round(float(np.hypot(*dist(pred(x,j,i,n),D[f][n]).T).mean()),1) for i,n in enumerate(N)} for j,f in enumerate(frames)};tip={f:{n:round(float(np.hypot(*(pred(x,j,i,n)[-1]-np.array(D[f][n][-1])))),1) for i,n in enumerate(N)} for j,f in enumerate(frames)};return x,E,tip,pred
if __name__=="__main__":
    N=["64","65","66","67","68"];m=lambda E:round(float(np.mean(list(E.values()))),1)
    for mode in("flat","on the eye","stiff"):
        x,E,t,_=fit(N,(1,3),mode);print("%-11s fitted to 1 and 3: line error"%mode,{f:m(E[f]) for f in E},"tip error",{f:m(t[f]) for f in t})
        if mode=="stiff":X=x
    print("heights root/tip/bulge mm:",{n:X[3*i:3*i+3].round(1).tolist() for i,n in enumerate(N)});k=X[15:].reshape(-1,3);print("turn degrees frame 2->1, 2->3:",np.degrees(k).round(1).tolist(),"size",np.degrees(np.linalg.norm(k,axis=1)).round(1))
    for a,b in((3,1),(1,3)):
        x,E,t,_=fit(N,(a,),"stiff");y,E2,t2,_=fit(N,(b,),"stiff",x0h=x[:15],fixh=True);w=fit(N,(b,),"flat");o=fit(N,(b,),"on the eye");print("heights from frames 2+%d, frame %d with 3 numbers: line %.1f tip %.1f | flat, 6 numbers fitted there: line %.1f tip %.1f | on the eye, 3 numbers: line %.1f tip %.1f"%(a,b,m(E2[b]),m(t2[b]),m(w[1][b]),m(w[2][b]),m(o[1][b]),m(o[2][b])),E2[b])
    y,E,t,_=fit(N,(4,5,6,7),"stiff",x0h=X[:15],fixh=True);print("frames 4-7, heights fixed: line",{f:m(E[f]) for f in E},"tip",{f:m(t[f]) for f in t});w=fit(N,(4,5,6,7),"flat");print("   flat, 6 numbers each: line",{f:m(w[1][f]) for f in w[1]},"tip",{f:m(w[2][f]) for f in w[2]})
