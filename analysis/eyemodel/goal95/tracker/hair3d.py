"""3D lashes for the tracker (Valentin 2026-12-30, IDEAS 198). base = mark5/detect/arc.py hair: root, direction (az, el), bend plane (roll), length mm, k0 k1. camera = geom.json (rig). eyeball 12 mm, centre moved sideways to the measured place (raw x ~955, OPEN_QUESTIONS 12-28; the page's own centre, raw 790, ends too early). lid skin where the lashes come out = shell 1.36 mm above the eyeball (measured 1.36 +- 0.3).
root sits ON the lash line (orange), so a lash = place along the line + 6 numbers. lid motion = turn about the eye centre + small slide."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import json
from scipy.optimize import least_squares as LS
from scipy.spatial.transform import Rotation as Ro
g=json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/mark5/geom.json"));pos,fw,rt_,up=(np.array(g[k],float) for k in("pos","fwd","rt","up"));W,H,FO=g["W"],g["H"],g["F"];LID=1.36
def proj(P):c=P-pos;z=c@fw;return np.stack([W-1-(W/2+FO*(c@rt_)/z)+235-900,H-(H/2+FO*(c@up)/z)],-1)
def ray(p):p=np.asarray(p,float);x=W-1-(p[...,0]-235+900)-W/2;y=H-p[...,1]-H/2;d=fw+x[...,None]/FO*rt_+y[...,None]/FO*up;return d/np.linalg.norm(d,axis=-1,keepdims=True)
EYE=np.array(g["T"][1],float)
for _ in range(5):EYE[0]+=(proj(EYE-[0,0,12.])[0]-55)/57.4          # front of the ball at crop x 55 (picture x runs against model x)
def lift(p,h):       # picture point -> 3D at height h above the eyeball, near side; past the visible edge: closest point of the ray
    d=ray(p);o=pos-EYE;b=(d*o).sum(-1);r=12+h;q=b*b-(o@o-r*r);return pos+d*(-b-np.sqrt(np.maximum(q,0)))[...,None]
N=30;U=np.linspace(0,1,N)
def hair(q,top):     # q: root x px/50, az, el, roll, length mm, k0, k1
    x=q[0]*50;X0=lift(np.array([x,np.interp(x,np.arange(-400,787),top)]),LID);t=np.array([np.cos(q[2])*np.sin(q[1]),np.sin(q[2]),-np.cos(q[2])*np.cos(q[1])]);a=np.cross(t,[0,1.,0]);a/=np.linalg.norm(a)+1e-9;b=np.cross(t,a);nn=np.cos(q[3])*a+np.sin(q[3])*b
    th=q[5]*U+q[6]*U*U/2;d=np.cos(th)[:,None]*t+np.sin(th)[:,None]*nn;d=(d[1:]+d[:-1])/2;return X0+np.vstack([np.zeros(3),np.cumsum(d,0)])*q[4]/(N-1)
def longtop(t):      # lash line continued to the left of the picture (roots outside), straight on with its end slope
    s=np.polyfit(np.arange(60),t[:60],1)[0];return np.r_[t[0]+s*np.arange(-400,0)*.5,t[:787]]
def d2c(q,p):a=p[:-1];b=p[1:]-a;t=np.clip(((q[:,None]-a[None])*b[None]).sum(2)/((b**2).sum(1)[None]+1e-9),0,1);e=a[None]+t[...,None]*b[None]-q[:,None];return e[np.arange(len(q)),(e**2).sum(2).argmin(1)]
def move(X,m):return (X-EYE)@Ro.from_rotvec(m[:3]).as_matrix().T+EYE+m[3:]
def fit1(Q,top,seeds=8,seed=0,L0=7.):   # one lash, one frame: Q = found points (px), several solutions = keep all versions
    Q=np.asarray(Q,float);B=[];tq=np.interp(Q[:,0],np.arange(-400,787),top);k=np.argsort(Q[:,1]-tq);r0=Q[k[:max(3,len(k)//10)]].mean(0);e0=Q[k[-max(3,len(k)//10):]].mean(0)
    def fun(q):
        X=hair(q,top);p=proj(X);h=np.linalg.norm(X-EYE,axis=1)-12;m=q[5]+q[6]/2
        return np.concatenate([d2c(Q,p).ravel()*np.sqrt(30/len(Q)),6*np.minimum(h,0)[::3],[.5*(q[4]-L0),5*max(0,abs(m)-1.3),6*min(0,q[5]),6*min(0,q[5]+q[6]),.15*(np.hypot(*(p[0]-r0))/10),.05*np.hypot(*(p[-1]-e0))]])
    r=np.random.default_rng(seed)
    for _ in range(seeds):
        x=r0[0]+r.uniform(-60,20);A=lift(np.array([[x,np.interp(x,np.arange(-400,787),top)],e0]),np.array([LID,r.uniform(1,5)]));d=A[1]-A[0];L=np.linalg.norm(d);d/=L;s=LS(fun,[x/50,np.arctan2(d[0],-d[2]),np.arcsin(np.clip(d[1],-1,1)),r.uniform(-3.1,3.1),np.clip(L,3,10),.4,.2],loss="soft_l1",f_scale=2,max_nfev=80,x_scale="jac");B.append((s.cost,s.x))
    return sorted(B,key=lambda b:b[0])
if __name__=="__main__":       # known answer first: planted hairs, one view, then the same hair seen with the lid 32 px lower
    print("eye centre",EYE.round(2),"front of ball at crop",proj(EYE-[0,0,12.]).round(0),"px per mm",round(FO/np.linalg.norm(EYE-[0,0,12.]-pos),1));F=rt.FF[0];top=longtop(np.asarray(S.K.TOP[F[0]],float));print("lift and back, px:",np.abs(proj(lift(np.array([[100.,300],[600,450]]),1.4))-[[100.,300],[600,450]]).max().round(3));r=np.random.default_rng(1);E=[]
    for i in range(12):
        q=np.array([r.uniform(1,12),r.uniform(-.6,.6),r.uniform(-1.0,.1),r.uniform(-3,3),r.uniform(5,9),r.uniform(.2,.7),r.uniform(0,.4)]);X=hair(q,top);p=proj(X)
        if (np.linalg.norm(X-EYE,axis=1)<12).any():continue
        Q=p[8:]+r.normal(0,.5,(N-8,2));B=fit1(Q,top,6,i);Y=hair(B[0][1],top);m=np.array([.045,0,0,0,0,0]);E.append((np.hypot(*d2c(p,proj(Y)).T).mean(),np.hypot(*d2c(proj(move(X,m)),proj(move(Y,m))).T).mean(),np.abs((np.linalg.norm(X-EYE,axis=1)-np.linalg.norm(Y-EYE,axis=1))[-1]),np.hypot(*(proj(move(X,m))-p).T).mean()))
    E=np.array(E);print("planted, one view (%d hairs): same frame %.2f px | lid turned, hair moves %.0f px, predicted %.2f px off | tip height off %.1f mm"%(len(E),np.median(E[:,0]),np.median(E[:,3]),np.median(E[:,1]),np.median(E[:,2])))
