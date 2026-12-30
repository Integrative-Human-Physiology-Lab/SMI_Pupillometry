# the 3D clump from the lid turn (no shadow used) -> scan the light direction. Score = darkness of the eye under the predicted shadow lines minus beside them, on clean eye only. Pick on frames 5,6; test on 7..11. Controls: clump mirrored left-right, and heights shuffled among lashes
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from rigid2 import *
from feat import im
import cv2
from scipy.ndimage import map_coordinates as mc
C3=json.load(open("detect/f3c.json"));FT=[5,6,7,8,9,10,11];P2={f:{n:rs(C3[str(42608+f)][n]) for n in N} for f in FT}
I={};K={}
for f in FT:
    a=np.minimum(im(42608+f),220).astype(np.float32);l=np.log(a+10);I[f]=cv2.GaussianBlur(l,(0,0),2.2)-cv2.GaussianBlur(l,(0,0),12)
    m=(a>62).astype(np.uint8);m=cv2.morphologyEx(cv2.GaussianBlur(a,(0,0),3)>66,cv2.MORPH_OPEN,np.ones((3,3))) if False else np.ones(a.shape,np.uint8)
    edge=np.vstack([P2[f]["64"][-1:],P2[f]["66"]]);x=np.arange(a.shape[1]);o=np.argsort(edge[:,0]);y=np.interp(x,edge[o,0],edge[o,1],left=edge[o,1][0],right=edge[o,1][-1])
    Y=np.arange(a.shape[0])[:,None];m=(Y>y[None]+10)&(Y<y[None]+230)&(x[None]>250)&(x[None]<640)&(cv2.dilate((a>195).astype(np.uint8),np.ones((9,9)))==0);K[f]=m.astype(np.float32)
def X3(f,h):   # 3D lashes in frame f: heights turned with the lid
    j=min(f,7);return None
def shadow(X,az,el,d=70):
    a,e=np.radians([az,el]);S=T+d*np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)]);r=X-S;r/=np.linalg.norm(r,axis=1)[:,None];o=S-T;B=r@o;q=B*B-o@o+R_*R_;Y=S+r*(-B-np.sqrt(np.maximum(q,0)))[:,None];p=proj(Y);p[q<=0]=np.nan;return p
def lids(h,mot,mir=False):
    o={}
    for f in FT:
        m=mot[f];o[f]=[]
        for i,n in enumerate(N):
            X,_=lift(L[n],HH(h[i]));X=(X-T)@Ro.from_rotvec(m[:3]).as_matrix().T+T+m[3:]
            if mir:c=cx[f];X=X.copy();X[:,0]=2*c-X[:,0]
            o[f].append(X)
    return o
def score(G,fr,az,el):
    v=[];w=[]
    for f in fr:
        for X in G[f]:
            p=shadow(X,az,el);k=np.isfinite(p).all(1);p=p[k]
            if len(p)<3:continue
            d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]+1e-9;n_=np.c_[-d[:,1],d[:,0]];s=lambda j:mc(I[f],[p[:,1]+n_[:,1]*j,p[:,0]+n_[:,0]*j],order=1);u_=mc(K[f],[p[:,1],p[:,0]],order=0);v.append(((s(-8)+s(8))/2-s(0))*u_);w.append(u_)
    if not v:return 0,0
    w=np.concatenate(w);return (np.concatenate(v).sum()/max(w.sum(),1) if w.sum()>12*len(fr) else 0),w.sum()/len(fr)
if __name__=="__main__":
    M={}
    for f in FT:
        for n in N:Q[f,n]=rs(C3[str(42608+f)][n],200)
        s=min((ls(lambda m:np.concatenate([rr(pstiff(h[i],m,N[i]),f,N[i]) for i in range(5)]+[4*m[3:]]),np.r_[t,0,0,0,0,0]) for t in((.35,),(.5,))),key=lambda s:s.cost);M[f]=s.x
    cx={f:np.mean([lift(P2[f][n],np.full(25,3.))[0][:,0].mean() for n in N]) for f in FT};real=lids(h,M);Z={"real":real,"mirror":lids(h,M,True)}
    rng=np.random.default_rng(0)
    for k in range(3):p=rng.permutation(5);Z["mixed heights %d"%k]=lids(h[p]+rng.normal(0,1,(5,3))*[.5,1.5,.5],M)
    AZ=range(-84,85,4);EL=range(-30,73,4);E={}
    for nm,G in Z.items():
        A=np.array([[score(G,(5,6),a,e)[0] for e in EL] for a in AZ]);A2=np.array([[score(G,(7,8,9,10,11),a,e)[0] for e in EL] for a in AZ]);E[nm]=A;i=np.unravel_index(A.argmax(),A.shape);j=np.unravel_index(A2.argmax(),A2.shape);r=np.corrcoef(A.ravel(),A2.ravel())[0,1]
        print("%-16s best light az %d el %d score %.3f -> frames 7-11 %.3f (points on eye %.0f) | best on 7-11: az %d el %d %.3f"%(nm,AZ[i[0]],EL[i[1]],A[i],A2[i],score(G,(7,),AZ[i[0]],EL[i[1]])[1],AZ[j[0]],EL[j[1]],A2[j]),flush=True)
        if nm=="real":
            o=np.dstack(np.unravel_index(np.argsort(-A.ravel())[:12],A.shape))[0];print("   top:",[(AZ[a],EL[b],round(float(A[a,b]),3)) for a,b in o]);bz=(AZ[i[0]],EL[i[1]])
    R=[];z=1.8
    for f in(5,7,10):
        u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),8)[380:720,240:700],None,fx=z,fy=z,interpolation=2);e=u.copy()
        for X in real[f]:
            for p,c in((proj(X),(80,220,255)),(shadow(X,*bz),(240,230,90))):
                p=p[np.isfinite(p).all(1)]
                if len(p)>1:cv2.polylines(e,[((p-[240,380]+.5)*z).astype(np.int32)],0,c,1,16)
        cv2.putText(u,"frame %d"%f,(8,26),0,.8,(80,255,255),2);R.append(np.hstack([u,e]))
    cv2.imwrite("nets/chk.png",np.vstack(R))
