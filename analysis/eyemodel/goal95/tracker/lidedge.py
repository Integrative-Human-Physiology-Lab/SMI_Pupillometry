"""LID = skin tracker while the lid is still or slow + the skin-to-lash edge while it is fast. edge: specks and single lashes flattened, then the smooth curve (cubic, no humps) with the strongest step skin above / lashes below. known-answer check: the edge finder on open frames against the skin-tracked line. run.py tracker/lidedge.py -> tracker/lid_new.npz + pictures"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from skin import *
from scipy.optimize import minimize
XX=np.arange(25,765,12);U_=(XX-393)/370.;PW=np.stack([np.ones_like(U_),U_,U_**2,U_**3],1);PF=np.stack([np.ones(787),(np.arange(787)-393)/370.,((np.arange(787)-393)/370.)**2,((np.arange(787)-393)/370.)**3],1);_G={}
def step_map(f):
    if f not in _G:
        g=RD(f);s=np.percentile(g[60:],60);g=np.minimum(g,s).astype(np.uint8);g=cv2.medianBlur(g,31).astype(np.float32);g=cv2.GaussianBlur(g,(0,0),9,sigmaY=2);k=np.r_[np.ones(22),np.zeros(5),-np.ones(22)][:,None].astype(np.float32)/22;_G[f]=cv2.filter2D(g,-1,k,borderType=cv2.BORDER_REPLICATE)
    return _G[f]
def sc(f,q):
    y=PW@q;S_=step_map(f);v=cv2.remap(S_,XX.astype(np.float32)[:,None],y.astype(np.float32)[:,None],1,borderMode=cv2.BORDER_CONSTANT,borderValue=-20)[:,0];return np.minimum(v,35).mean()
def edge(f,near=None,shape=None,wide=60):      # near = expected cubic; shape = usual slope, bend, twist with their spread
    q0=near;best=None
    for dh in np.arange(-wide,wide+1,8):
        for ds in(-50,-25,0,25,50):
            q=q0+[dh,ds,0,0];v=sc(f,q)-.0006*dh*dh/4-.002*ds*ds/4
            if best is None or v>best[0]:best=(v,q)
    c0=best[1];pen=lambda q:(((q-q0)/[80,60,35,25])**2).sum()
    r=minimize(lambda q:-sc(f,q)+.8*pen(q),c0,method="Nelder-Mead",options=dict(initial_simplex=np.vstack([c0,c0+np.diag([10,12,10,8])]),maxiter=600,xatol=.1,fatol=.005));return r.x,sc(f,r.x)
if __name__=="__main__":
    from lidpatch import line as pline
    OT=np.load(os.environ["LASH_DATA"]+"/before_patchline/top.npz");old={int(f):np.asarray(t[:787],float) for f,t in zip(OT["f"],OT["top"])};N={};chk=[];SH=[]
    its=[int(a)-1 for a in sys.argv[1:]] or list(rt.FF);R=[]
    for c in its:
        F=rt.FF[c];P,A,L=follow(F);good={};X=np.arange(787)
        for i,f in enumerate(F):
            if L[i][2] in("direct","ref"):good[i]=carry(F[11],A[i])
            else:
                q=pline(F[11],f)[0]
                if q is not None:good[i]=q
        off=[]
        for i in list(range(3,20,4))+[32,36,40,44]:
            if i in good:q=np.linalg.lstsq(PF,good[i],rcond=None)[0];e,v=edge(F[i],q);off.append(PF@e-good[i])
        off=np.array(off)
        if len(off)<3:print("clip",c+1,"too few open frames");continue
        m=np.median(off,0);chk.append(np.median(np.abs(off-m),0)[25:765].mean());ed={}
        mc=PF@np.linalg.lstsq(PF,m,rcond=None)[0];still={i for i in good if L[i][2] in("direct","ref")}      # same place on the lid in every frame = the edge; still frames: skin tracker + constant distance to the edge
        for i,f in enumerate(F):
            if i in still:continue
            q=np.linalg.lstsq(PF,(good[i] if i in good else old[f])+mc,rcond=None)[0];q[2:]=np.clip(q[2:],-90,90);ed[i]=edge(f,q,wide=40 if i in good else 90)
        for i,f in enumerate(F):N[f]=good[i]+mc if i in still else PF@ed[i][0]
        jd=[np.abs(N[F[i]]-good[i]-mc)[25:765].mean() for i in ed if i in good];print("   edge against skin/patch line where both exist: median %.1f px, worst %.1f"%(np.median(jd),np.max(jd)) if jd else "   no overlap")
        print("clip %d: skin/patch %d frames, edge %s | edge finder on open frames: off the skin line by %.0f px (constant), spread %.1f px | step strength in the blink %s"%(c+1,len(still),[i+1 for i in ed],np.median(m),chk[-1],[round(ed[i][1]) for i in ed]),flush=True)
        for i in ([20,21,22,23,24,25,26,27] if len(its)==1 else [21,23,25,27]):
            b=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(RD(F[i])),8);cv2.polylines(b,[np.c_[X,S.K.TOP[F[i]][:787]].astype(int)],False,(0,140,255),2);cv2.polylines(b,[np.c_[X,N[F[i]]].astype(int)],False,(80,255,80),2);cv2.putText(b,"clip %d fr %d %s"%(c+1,i+1,"skin" if i in still else "edge"),(10,60),0,1.6,(255,255,255),4);R.append(cv2.resize(b[:1000],None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))
    np.savez(os.environ["LASH_DATA"]+"/tracker/lid_new.npz",f=list(N),top=np.array([N[f] for f in N]));print("edge finder spread on open frames, median over clips %.1f px"%np.median(chk));G=[np.hstack(R[k:k+4]) for k in range(0,len(R),4)]
    if len(its)==1:cv2.imwrite(os.environ["LASH_DATA"]+"/tracker/lidedge.png",np.vstack(G))
    else:
        for n in range(0,len(G),4):cv2.imwrite(os.environ["LASH_DATA"]+"/tracker/lidedge_%d.png"%(n//4),np.vstack(G[n:n+4]))
