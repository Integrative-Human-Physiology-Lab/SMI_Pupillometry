# TOOLS VENV. points on dark ridges followed through slow lid movement at native resolution (512 x 384 windows); kept only if tracking back returns to the start.
import sys,importlib.util as U,numpy as np,cv2
s=U.spec_from_file_location("rc","D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/code/run_cotracker.py");rc=U.module_from_spec(s);s.loader.exec_module(rc)
out,a,b,x0,y0=sys.argv[1],*map(int,sys.argv[2:6]);F=[f for f in range(a,b+1)];cl=cv2.createCLAHE(3.,(8,8));I=[cv2.imread(f"f/{f}.png",0) for f in F];ok=[i for i,q in enumerate(I) if q is not None];F=[F[i] for i in ok];V=np.stack([cl.apply(I[i])[y0:y0+384,x0:x0+512] for i in ok]);T=len(F);m=rc.load_model()
def dark(im):g=im.astype(np.float32);return cv2.GaussianBlur(g,(0,0),9)-cv2.GaussianBlur(g,(0,0),1.5)
R=[];_run=rc.run
def small(m_,V_,Q_,n=500):o=[_run(m_,V_,Q_[i:i+n]) for i in range(0,len(Q_),n)];return tuple(np.concatenate([x[j] for x in o],1) for j in range(3))
rc.run=small
for q in np.linspace(2,T-3,3).round().astype(int):
    D=dark(V[q]);ys,xs=np.mgrid[3:381:3,3:509:3];k=(D[ys,xs]>9)&(V[q][ys,xs]>3);Q=np.c_[np.full(k.sum(),q),xs[k],ys[k]].astype(np.float32);tr,vi,co=rc.run(m,V,Q)
    fb=np.zeros(len(Q))   # back from both ends
    for e in(0,T-1):t2,_,_=rc.run(m,V,np.c_[np.full(len(Q),e),tr[e]].astype(np.float32));fb=np.maximum(fb,np.hypot(*(t2[q]-Q[:,1:]).T))
    R.append((q,tr+[x0,y0],vi,fb));print("query frame",F[q],"points",len(Q),"come back within 1.5 px: %d"%(fb<1.5).sum(),flush=True)
np.savez_compressed(out,frames=np.array(F),tr=np.concatenate([r[1] for r in R],1),vis=np.concatenate([r[2] for r in R],1),fb=np.concatenate([r[3] for r in R]),qf=np.concatenate([np.full(len(r[3]),r[0]) for r in R]))
