# fair comparison for height_motion.py: the whole test repeated on (a) every lash's own real movement moved by a different amount in time (no shared pattern left), (b) real movement in place, but the lashes' directions swapped (a shared pattern in time stays, the geometry of height is gone)
import os
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/height_motion.py").read().split("for nm in RES:")[0];exec(src)
from multiprocessing import Pool
D={nm:setup(nm) for nm in RES}
def job(a):
    nm,kind,sd=a;O,N,U,P=D[nm];r=np.random.default_rng(sd);T,L=O.shape[:2];globals()["rng"]=np.random.default_rng(sd)
    if kind=="time":O=np.stack([np.roll(O[:,h],int(s),0) for h,s in enumerate(r.integers(2,T-1,L))],1)
    if kind=="dir":p=r.permutation(L);N=N[:,p]
    if kind=="alone":
        s=(O-O.mean(0)).std((0,2));y=np.cumsum(r.normal(0,1,(T,L,1)),0)+.5*np.cumsum(r.normal(0,1,(T,L,1)),0)*U;y=y-y.mean(0);O=y/y.std((0,2))[None,:,None]*s[None,:,None]
    if kind=="height":
        e=np.cumsum(r.normal(0,.35,(T,2)),0);e-=e.mean(0);Z=r.normal(0,1,(L,1))+r.normal(0,.5,(L,1))*U;y=np.einsum("thpk,tk->thp",N,e)*Z+np.repeat(r.normal(0,.25,(T,L,1)),6,2);O=y-y.mean(0)
    return nm,kind,test(O,N,U,P)[0]
if __name__=="__main__":
    J=[(nm,"real",s) for nm in D for s in range(3)]+[(nm,k,s) for nm in D for k in("time","dir","alone","height") for s in range(24)]
    with Pool(11) as p:R=p.map(job,J,chunksize=1)
    for nm in D:
        g=lambda k:np.array([v for a,b,v in R if a==nm and b==k]);x=np.median(g("real"));print(nm,"REAL %.2f"%x,g("real").round(2).tolist())
        for k,t in(("time","shared pattern broken"),("dir","directions swapped"),("alone","each lash on its own"),("height","PLANTED heights")):v=g(k);print("   %-24s median %.2f, 90 %% %.2f, best %.2f | as good as real: %d of %d"%(t,np.median(v),np.quantile(v,.9),v.max(),(v>=x).sum(),len(v)))
