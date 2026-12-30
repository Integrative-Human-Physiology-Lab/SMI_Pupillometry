import sys,time;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import warnings;warnings.filterwarnings("ignore")
from shadow_engine import *
from scipy.optimize import differential_evolution as DE,minimize
from multiprocessing import Pool
cv2.setNumThreads(1);TR={"low lid 5-11":["42614","42617"],"high lid 13-17":["42622","42624"]};EV={"low lid 5-11":A_,"high lid 13-17":B_}
LO=np.array([.8,1.5,-2,-1.5]);HI=np.array([4,7,2,1.5]);REG=lambda h:.004*(abs(h[2])+abs(h[3]))
def fK(p,F,ki):return -score(F,ki,None,p[:4],HT,lamp(p[4]))+REG(p)
def fT(p,F,ti):return -score(F,None,ti,HK,p[:4],lamp(p[4]))+REG(p)
BND=[*zip(LO,HI),(-6,20)]
def job(a):
    kind,F,flip=a
    if flip:      # control: the same lashes mirrored left-right about the clump's middle
        import shadow_engine as E
        src=E.BK if kind=="K" else E.BT
        for f in src:
            m=2*src[f][:,0].mean()
            if kind=="K":
                for k in E.KB[f]:E.KB[f][k]=[[m-x,y] for x,y in E.KB[f][k]]
            else:
                for t in E.TPO:
                    for k in t["f"][f]:t["f"][f][k]=[[m-x,y] for x,y in t["f"][f][k]]
            src[f]=np.c_[m-src[f][:,0],src[f][:,1]]
    fun=fK if kind=="K" else fT;r=DE(fun,BND,args=(F,0),popsize=14,maxiter=45,seed=1,tol=1e-6,polish=False);return kind,flip,F,r.x,-r.fun
if __name__=="__main__":
    t=time.time();[score(TR["low lid 5-11"],0,None,L=lamp(9)) for _ in range(20)];print("ms per score",(time.time()-t)*50)
    both=[TR["low lid 5-11"][1],TR["high lid 13-17"][1]];J=[(k,F,fl) for k in "KT" for F in(*TR.values(),both) for fl in(0,1)];nm={tuple(v):k for k,v in TR.items()}|{tuple(both):"both"}
    with Pool(3,maxtasksperchild=1) as P_:R=P_.map(job,J,chunksize=1)
    for kind,fl,F,x,s in R:
        if fl:e="-"
        else:e={n:round(score(EV[n],0 if kind=="K" else None,None if kind=="K" else 0,x[:4],x[:4],lamp(x[4])),3) for n in EV}
        print(kind,"MIRROR" if fl else "real  ","fitted on",nm[tuple(F)],"%.3f"%s,"h0 %.1f h1 %.1f bulge %.1f tilt %.1f lamp up %.0f"%tuple(x),e,flush=True)
    for n in EV:print(n,"his K %.3f his T %.3f"%(score(EV[n],0,None,L=lamp(9)),score(EV[n],None,0,L=lamp(18))))
    json.dump([(k,fl,nm[tuple(F)],list(x),s) for k,fl,F,x,s in R],open("detect/shadow_opt.json","w"))
