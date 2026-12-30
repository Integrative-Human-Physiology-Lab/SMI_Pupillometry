# new moments, > 30 px from lashes, 5-frame gap: locked 3D shadow against simple explanations: still picture, glued to the lid (same speed), flat height 0 mm on the eye turning, very high hair
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from newtest import *
import newtest as NTT
def go(name):
    d=NTT.DN[name];K=masks(d,30);D=d["D"];n=len(D);fa=np.array(d["fr"]);bl=np.arange(n)*3//n;U=d["U"];Q=poses(U,d["ref"],TB);cd=cand(K,Q,LI["near"],TB,d["lid"]);yx=[np.nonzero(k>0) for k in K];flat=lambda g:[(y,x,np.c_[x-u[0]*g/2+100,y-u[1]*g/2+200].astype(np.float32)) for (y,x),u in zip(yx,U)]
    M={"locked 3D shadow":pick(cd,*AB),"still":flat(0),"glued to lid":flat(1.),"half lid speed":flat(.5),"low hair (.3,0)":pick(cd,.3,0),"high hair (2.1,.2)":pick(cd,2.1,.2)};o={}
    for k_,m in M.items():
        v=[]
        for k in range(3):
            b=np.flatnonzero(bl==k);t=[i for i in range(n) if abs(fa[b]-fa[i]).min()>5]
            if len(t)>5:
                S,w=learn(D,m,t);v.append(score(D,m,b,S))
        o[k_]=float(np.mean(v)) if v else np.nan
    return name,o,float(np.ptp(U[:,1]))
if __name__=="__main__":
    ini2();import newtest;N=[n for n in newtest.DN if n[0]=="n"]
    with Pool(3,ini2) as P:R=P.map(go,N,chunksize=1)
    ks=list(R[0][1]);print("%-14s lid px "%""," ".join("%-18s"%k for k in ks))
    for n,o,u in R:print("%-14s %4.0f  "%(n,u)," ".join("%+-18.2f"%o[k] for k in ks))
    X=np.array([[o[k] for k in ks] for _,o,_ in R]);print("%-22s"%"mean"," ".join("%+-18.2f"%v for v in np.nanmean(X,0)))
    for j in range(1,len(ks)):print("locked better than",ks[j],"in %d of %d, mean difference %+.2f"%((X[:,0]>X[:,j]).sum(),len(X),np.nanmean(X[:,0]-X[:,j])))
    g=np.array([r[2]>40 for r in R]);print("only where the lid moves > 40 px (%d):"%g.sum(),dict(zip(ks,np.nanmean(X[g],0).round(2).tolist())),"locked beats still in",int((X[g,0]>X[g,1]).sum()),"glued in",int((X[g,0]>X[g,2]).sum()))
