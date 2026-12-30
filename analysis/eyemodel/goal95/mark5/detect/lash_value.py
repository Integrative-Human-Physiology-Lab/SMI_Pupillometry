# repair of the value in lash_decoy.py: darkness of every line solved jointly per frame (least squares, never negative), then value = extra error near the line when it alone is taken out and all others are solved again
import sys,pickle;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_em.py").read().split("D=pickle.load")[0])
import numpy as np,cv2
from scipy.optimize import nnls
from concurrent.futures import ProcessPoolExecutor
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_decoy.py").read();R=8;gy,gx=np.mgrid[-R:R+1,-R:R+1];exec(src[src.index("def spl("):src.index("for i in range(0,60,6)")])
def job(a):
    h,X,ini2=a;Y=prep(cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0));Y=Y.cpu().numpy() if hasattr(Y,"cpu") else np.asarray(Y);L_=[spl(np.asarray(x),ini2["dp"][k],ini2["sg"][k],Y.shape) for k,x in enumerate(X)];ms=[]
    for x in X:m=np.zeros(Y.shape,np.uint8);cv2.polylines(m,[np.asarray(x).round().astype(np.int32)],False,1,9);ms.append(m>0)
    U=np.any(ms,0);idx=np.nonzero(U.ravel())[0];B=np.stack([l.ravel()[idx] for l in L_],1);y=Y.ravel()[idx];on=np.c_[B,np.ones(len(idx)),-np.ones(len(idx))];G=on.T@on;g=on.T@y;import scipy.linalg as sl
    def solve(k):
        q=[i for i in range(on.shape[1]) if i!=k];c=np.linalg.cholesky(G[np.ix_(q,q)]+1e-6*np.trace(G)/len(G)*np.eye(len(q)));w,_=nnls(c.T,sl.solve_triangular(c,g[q],lower=True));r=np.zeros(on.shape[1]);r[q]=w;return r
    w=solve(-1);e0=y-on@w;v=[]
    for k in range(len(X)):
        m=ms[k].ravel()[idx];e1=y-on@solve(k);v.append(((e1[m]**2).sum()-(e0[m]**2).sum())/((y[m]-y.mean())**2).sum())
    return v,w[:len(X)],1-(e0**2).sum()/((y-y.mean())**2).sum()
if __name__=="__main__":
    D=pickle.load(open("detect/lash_decoy.pkl","rb"));n0=D["n0"]
    with ProcessPoolExecutor(8) as ex:o=list(ex.map(job,[(h,D["X"][h],D["ini"]) for h in D["hs"]]))
    V=np.array([q[0] for q in o]);W_=np.array([q[1] for q in o]);md=np.median(V,0);d=md[n0:];th=np.quantile(d,.9);print("explained by all lines %.2f | darkness factor, median real %.2f decoys %.2f"%(np.median([q[2] for q in o]),np.median(W_[:,:n0]),np.median(W_[:,n0:])));print("value: real median %.3f, decoys median %.3f, 90 %% %.3f, max %.3f | above 90 %% of decoys: %d of %d, above all: %d"%(np.median(md[:n0]),np.median(d),th,d.max(),(md[:n0]>th).sum(),n0,(md[:n0]>d.max()).sum()));print("weak:",[(k,2*len(D["C"][k]),round(float(md[k]),3)) for k in range(n0) if md[k]<=th]);print("long ones:",[(k,2*len(D["C"][k]),round(float(md[k]),3)) for k in range(n0) if len(D["C"][k])>60]);pickle.dump(dict(V=V,md=md,th=th,W=W_),open("detect/lash_value.pkl","wb"))
