"""Costs of the moves learned from synthetic truth (development layouts): label of a tried move = does it bring the lash set closer to the known lashes?  u(curve) = 2 x (px that follow its best single
known lash within 2.5 px, 25 deg) - length; right if u(added) - u(removed) + 5 (curves saved) > 0. One classifier per kind; layouts left out in turn. usage: gc_movelearn.py tag ..."""
from gc_metric import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
def labels(tag,L):
    z=np.load(OUT+f"synth_{tag}.npz"); V=z["vis"]; T=[resample(q.astype(float)) for q in z["px"]]; TT=[tang(q) for q in T]; TV=[np.interp(np.linspace(0,1,len(t)),np.linspace(0,1,len(v)),v) for t,v in zip(T,V)]; bb=np.array([np.r_[q.min(0)-3,q.max(0)+3] for q in T]); mem={}
    def u(P):
        k=P.tobytes()
        if k in mem: return mem[k]
        P=resample(P); t=tang(P); b=0
        for j in np.flatnonzero((bb[:,0]<P[:,0].max())&(bb[:,2]>P[:,0].min())&(bb[:,1]<P[:,1].max())&(bb[:,3]>P[:,1].min())):
            D=np.linalg.norm(P[:,None]-T[j][None],axis=2); m=D.argmin(1); ok=(D[np.arange(len(P)),m]<=2.5)&(np.abs((t*TT[j][m]).sum(1))>.906)&(TV[j][m]>=.08); b=max(b,ok.sum())
        mem[k]=2*b-len(P); return mem[k]
    return np.array([sum(u(p) for p in m["add"])-sum(u(p) for p in m["rem"])+5*(len(m["rem"])-len(m["add"]))>0 for m in L])
if __name__=="__main__":
    D={t:pickle.load(open(OUT+f"moves_{t}log.pkl","rb")) for t in sys.argv[1:]}; Y={t:labels(t,D[t]) for t in D}; pol={}
    for k in sorted({m["kind"] for L in D.values() for m in L}):
        X=np.concatenate([[m["x"] for m in D[t] if m["kind"]==k] or np.zeros((0,23)) for t in D]); y=np.concatenate([Y[t][[m["kind"]==k for m in D[t]]] for t in D]); g=np.concatenate([[t]*sum(m["kind"]==k for m in D[t]) for t in D]); ed=X[:,0]+X[:,2]
        if y.sum()<15 or (~y).sum()<15: print(k,"too few",len(y),y.sum()); continue
        best=None
        for nm,mk in (("logit",lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=2000))),("trees",lambda:HistGradientBoostingClassifier(max_depth=3,learning_rate=.06,max_iter=120,min_samples_leaf=15,l2_regularization=5.))):
            p=np.zeros(len(y))
            for t in D: q=g==t; p[q]=mk().fit(X[~q],y[~q]).predict_proba(X[q])[:,1]
            a=roc_auc_score(y,p); s=p>.5; print(f"{k:7s} n {len(y):5d} right {100*y.mean():3.0f} % | energy alone AUC {roc_auc_score(y,ed):.2f} | {nm} AUC {a:.2f}, keeps {s.sum()} of which right {100*y[s].mean() if s.any() else 0:.0f} %",flush=True)
            if best is None or a>best[0]+.01: best=(a,mk)
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=2000)).fit(X,y); pol[k]=dict(mean=m[0].mean_.tolist(),sd=m[0].scale_.tolist(),w=m[1].coef_[0].tolist(),b=float(m[1].intercept_[0]),n=len(y),layouts=list(D))
    json.dump(pol,open(OUT+"move_policy.json","w"),indent=1)
