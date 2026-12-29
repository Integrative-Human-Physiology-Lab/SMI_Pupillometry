# lines traced in single frames (lash_frames.pkl, common lash coordinates) -> one list. a line counts in an opening when ONE line of a frame there runs along >= .7 of it within 2 px. found on half the openings, confirmed on the other half; control = every opening shifted by its own random 8-46 px
import numpy as np,pickle,cv2
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
D=pickle.load(open("detect/lash_frames.pkl","rb"));FL=D["FL"];ep=np.asarray(D["ep"]);ue=np.unique(ep)
def rs(x,n=2.):x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1]+1e-6,n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
# at most 3 frames per opening, spread out
PK={e:np.nonzero(ep==e)[0][np.unique(np.linspace(0,(ep==e).sum()-1,3).round().astype(int))] for e in ue}
def lines(sh):
    r={}
    for k,e in enumerate(ue):
        g=np.random.default_rng(700+k);s=g.choice([-1,1],2)*g.uniform(8,46,2)/1.0 if sh else np.zeros(2);r[e]=[[rs(x,1.5)+s for x in FL[i] if len(x)>=14] for i in PK[e]]
    return r
def boxes(R):return {e:[[(l.min(0)-3,l.max(0)+3,cKDTree(l)) for l in f] for f in fr] for e,fr in R.items()}
def job(a):
    sh,seeds,vot=a;global _B
    if "_B" not in globals():_B={}
    if sh not in _B:_B[sh]=boxes(lines(sh))
    B=_B[sh];out=[]
    for x in seeds:
        lo,hi=x.min(0),x.max(0);s=np.zeros(len(vot),bool)
        for j,e in enumerate(vot):
            for f in B[e]:
                if any((b0<=hi).all() and (b1>=lo).all() and (t.query(x,distance_upper_bound=2.)[0]<2.).mean()>=.7 for b0,b1,t in f):s[j]=True;break
        out.append(s.mean())
    return out
def run(ex,sh,X,vot):
    c=[X[i:i+40] for i in range(0,len(X),40)];return np.array([v for r in ex.map(job,[(sh,q,vot) for q in c]) for v in r])
def pick(X,v,th):   # strongest first, longer preferred; skip what runs along a kept one
    o=np.argsort(-(v*np.minimum([len(x) for x in X],50)**.5));K=[]
    for i in o:
        if v[i]<th:continue
        if any((cKDTree(X[k]).query(X[i])[0]<3.5).mean()>.6 for k in K):continue
        K.append(i)
    return K
if __name__=="__main__":
    A,B=ue[::2],ue[1::2];res={};al=[rs(c) for c in pickle.load(open("detect/_al_tmp.pkl","rb"))]
    with ProcessPoolExecutor(11) as ex:
        for nme,fi,co in(("half 1",A,B),("half 2",B,A)):
            for sh in(0,1):
                R=lines(sh);X=[rs(l,3.) for e in fi for l in R[e][0]];v=run(ex,sh,X,fi);res[nme,sh]=(X,v)
            th=np.quantile(res[nme,1][1],.999);print("%s: %d lines, support median %.2f, 99 %% %.2f | control 99 %% %.2f, 99.9 %% %.2f"%(nme,len(res[nme,0][0]),np.median(res[nme,0][1]),np.quantile(res[nme,0][1],.99),np.quantile(res[nme,1][1],.99),th),flush=True)
            for sh in(0,1):
                X,v=res[nme,sh];K=pick(X,v,th+1e-6);c=run(ex,sh,[X[k] for k in K],co) if K else np.zeros(0);ok=c>th;L=[X[k] for k,q in zip(K,ok) if q];res[nme,sh,"L"]=L
                m="";
                if L and not sh:q=np.array([[(cKDTree(rs(l,1.)).query(a)[0]<2.5).mean() for l in L] for a in al]);u=np.array([(cKDTree(np.concatenate([rs(l,1.) for l in L])).query(a)[0]<2.5).mean() for a in al]);m=" | the 42: covered by any %.2f, one line %.2f, whole %d"%(u.mean(),q.max(1).mean(),(q.max(1)>=.8).sum())
                print("   %s: kept %d, confirmed in the other half %d, length %d px%s"%("scrambled" if sh else "real",len(K),ok.sum(),sum(3*len(l) for l in L),m),flush=True)
    pickle.dump({"L1":res["half 1",0,"L"],"L2":res["half 2",0,"L"],"lo":D["lo"]},open("detect/lash_merge.pkl","wb"));print("MERGEDONE")
