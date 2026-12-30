# probability of shadow per spot, several possibilities (fractions of the lid movement) weighted by how well each predicts INSIDE the learning frames; checked on unseen blocks
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from twolayer3 import *
from scipy.optimize import minimize
BG[3]=(1,1);OPT=[(x,y) for x in(.5,1,1.5) for y in(.8,1,1.2,1.4,1.7,2)];TH=2.
def fitp(p,y):
    f=lambda q:np.mean(np.logaddexp(0,q[0]+q[1]*p)-y*(q[0]+q[1]*p));return minimize(f,[-3,.5]).x
def auc(p,y):
    r=np.argsort(np.argsort(p));n=y.sum();return (r[y>0].sum()-n*(n-1)/2)/(n*(len(y)-n))
def run(a):
    c,mode=a;ini();fr,_,U,D,K=data(c,30);n=len(fr);bl=np.arange(n)*4//n;fa=np.array(fr);rng=np.random.default_rng(3);U=np.roll(U,n//2,0) if mode=="wrong" else U*0 if mode=="still" else U;out=[]
    for k in range(4):
        b=np.flatnonzero(bl==k);a=np.array([i for i in range(n) if abs(fa[b]-fr[i]).min()>5]);V=[]
        # inner folds inside the learning frames: weights + calibration
        hv=np.arange(len(a))*3//len(a);Z={g:[] for g in OPT};Y=[]
        for h in range(3):
            te=a[hv==h];tr=np.array([i for i in a if abs(fa[te]-fr[i]).min()>2])
            if len(tr)<5:continue
            for i in te:k_=K[i][::3,::3]>0;Y.append(D[i][::3,::3][k_])
            for g in OPT:
                S=solve([D[i] for i in tr],[K[i] for i in tr],U[tr]*0,U[tr]*g,use=(0,1))[1]
                for i in te:k_=K[i][::3,::3]>0;Z[g].append(sh(S,*(U[i]*g))[::3,::3][k_])
        y=np.concatenate(Y);z=np.stack([np.concatenate(Z[g]) for g in OPT]);err=((z-y)**2).mean(1);neff=max(20,len(a)*8);w=np.exp(-.5*neff*(err-err.min())/err.min());w/=w.sum();q=fitp(w@z,(y>TH).astype(float))
        P=0
        for g,wi in zip(OPT,w):
            if wi<.005:continue
            S=solve([D[i] for i in a],[K[i] for i in a],U[a]*0,U[a]*g,use=(0,1))[1];P=P+wi*np.stack([sh(S,*(U[i]*g)) for i in b])
        for j,i in enumerate(b):k_=K[i][::3,::3]>0;out.append((1/(1+np.exp(-(q[0]+q[1]*P[j][::3,::3][k_]))),D[i][::3,::3][k_]>TH))
        V=w
    p=np.concatenate([o[0] for o in out]);y=np.concatenate([o[1] for o in out]).astype(float);e=[0,.02,.05,.1,.2,.4,.6,1.01];T=[(round(float(p[(p>=u)&(p<v)].mean()),2),round(float(y[(p>=u)&(p<v)].mean()),2),int(((p>=u)&(p<v)).sum())) if ((p>=u)&(p<v)).sum()>60 else None for u,v in zip(e[:-1],e[1:])];b0=y.mean()
    return c,mode,float(b0),float(auc(p,y)),float(1-((p-y)**2).mean()/(b0*(1-b0))),T,{g:round(float(v),2) for g,v in zip(OPT,V) if v>.05}
if __name__=="__main__":
    with Pool(3) as P:R=P.map(run,[(c,m) for c in(0,1,4,3) for m in("real","wrong","still")],chunksize=1)
    pickle.dump(R,open("detect/shadeprob.pkl","wb"))
    for c,m,b,a,s,T,w in R:print("clip %d %-5s dark %.0f%% | ranking (0.5 = chance) %.2f | gain over flat guess %.2f"%(c+1,m,100*b,a,s),"| said->true (n)",[t for t in T if t] if m=="real" else "","| weights",w if m=="real" else "")
