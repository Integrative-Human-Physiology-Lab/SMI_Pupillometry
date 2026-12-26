"""Learn the costs of a linking (conditional logit per site) and test it. Cross-validated over layouts on development data. usage: gc_jlearn.py <tag> ..."""
from gc_joint import *
from scipy.optimize import minimize
SETS={"affinity only (current score)":[6],"image only":[0],"image + shape":[0,1,4,5,7],"all":list(range(8)),"all without image":[1,2,3,4,5,6,7]}
def data(tag):
    z=np.load(OUT+f"synth_{tag}.npz"); d=pickle.load(open(OUT+f"joint_{tag}.pkl","rb")); lab,R,_=truth(d["ps"],[resample(q.astype(float)) for q in z["px"]]); kn=lab>=0; G={}
    for j in d["J"]: G.setdefault(j["site"],[]).append(j)
    out=[]
    for n,js in G.items():
        ends={e for p in js[0]["d"] for e in p}; ke={e for e in ends if kn[e//2]}; want={p for p in R if p[0] in ends or p[1] in ends}; y=np.array([{p for p in j["P"] if p[0] in ke or p[1] in ke}==want for j in js]); out.append(dict(tag=tag,site=n,F=np.array([j["f"] for j in js]),y=y,ok=len(ke)>=2,n=len(js),P=[j["P"] for j in js]))
    return out,d,R,z
def learn(G,ix,l2=.02):
    G=[g for g in G if g["ok"] and g["y"].any()]; D=np.concatenate([g["F"]-g["F"].mean(0) for g in G])[:,ix]; sd=D.std(0)+1e-6
    def fg(w):
        L=0.; dw=np.zeros(len(w))
        for g in G: x=(g["F"][:,ix]-g["F"].mean(0)[ix])/sd; s=x@w; s-=s.max(); p=np.exp(s); p/=p.sum(); q=p*g["y"]; a=q.sum()+1e-12; L-=np.log(a); dw-=(q/a-p)@x
        return L/len(G)+l2*(w@w),dw/len(G)+2*l2*w
    return minimize(fg,np.zeros(len(ix)),jac=True,method="L-BFGS-B").x/sd
if __name__=="__main__":
    A={t:data(t)[0] for t in sys.argv[1:]}; K=[g for v in A.values() for g in v if g["ok"]]; print("judged sites",len(K),"right linking among the tiles",round(np.mean([g["y"].any() for g in K]),2)); k=min(6,len(A)); folds=[list(A)[i::k] for i in range(k)]
    for nm,ix in SETS.items():
        hit=[];amb=[];top3=[]
        for fo in folds:
            w=learn([g for t in A if t not in fo for g in A[t]],ix)
            for t in fo:
                for g in A[t]:
                    if g["ok"]: o=np.argsort(-(g["F"][:,ix]@w)); hit.append(g["y"][o[0]]); top3.append(g["y"][o[:3]].any()); amb.append(g["n"]>=3)
        hit,amb,top3=map(np.array,(hit,amb,top3)); wa=learn(K,ix); print(f"{nm:32s} right first choice: all {100*hit.mean():.0f} %, single-candidate {100*hit[~amb].mean():.0f} %, ambiguous {100*hit[amb].mean():.0f} % (top 3 {100*top3[amb].mean():.0f} %) | n {len(hit)}, {amb.sum()} | weights "+" ".join(f"{FE[i]} {v:.3g}" for i,v in zip(ix,wa)),flush=True)
    b=np.array([[g["y"][int(np.argmax(g["F"][:,6]))],1/g["n"]*g["y"].sum(),g["y"][[len(p)==0 for p in g["P"]]].any()] for g in K]); print("controls: linker's top score",round(100*b[:,0].mean()),"random",round(100*b[:,1].mean()),"never join",round(100*b[:,2].mean()),"%")
