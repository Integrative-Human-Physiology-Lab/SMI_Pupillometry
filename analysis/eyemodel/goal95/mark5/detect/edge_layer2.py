# controls for edge_layer: trust score (darkness + sharpness + lid distance) against lid distance alone, darkness alone, random; and the end measure: oval part of the pupil outline against the moment's lid-high shape
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import pickle,numpy as np;from collections import defaultdict;from multiprocessing import Pool
from edge_layer import feat,norm
def bas(d,which):
    l,s,g,i=np.clip(d["lev"],0,2)-1,np.clip(d["sl"],0,2)-1,np.exp(-d["g"]/25),np.clip(d["ins"],-10,10)/5;o=np.ones(len(l))
    return {"trust":np.c_[o,l,s,g,i,l*l,s*s,g*g,l*s,l*g,s*g,i*g,i*l],"distance":np.c_[o,g,g*g,g**3],"darkness":np.c_[o,l,l*l,s,s*s,l*s]}[which]
if __name__=="__main__":
    M,_=pickle.load(open("detect/edge_layer.pkl","rb"));rng=np.random.default_rng(0);WH=("trust","distance","darkness");CO={}
    for w in WH:
        B=[bas(m,w) for m in M];R={k:[] for k in(.8,.6,.4)}
        for j,m in enumerate(M):
            T=[i for i in range(len(M)) if i!=j];X=np.concatenate([B[i]/np.sqrt(len(B[i])) for i in T]);y=np.concatenate([np.clip(abs(M[i]["e"]),0,6)/np.sqrt(len(B[i])) for i in T]);b=np.linalg.solve(X.T@X+1e-2*np.eye(X.shape[1]),X.T@y);CO[w,m["k"]]=b;s=B[j]@b
            for k in R:h=s<=np.quantile(s,k);R[k].append((abs(m["e"]).mean(),abs(m["e"][h]).mean()))   # same share kept in every moment, so the scores compare fairly
        print("%-9s"%w," | ".join("keep %.0f%%: %.2f -> %.2f px (%.0f%% lower), better %d/%d"%(100*k,*np.mean(r,0),100*(1-np.mean(r,0)[1]/np.mean(r,0)[0]),sum(b<a for a,b in r),len(r)) for k,r in R.items()));CO[w]=R
    for k in(.8,.6,.4):print("trust better than distance alone at %.0f%%: %d of %d moments"%(100*k,sum(a[1]<b[1] for a,b in zip(CO["trust"][k],CO["distance"][k])),len(M)))
    Z=[(k,f,o) for k,f,o,_ in pickle.load(open("detect/edge_lid.pkl","rb")) if o is not None]
    with Pool(4) as p:FT={(a[0],a[1]):a[2:] for a in p.map(feat,Z,chunksize=16)}
    C=defaultdict(list);[C[k].append((f,o)) for k,f,o in Z];out=[]
    for m in M:
        k=m["k"];fs=[f for f,_ in C[k]];q=[o for _,o in C[k]];E,G,hi=norm(q);X=[np.array([FT[k,f][i] for f in fs]) for i in range(3)];rf=[np.nanmedian(np.where(hi,x,np.nan),0) for x in X];lev=X[0]-X[1];lr=np.nanmedian(np.where(hi,lev,np.nan),0);t=q[0]["t"];A=np.c_[np.ones(len(t)),np.cos(t),np.sin(t),np.cos(2*t),np.sin(2*t)];r=[]
        for i in range(len(E)):
            g=np.isfinite(E[i]);nr=g&(G[i]<70)
            if g.sum()<150 or nr.sum()<15:continue
            d=dict(lev=np.nan_to_num((lev[i]/np.maximum(lr,3))[nr],nan=1),sl=np.nan_to_num((X[2][i]/np.maximum(rf[2],1))[nr],nan=1),ins=np.nan_to_num((X[1][i]-rf[1])[nr]),g=G[i][nr]);W={"as is":np.ones(nr.sum()),"drop all < 70 px":np.full(nr.sum(),0.)}
            for w in("trust","distance"):s=np.maximum(bas(d,w)@CO[w,k],.7);W[w+" weights"]=(1./s)**2*.49;W[w+" keep 60%"]=(s<=np.quantile(s,.6))*1.
            W["random keep 60%"]=(rng.random(nr.sum())<.6)*1.;z=[]
            for n,w in W.items():a=np.ones(len(t));a[nr]=w;a=a*g;H=A*a[:,None];p=np.linalg.solve(H.T@A+1e-6*np.eye(5),H.T@np.nan_to_num(E[i]));z.append(np.hypot(*p[3:]))
            r.append(z)
        if len(r)>=5:out.append(np.mean(r,0))
    out=np.array(out);print("OVAL PART of the outline, error px (mean of moments), %d moments:"%len(out))
    for n,c in zip(W,out.T):print("  %-18s %.3f px (%+.0f%%), better than as is in %d"%(n,c.mean(),100*(c.mean()/out[:,0].mean()-1),(c<out[:,0]).sum()))
