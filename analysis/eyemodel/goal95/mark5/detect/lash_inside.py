# lashes that hold their place inside ONE opening (consecutive frames), whether or not they come back after the blink. pieces of 24 px; found on the odd frames, confirmed on the even ones; control = every frame shifted by its own 14-46 px
import numpy as np,pickle,sys
from scipy.spatial import cKDTree
def rs(x,n=2.):x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1]+1e-6,n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
D=pickle.load(open(sys.argv[1],"rb"));FL=D["FL"];ep=np.asarray(D["ep"]);H=np.asarray(D["H"]);al=[rs(c,1.) for c in pickle.load(open("detect/_al_tmp.pkl","rb"))];AT=cKDTree(np.concatenate(al));res={}
def sh(i,on):g=np.random.default_rng(900+int(i));return g.choice([-1,1],2)*g.uniform(14,46,2) if on else np.zeros(2)
for e in np.unique(ep):
    F=np.nonzero(ep==e)[0]
    if len(F)<8:continue
    m="opening at frame %d, %d frames:"%(H[F[0]],len(F));th=None
    for on in(1,0):
        X={i:[rs(x,1.5)+sh(i,on) for x in FL[i] if len(x)>=8] for i in F};T={i:[(l.min(0)-3,l.max(0)+3,cKDTree(l)) for l in X[i]] for i in F};a,b=F[::2],F[1::2]
        P=[x[k:k+17] for i in a for x in X[i] for k in range(0,len(x)-16,8)]
        def sup(p,Fs):lo,hi=p.min(0),p.max(0);return np.mean([any((c<=hi).all() and (d>=lo).all() and (t.query(p,distance_upper_bound=2.)[0]<2.).mean()>=.85 for c,d,t in T[i]) for i in Fs])
        v=np.array([sup(p,a) for p in P])
        if on:th=max(np.quantile(v,.99),.34);
        K=[p for p,q in zip(P,v) if q>th];K=[p for p in K if sup(p,b)>th-.05];L=[]
        for p in K:
            if L and (cKDTree(np.concatenate(L)).query(p)[0]<3).mean()>.5:continue
            L.append(p)
        if on:m+=" threshold %.2f, scrambled %d pieces;"%(th,len(L))
        else:
            Z=cKDTree(np.concatenate(L)) if L else None;c=np.mean([(Z.query(q)[0]<3).mean() for q in al]) if L else 0;new=[p for p in L if (AT.query(p)[0]>5).mean()>.6];m+=" real %d pieces (%d px), the 42 covered %.2f, NEW %d pieces (%d px)"%(len(L),24*len(L),c,len(new),24*len(new));res[int(H[F[0]])]=dict(F=H[F],L=L,new=new)
    print(m,flush=True)
pickle.dump(res,open("detect/lash_inside.pkl","wb"));print("INSIDEDONE")
