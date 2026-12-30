"""rows along the arcs matched in ORDER: sideways shift may change slowly along the lid (gaps stretch, order kept; at most 1 px per 4 px, +-40 px). all 4 arcs of a frame matched with ONE common warp or each its own. same freedom for the mirrored control"""
from arcs import *
R=40;SS=np.arange(-R,R+1);ST=4
def nz(a):m=np.isfinite(a);s=np.nanstd(a);return np.where(m,(a-np.nanmean(a))/(s+1e-6),0).astype(np.float32),m
def warp(A,Bm,lam=.6):      # A,Bm: lists of rows (joint warp). returns correlation after the warp
    n=len(U)//ST;C=np.zeros((n,len(SS)),np.float32);Z=[(*nz(a),*nz(b)) for a,b in zip(A,Bm)]
    for a,ma,b,mb in Z:
        for j,s in enumerate(SS):
            q=np.zeros(len(U),np.float32);i=np.arange(max(0,-s),min(len(U),len(U)-s));q[i]=a[i]*b[i+s];C[:,j]+=q[:n*ST].reshape(n,ST).mean(1)
    C/=len(Z);S=C[0].copy();P=np.zeros((n,len(SS)),int);pad=np.full(1,-1e9,np.float32)
    for i in range(1,n):
        c=np.stack([np.r_[pad,S[:-1]]-lam*.1,S,np.r_[S[1:],pad]-lam*.1]);k=c.argmax(0);P[i]=np.arange(len(SS))+k-1;S=c[k,np.arange(len(SS))]+C[i]
    j=int(S.argmax());w=np.empty(n,int)
    for i in range(n-1,-1,-1):w[i]=j;j=P[i,j]
    s=np.repeat(SS[w],ST);u=np.arange(n*ST);t=u+s;g=(t>=0)&(t<len(U));o=[]
    for a,ma,b,mb in Z:
        m=g.copy();m[g]&=ma[u[g]]&mb[t[g]]
        if m.sum()>250:o.append(np.corrcoef(a[u[m]],b[t[m]])[0,1])
    return np.mean(o) if o else np.nan
def one(a):return warp(*a)
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex:
        X=list(ex.map(rect,[f for _,f in FR if __import__("os").path.exists(f"{B}maps/{f}.npy")],chunksize=4));D={f:d.astype(np.float32) for f,d,_ in X};Q={f:q for f,_,q in X};rows={}
        for c in range(5):
            at=model(Q,set(range(5))-{c})
            for f in [f for f in D if CLIP[f]==c]:o=at(f);rows[f]=([row(D[f],np.full(len(U),float(d))) for d in FIX],[row(D[f],dist(o,k)) for k in range(4)])
        FS=[f for _,f in FR if f in D];still={f for f in FS if all(abs(Zh[f]-Zh[g])<12 for g in(f-1,f+1) if g in Zh)};rng=np.random.default_rng(0);P=[(a,b) for a in still for b in still if a<b];P=[P[i] for i in rng.permutation(len(P))[:2500]];N=[(f,f+1) for f in FS if f+1 in D and CLIP[f+1]==CLIP[f]];J=lambda p:abs(Zh[p[0]]-Zh[p[1]])
        for nm,L in [("calm frames, lid 0-10 px apart",[p for p in P if J(p)<10]),("calm frames, 10-40 px apart",[p for p in P if 10<=J(p)<40]),("calm frames, 40-90 px apart",[p for p in P if 40<=J(p)<90]),("calm frames, 90+ px apart",[p for p in P if J(p)>=90]),("next frame, fast 20-60 px",[p for p in N if 20<=J(p)<60]),("next frame, fast 60+ px",[p for p in N if J(p)>=60])]:
            L=L[:200];o=[]
            for w in(0,1):
                r=np.array(list(ex.map(one,[(rows[a][w],[x[::s] for x in rows[b][w]]) for s in(1,-1) for a,b in L],chunksize=10))).reshape(2,len(L));o.append("%s: match %.2f, mirrored %.2f, right one wins %.0f %%"%(("fixed px","share of the lash")[w],*np.nanmean(r,1),100*np.nanmean((r[0]>r[1])[np.isfinite(r).all(0)])))
            print("%-32s pairs %3d | %s | %s"%(nm,len(L),*o),flush=True)
    print("ORDERDONE")
