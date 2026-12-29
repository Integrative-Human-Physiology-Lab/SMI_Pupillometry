# PLAN 3, first question: is the own movement of the lashes what HEIGHT differences give when the lid turns? camera far away: a rigid group that turns gives, beyond the shared affine motion, for every point: height Z x one 2D direction e(t) that is the SAME for all lashes in a frame (Tomasi-Kanade with only the sideways part seen).
# test: e(t) from the OTHER lashes only; the lash's Z(s)=z0+z1*u from half of the frames; predicted on the other half. controls: e(t) of the wrong time (shifted), planted heights, planted noise
import pickle,numpy as np,sys
RES,A=pickle.load(open("detect/strand_fit.pkl","rb"));rng=np.random.default_rng(0)
def setup(nm):
    G=RES[nm]["G"];F=RES[nm]["F0"];O=[];N=[];U=[];P=[]
    import strand_trace as S
    for c,o in zip(RES[nm]["C"],F["o"]):
        k=np.linspace(2,len(c)-3,6).round().astype(int);b=np.stack([S.fwd(G,t,c) for t in range(len(o))]);g=np.gradient(b,axis=1);g/=np.hypot(g[...,0],g[...,1])[...,None];n=np.stack([-g[...,1],g[...,0]],-1);O.append(o[:,k]);N.append(n[:,k]);U.append(np.linspace(-1,1,6));P.append(b[:,k])
    return np.stack(O,1),np.stack(N,1),np.stack(U),np.stack(P,1)      # (T,L,6)
def deaff(O,N,P,w):   # take out what any shared affine motion of the lashes w explains (frame by frame), for all
    o=O.copy();Pc=P-P[:,w].mean((1,2),keepdims=True)
    for t in range(len(O)):
        X=np.stack([N[t,...,0],N[t,...,1],*(N[t,...,a]*Pc[t,...,b]/100 for a in(0,1) for b in(0,1))],-1);y=O[t];c=np.linalg.solve(X[w].reshape(-1,6).T@X[w].reshape(-1,6)+.3*np.eye(6),X[w].reshape(-1,6).T@y[w].ravel());o[t]=y-X@c
    return o-o.mean(0)
def als(o,N,U,w,it=40):   # e(t), Z per lash of the set w
    T=len(o);e=rng.normal(size=(T,2));e-=e.mean(0);Z=np.zeros((o.shape[1],2));B=np.stack([np.ones_like(U),U],-1)
    best=None
    for s in range(4):
        e=rng.normal(size=(T,2))
        for _ in range(it):
            for h in w:X=(np.einsum("tpk,tk->tp",N[:,h],e)[...,None]*B[h]).reshape(-1,2);Z[h]=np.linalg.solve(X.T@X+.05*np.eye(2),X.T@o[:,h].ravel())
            z=np.einsum("hpk,hk->hp",B[w],Z[w]);X=N[:,w]*z[None,...,None];
            for t in range(T):x=X[t].reshape(-1,2);e[t]=np.linalg.solve(x.T@x+.05*np.eye(2),x.T@o[t,w].ravel())
            e-=e.mean(0);k=np.sqrt((e**2).sum(1).mean())+1e-9;e/=k
        r=((o[:,w]-np.einsum("thpk,tk->thp",N[:,w],e)*np.einsum("hpk,hk->hp",B[w],Z[w]))**2).mean()
        if best is None or r<best[0]:best=(r,e.copy(),Z.copy())
    return best
def test(O,N,U,P,shift=0):   # -> per lash: share of its own movement predicted on frames not used for its height, rms left
    T,L=O.shape[:2];B=np.stack([np.ones_like(U),U],-1);sh=[];rm=[];r0=[]
    for h in range(L):
        w=[k for k in range(L) if k!=h];o=deaff(O,N,P,w);_,e,_=als(o,N,U,w,15);e=np.roll(e,shift,0);f=np.zeros(T,int);f[T//2:]=1;pr=np.zeros((T,6))
        for q in(0,1):
            tr=f!=q;X=np.einsum("tpk,tk->tp",N[:,h],e)[...,None]*B[h];z=np.linalg.solve(X[tr].reshape(-1,2).T@X[tr].reshape(-1,2)+.5*np.eye(2),X[tr].reshape(-1,2).T@o[tr,h].ravel());pr[~tr]=X[~tr]@z
        y=o[:,h];sh.append(1-((y-pr)**2).sum()/(y**2).sum());rm.append(np.sqrt(((y-pr)**2).mean()));r0.append(np.sqrt((y**2).mean()))
    r0,rm=np.array(r0),np.array(rm);return 1-(rm**2).sum()/(r0**2).sum(),np.median(sh),r0,rm
for nm in RES:
    O,N,U,P=setup(nm);T,L=O.shape[:2];w=list(range(L));o=deaff(O,N,P,w);a=test(O,N,U,P);c=[test(O,N,U,P,s)[0] for s in(4,6,8,10,12)]
    print(nm,"REAL: share of own movement predicted by one height per lash, unseen half of the frames: %.2f (median lash %.2f) | wrong time: %s | rms px before %.2f after %.2f"%(a[0],a[1],np.round(c,2).tolist(),np.sqrt((a[2]**2).mean()),np.sqrt((a[3]**2).mean())))
    # plants: true rigid heights with a turning group, same normals, frames; plus noise .2 px and smooth noise
    for zs,noise in((1.,.2),(.5,.3)):
        v=[]
        for sd in range(3):
            r=np.random.default_rng(sd);e=np.cumsum(r.normal(0,.35,(T,2)),0);e-=e.mean(0);Z=r.normal(0,zs,(L,1))+r.normal(0,zs*.5,(L,1))*U;y=np.einsum("thpk,tk->thp",N,e)*Z+np.repeat(r.normal(0,noise,(T,L,1)),6,2)+r.normal(0,noise/2,(T,L,1))*U;y-=y.mean(0);q=test(y,N,U,P);v.append((q[0],max(test(y,N,U,P,s)[0] for s in(4,8,12))))
        print("   planted heights (size %.1f, noise %.1f px): predicted %s, best wrong time %s"%(zs,noise,np.round([x[0] for x in v],2).tolist(),np.round([x[1] for x in v],2).tolist()))
    r=np.random.default_rng(9);y=np.cumsum(r.normal(0,.2,(T,L,1)),0)+np.cumsum(r.normal(0,.1,(T,L,1)),0)*U;y-=y.mean(0);print("   planted lashes that each move on their own, no heights: predicted %.2f"%test(np.broadcast_to(y,(T,L,6)).copy(),N,U,P)[0],flush=True)
    sv=np.linalg.svd((o*1.).reshape(T,-1),compute_uv=False);print("   patterns over time in the leftover movement, share:",np.round(sv[:5]**2/(sv**2).sum(),2).tolist())
