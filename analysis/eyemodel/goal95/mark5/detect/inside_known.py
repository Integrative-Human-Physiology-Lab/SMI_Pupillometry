# first give each of the 42 its own place in the opening (shift along and across, small turn), matched on the traced lines of the odd frames, checked on the even frames; then count what is left as new. control for the placing: the lash mirrored about its own long axis middle (same length, wrong shape/direction) and pushed 12-25 px
import numpy as np,pickle
from scipy.spatial import cKDTree
def rs(x,n=1.5):x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1]+1e-6,n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
D=pickle.load(open("detect/lash_frames_60.pkl","rb"));FL=D["FL"];H=np.asarray(D["H"]);al=[rs(c,2.) for c in pickle.load(open("detect/_al_tmp.pkl","rb"))];R=pickle.load(open("detect/lash_inside.pkl","rb"));K=pickle.load(open("detect/inside_keep.pkl","rb"));rng=np.random.default_rng(5);out={}
def feat(fr):   # points with direction
    P=[];V=[]
    for i in fr:
        for x in FL[i]:
            x=rs(x);t=np.gradient(x,axis=0);t/=np.hypot(*t.T)[:,None];P.append(x);V.append(t)
    return [(cKDTree(p),v) for p,v in zip(P,V)] and (P,V)
def dens(fr):
    r=[]
    for i in fr:
        P=np.concatenate([rs(x) for x in FL[i]]);V=np.concatenate([(lambda t:t/np.hypot(*t.T)[:,None])(np.gradient(rs(x),axis=0)) for x in FL[i]]);r.append((cKDTree(P),V))
    return r
def on(y,T,r=1.8):   # share of the lash points with a traced line of the same direction (15 deg) near, mean over frames
    t=np.gradient(y,axis=0);t/=np.hypot(*t.T)[:,None];s=[]
    for tr,V in T:
        d,k=tr.query(y,k=4,distance_upper_bound=r);g=np.zeros(len(y),bool)
        for q in range(4):ok=np.isfinite(d[:,q]);kk=np.where(ok,k[:,q],0);g|=ok&(np.abs((V[kk]*t).sum(1))>.966)
        s.append(g.mean())
    return float(np.mean(s))
def moves(x):
    c=x.mean(0);t=x[-1]-x[0];t=t/np.hypot(*t);n=np.array([-t[1],t[0]])
    for a in np.deg2rad([-8,-4,0,4,8]):
        Q=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]);y=(x-c)@Q+c
        for s in np.arange(-9,9.1,1.):
            for l in(-6,0,6):yield abs(s)+abs(l)*.3+abs(a)*20,y+s*n+l*t
for e in(55625,62020,62192,62231):
    F=[int(np.nonzero(H==h)[0][0]) for h in R[e]["F"]];A,B=dens(F[::2]),dens(F[1::2]);pl=[];S0=[];S1=[];C1=[]
    for x in al:
        b=max(((on(y,A)-.012*c,c,y) for c,y in moves(x)),key=lambda q:q[0]);s1=on(b[2],B);S0.append(on(x,B));S1.append(s1);pl.append(b[2])
        t=x[-1]-x[0];t=t/np.hypot(*t);n=np.array([-t[1],t[0]]);z=x+rng.choice([-1,1])*rng.uniform(12,25)*n;w=((z-z.mean(0))@np.outer(t,t)-(z-z.mean(0))@np.outer(n,n))@np.array([[.94,.34],[-.34,.94]])+z.mean(0);bb=max(((on(y,A)-.012*c,c,y) for c,y in moves(w)),key=lambda q:q[0]);C1.append(on(bb[2],B))
    S0,S1,C1=map(np.array,(S0,S1,C1));th=np.quantile(C1,.9);sure=S1>th;T=cKDTree(np.concatenate([rs(y,1.) for y in pl]));T0=cKDTree(np.concatenate([rs(y,1.) for y in al]));L=R[e]["new"];left=[p for p in L if (T.query(p)[0]>4).mean()>.6 and (T0.query(p)[0]>4).mean()>.6];kk=[p for p in K[e] if (T.query(p)[0]>4).mean()>.6]
    mv=[np.median(np.hypot(*(y-x).T)) for x,y in zip(al,pl)];print("opening %d: the 42 on traced lines of unseen frames: carried flat %.2f, own place %.2f, wrong-shape control %.2f | clearly placed %d of 42, moved by median %.1f px | NEW pieces %d -> %d, passing change %d -> %d lines (%d px)"%(e,S0.mean(),S1.mean(),C1.mean(),sure.sum(),np.median(np.array(mv)[sure]) if sure.any() else 0,len(L),len(left),len(K[e]),len(kk),sum(len(k)*1.5 for k in kk)),flush=True);out[e]=dict(place=pl,s0=S0,s1=S1,c1=C1,sure=sure,left=left,keep=kk)
pickle.dump(out,open("detect/inside_known.pkl","wb"))
Z=np.array([out[e]["sure"] for e in out]);print("lashes clearly placed in 0..4 of the 4 openings:",np.bincount(Z.sum(0),minlength=5))
