# M2. 3D error with the repaired places, 8 long openings, 42 lashes. place = joint place, refined below 1 px on the traced lines. model: per opening affine (6) + one parallax direction (2); per lash depth at base and tip (2) + own shape (2).
# leave one opening out: depth and shape from 7, then the held opening's 8 numbers from lashes that do NOT touch the tested one. also: how well do two halves of the opening agree (limit of the measurement). planted first
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/place_joint.py").read();exec(s[:s.index('if __name__=="__main__":')])
Lg=[e for e in np.unique(ep) if (ep==e).sum()>=5];U6=np.linspace(0,1,6);six=lambda y:np.c_[np.interp(U6*(len(y)-1),np.arange(len(y)),y[:,0]),np.interp(U6*(len(y)-1),np.arange(len(y)),y[:,1])]
P0=np.array([six(x) for x in al]);MU=P0.reshape(-1,2).mean(0);Bb=np.c_[1-U6,U6];XA=np.concatenate([np.concatenate([NO[:,None,[a]]*np.c_[(P0[i]-MU)/100,np.ones(6)][None] if 0 else np.stack([NO[i,a]*np.c_[(P0[i]-MU)/100,np.ones(6)] for i in range(N)]) for a in(0,1)],-1)],0)  # N x 6 x 6
touch=np.zeros((N,N),bool)
for i in range(N):
    for j in range(N):touch[i,j]=i==j or (cKDTree(al[i]).query(al[j])[0]<4).mean()>.15
def refine(y,T,n):
    u=np.linspace(-1,1,len(y));y=y.copy()
    for _ in range(3):
        t=np.gradient(y,axis=0);t/=np.hypot(*t.T)[:,None];a=[];b=[]
        for tr,V in T:
            d,k=tr.query(y,k=4,distance_upper_bound=2.5)
            for q in range(4):ok=np.isfinite(d[:,q]);kk=np.where(ok,k[:,q],0);ok&=np.abs((V[kk]*t).sum(1))>.966;a.append(u[ok]);b.append(((tr.data[kk]-y)@n)[ok])
        a=np.concatenate(a);b=np.concatenate(b)
        if len(a)<8:return y
        w=np.ones(len(a))
        for _ in range(6):X=np.c_[np.ones(len(a)),a];c=np.linalg.solve((X*w[:,None]).T@X+np.diag([.5,4.]),(X*w[:,None]).T@b);w=1/(1+((b-X@c)/.6)**2)
        y=y+np.clip(c[0]+c[1]*u,-1.5,1.5)[:,None]*n
    return y
def meas(e):
    T=dens(np.nonzero(ep==e)[0]);h=len(T)//2;r=[]
    for A in(T,T[:h],T[h:]):
        Uc,S_=cost(A,.012);z,m=solve(Uc,.02,.4);o=[]
        for i in range(N):
            y=list(moves(al[i]))[z[i]][1];y=refine(y,A,NO[i]);t=DIR[i];q=y;u=(P0[i]-al[i].mean(0))@t;v=(q-al[i].mean(0))@t;k=np.argsort(v);o.append(np.interp(u,v[k],((q-al[i].mean(0))@NO[i])[k])-(P0[i]-al[i].mean(0))@NO[i])
        r.append((np.array(o),m,S_[range(N),z]))
    return r
def ls(X,y,w,r):Xw=X*w[:,None];return np.linalg.solve(Xw.T@X+np.diag(r),Xw.T@y)
RG=np.r_[np.full(6,.05),.05,.05]
def fit(Y,W,depth=True,seed=0,it=60):   # Y E,N,6 ; W E,N
    E=len(Y);r=np.random.default_rng(seed);z=r.normal(0,1,(N,2))*depth;s_=np.zeros((N,2));
    for _ in range(it):
        g=[]
        for e in range(E):
            X=np.concatenate([XA,NO[:,None]*(z@Bb.T)[...,None]],-1);g.append(ls(X.reshape(-1,8),(Y[e]-s_@Bb.T).ravel(),np.repeat(W[e],6),RG))
        g=np.array(g)
        for i in range(N):
            D_=np.array([NO[i]@q[6:] for q in g]);R_=np.array([Y[e,i]-XA[i]@g[e,:6] for e in range(E)]);X=np.concatenate([np.c_[d*Bb,Bb] for d in D_]);c=ls(X,R_.ravel(),np.repeat(W[:,i],6),[.6,.6,.6,.6]);z[i]=c[:2]*depth;s_[i]=c[2:]
        if depth:z/=max(z.std(),1e-6)
    err=sum((W[e][:,None]*(Y[e]-s_@Bb.T-(XA@g[e,:6])-(z@Bb.T)*(NO@g[e,6:])[:,None])**2).sum() for e in range(E));return err,z,s_
def held(Y,W,z,s_):
    X=np.concatenate([XA,NO[:,None]*(z@Bb.T)[...,None]],-1);o=np.zeros((N,6))
    for i in range(N):k=~touch[i];g=ls(X[k].reshape(-1,8),(Y-s_@Bb.T)[k].ravel(),np.repeat(W[k],6),RG);o[i]=Y[i]-s_[i]@Bb.T-X[i]@g
    return np.abs(o)
def loo(Y,W,nsw=20):
    f_=[];d=[];sw=[[] for _ in range(nsw)];r=np.random.default_rng(0)
    for e in range(len(Y)):
        k=np.arange(len(Y))!=e;_,z0,s0=fit(Y[k],W[k],False);f_.append(held(Y[e],W[e],z0,s0));_,z,s1=min((fit(Y[k],W[k],True,q) for q in range(4)),key=lambda v:v[0]);d.append(held(Y[e],W[e],z,s1))
        for q in range(nsw):sw[q].append(held(Y[e],W[e],z[r.permutation(N)],s1))
    return np.array(f_),np.array(d),np.array(sw)
def say(nm,Y,W,k):
    f_,d,sw=loo(Y,W);w=lambda e:"%.2f/%.2f"%(e[k].mean(),np.median(e[k]));m=[v[k].mean() for v in sw];print("%-34s mean/median px: not moved %s | flat model %s | with depth %s | depths swapped mean %.2f, best %.2f, as good %d of %d | openings better with depth %d of %d"%(nm,w(np.abs(Y)),w(f_),w(d),np.mean(m),min(m),sum(v<=d[k].mean() for v in m),len(m),sum(d[e][k[e]].mean()<f_[e][k[e]].mean() for e in range(len(Y))),len(Y)),flush=True);return d
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex:MM=list(ex.map(meas,Lg))
    Y=np.array([m[0][0] for m in MM]);mar=np.array([m[0][1] for m in MM]);sc=np.array([m[0][2] for m in MM]);HA=np.array([m[1][0] for m in MM]);HB=np.array([m[2][0] for m in MM]);print("openings",[int(H[ep==e][0]) for e in Lg])
    r=np.random.default_rng(4);zt=r.normal(0,1,(N,2));zt[:,1]=.7*zt[:,0]+.7*zt[:,1];E=len(Lg);al1=np.ones((E,N),bool)
    for nz,wr in((.2,0),(.5,0),(.5,.06),(1.,.06)):
        Yp=np.array([XA@(r.normal(0,.5,6))+(zt@Bb.T)*(NO@r.normal(0,1.2,2))[:,None]+(r.normal(0,nz,(N,2))@Bb.T)+((r.random(N)<wr)*r.choice([-4,4],N))[:,None] for _ in range(E)]);say("PLANTED depth, noise %.1f, wrong %.2f"%(nz,wr),Yp,np.ones((E,N)),al1)
    say("PLANTED no depth, noise .5",np.array([XA@(r.normal(0,.5,6))+(r.normal(0,.5,(N,2))@Bb.T) for _ in range(E)]),np.ones((E,N)),al1)
    for q in(0,.5):
        k=(mar>=np.quantile(mar,q))&(sc>.35);W=np.clip(mar/np.median(mar),.1,2)*(sc>.35)+.02;h=np.abs(HA-HB)[k];print("REAL: lashes used %d of %d | two halves of an opening differ by %.2f/%.2f px"%(k.sum(),k.size,h.mean(),np.median(h)));d=say("REAL, surest %d %%"%(100*(1-q)),Y,W,k)
    pickle.dump(dict(Y=Y,mar=mar,sc=sc,HA=HA,HB=HB,Lg=Lg,d=d),open("detect/m2_error.pkl","wb"));print("M2DONE")
