# M1b. all lashes of an opening placed TOGETHER (min-sum messages on a neighbour graph): neighbours move alike (capped), order across kept, no two lashes on one line.
# strength chosen on planted fans (seeds 0-39), reported on other planted fans (100-159), then REAL on the unseen half of the frames. baselines: flat, one move for the whole fan, one lash at a time
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/place_repair.py").read();exec(s[:s.index("def best(")])
import time
NM=len(list(moves(al[0])));N=len(al);DIR=np.array([(x[-1]-x[0])/np.hypot(*(x[-1]-x[0])) for x in al]);NO=np.c_[-DIR[:,1],DIR[:,0]]
par=[(a,sv,l) for a in np.deg2rad([-8,-4,0,4,8]) for sv in np.arange(-9,9.1,1.) for l in(-6,0,6)];SI=np.array([p[1] for p in par]);LO=np.array([p[2] for p in par]);CO=np.abs(SI)+np.abs(LO)*.3+np.abs([p[0] for p in par])*20
MV=[SI[:,None]*NO[i]+LO[:,None]*DIR[i] for i in range(N)];PR_=[]
for i in range(N):
    for j in range(i+1,N):
        d,k=cKDTree(al[i]).query(al[j]);m=d.min()
        if m>45:continue
        near=d<d.min()+12;par_=abs(DIR[i]@DIR[j])>.94;g=None
        if par_ and near.sum()>=4:
            q=((al[j][near]-al[i][k[near]])@NO[i]);g=float(np.median(q)) if near.mean()>.25 else None
        PR_.append((i,j,np.exp(-m/25),g))
def pair(i,j,w,g,lam,ex):
    D_=np.hypot(MV[i][:,None,0]-MV[j][None,:,0],MV[i][:,None,1]-MV[j][None,:,1]);C=lam*w*np.minimum(D_,5)
    if g is not None and abs(g)>2.5:
        sep=g+MV[j]@NO[i];sep=sep[None,:]-SI[:,None];C=C+ex*((np.sign(sep)!=np.sign(g))|(np.abs(sep)<1.5))
    return C.astype(np.float32)
def cost(T,pen):
    U=np.empty((N,NM),np.float32);S_=np.empty((N,NM),np.float32)
    for i,x in enumerate(al):
        for a,(c,y) in enumerate(moves(x)):S_[i,a]=on(y,T);U[i,a]=-S_[i,a]+pen*c
    return U,S_
def solve(U,lam,ex=.4,it=14):
    if lam==0 and ex==0:return U.argmin(1),None
    E=[(i,j,pair(i,j,w,g,lam,ex)) for i,j,w,g in PR_];M={};
    for i,j,_ in E:M[i,j]=np.zeros(NM,np.float32);M[j,i]=np.zeros(NM,np.float32)
    B=U.copy()
    for _ in range(it):
        for i,j,C in E:
            a=((B[i]-M[j,i])[:,None]+C).min(0);a-=a.min();b=((B[j]-M[i,j])[None,:]+C).min(1);b-=b.min();a=.5*a+.5*M[i,j];b=.5*b+.5*M[j,i];B[j]+=a-M[i,j];B[i]+=b-M[j,i];M[i,j]=a;M[j,i]=b
    z=B.argmin(1);mar=np.array([B[i][np.abs(SI-SI[z[i]])>=3].min()-B[i,z[i]] for i in range(N)]);return z,mar
def common(S_,pen):   # one move (vector) for the whole fan
    b=(-1e9,None)
    for dx in np.arange(-6,6.1,1.):
        for dy in np.arange(-6,6.1,1.):
            z=[int((np.hypot(*(MV[i]-[dx,dy]).T)+np.abs([p[0] for p in par])*20).argmin()) for i in range(N)];v=S_[range(N),z].mean()-pen*np.hypot(dx,dy)
            if v>b[0]:b=(v,z)
    return np.array(b[1])
CFG=[("one at a time",0,0),("no sharing, order kept",0,.4),("+ neighbours .02",.02,.4),("+ neighbours .04",.04,.4),("+ neighbours .08",.08,.4),("+ neighbours .16",.16,.4)]
def fan(seed,sh):   # planted opening; sh = share of the movement that is common to neighbours
    r=np.random.default_rng(seed);com=r.normal(0,.7,2);cen=np.array([x.mean(0) for x in al]);dd=np.hypot(*(cen[:,None]-cen[None]).transpose(2,0,1));L=np.linalg.cholesky(np.exp(-(dd/60)**2)+1e-4*np.eye(N));sm=1.6*(L@r.normal(size=(N,2)));tr=np.zeros((N,2));Y=[]
    for i,x in enumerate(al):v=com+np.sqrt(sh)*sm[i]+np.sqrt(1-sh)*(r.normal(0,1.6)*NO[i]+r.normal(0,2)*DIR[i]);tr[i]=v;Y.append(x+v)
    T=[]
    for _ in range(int(r.integers(1,4))):
        Ls=[]
        for y in Y:
            z=y+np.cumsum(r.normal(0,.12,y.shape),0)+r.normal(0,.35,2);k=r.random()
            if k<.35:continue
            if k<.7 and len(z)>12:m=int(len(z)*r.uniform(.35,.8));a_=int(r.integers(0,len(z)-m+1));z=z[a_:a_+m]
            if len(z)>5:Ls.append(rs(z))
        for _ in range(14):p=al[r.integers(N)];c=p.mean(0)+r.normal(0,25,2);an=r.uniform(0,np.pi);Ls.append(c+np.linspace(-20,20,28)[:,None]*np.array([np.cos(an),np.sin(an)]))
        T.append(tree(Ls))
    return tr,T
def job(a):
    seed,sh=a;tr,T=fan(seed,sh);U,S_=cost(T,.012);t=(tr*NO).sum(1);o={"not moved":(np.abs(t),None),"whole fan as one":(np.abs(SI[common(S_,.012)]-t),None)}
    for nm,l,e in CFG:z,m=solve(U,l,e);o[nm]=(np.abs(SI[z]-t),m)
    return o
def real(e):
    F=np.nonzero(ep==e)[0]
    if len(F)<2:return e,len(F),None
    T=dens(F);h=len(F)//2;o={}
    for A,B in((T[:h],T[h:]),(T[h:],T[:h])):
        U,S_=cost(A,.012);_,V=cost(B,0);f=int(np.flatnonzero((SI==0)&(LO==0)&(np.abs([p[0] for p in par])<1e-9))[0]);R_={"not moved":np.full(N,f),"whole fan as one":common(S_,.012)};R_.update({nm:solve(U,l,x)[0] for nm,l,x in CFG})
        for k,z in R_.items():o.setdefault(k,[]).append((V[range(N),z].mean(),np.std(SI[z])))
        o.setdefault("best possible on the unseen half",[]).append((V.max(1).mean(),0))
    return e,len(F),{k:np.mean(v,0) for k,v in o.items()}
if __name__=="__main__":
    t0=time.time();print("neighbour pairs",len(PR_),"with order",sum(p[3] is not None and abs(p[3])>2.5 for p in PR_),flush=True)
    with ProcessPoolExecutor(14) as ex:
        for lab,sd in(("PLANTED, choosing",range(0,40)),("PLANTED, other fans",range(100,160))):
            for sh in(0.,.5):
                Q=list(ex.map(job,[(k,sh) for k in sd]));print(f"{lab}, neighbours share {sh:.1f} of the movement ({time.time()-t0:.0f} s)")
                for k in Q[0]:
                    e=np.concatenate([q[k][0] for q in Q]);x="";
                    if Q[0][k][1] is not None:m=np.concatenate([q[k][1] for q in Q]);g=m>=np.quantile(m,.5);x=" | surer half: within 1 px %.2f, wrong %.3f"%((e[g]<=1).mean(),(e[g]>2.5).mean())
                    print("   %-26s within 1 px %.2f, off by > 2.5 px %.3f, median %.2f px%s"%(k,(e<=1).mean(),(e>2.5).mean(),np.median(e),x))
                import sys;sys.stdout.flush()
        O=[r for r in ex.map(real,np.unique(ep)) if r[2]]
    for lab,a,b in(("2-4 frames",2,4),("5 and more",5,999)):
        q=[r[2] for r in O if a<=r[1]<=b];print("REAL, unseen half, openings with",lab,len(q))
        for k in q[0]:v=np.array([z[k] for z in q]);d=v[:,0]-np.array([z["not moved"][0] for z in q]);print("   %-32s match %.3f | better than not moved in %d of %d | sideways moves sd %.2f px"%(k,v[:,0].mean(),(d>0).sum(),len(q),v[:,1].mean()))
    pickle.dump(O,open("detect/place_joint.pkl","wb"));print("JOINTDONE %.0f s"%(time.time()-t0))
