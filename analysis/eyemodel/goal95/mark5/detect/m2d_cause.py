# M2d. does the drift inside an opening have a cause shared by the lashes (3D parallax: each lash its own sensitivity k, one or two common drivers per time window), or follow lid height, or is it free per lash?
# places per window (~4 frames) minus the opening's mean. k learned on the other openings; driver of the held opening from the other lashes; held lash predicted. against "no drift" and swapped k. planted first
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/m2b_direct.py").read();exec(s.split('\nif __name__=="__main__":')[0])
def job4(e):
    AF=affs();O=pickle.load(open("detect/strand_all.pkl","rb"))["OUT"];T=dens(np.nonzero(ep==e)[0]);Uc,_=cost(T,.012);z,m=solve(Uc,.02,.4);Yj=[list(moves(al[i]))[z[i]][1] for i in range(N)];st=strips(e,Yj,AF);fr=[int(f) for f in H[ep==e] if int(f) in AF];n=len(st);W=np.array_split(np.arange(n),max(2,round(n/4)));P=np.zeros((len(W),N));Q=P.copy()
    for w,k in enumerate(W):
        for i in range(N):b=line(np.mean([st[j][i] for j in k],0));P[w,i]=b[1];Q[w,i]=b[0]
    return int(e),P,Q,np.array([np.mean([O[fr[j]]["lid"] for j in k]) for k in W]),np.array([[np.mean([AF[fr[j]][r,c] for j in k]) for r in range(3) for c in(0,1)] for k in W])
def drv(D,W,K):   # D windows x lashes, K lashes x r -> prediction of each lash from the others
    o=np.zeros_like(D)
    for i in range(N):
        k=np.arange(N)!=i;k&=~touch[i]
        for t in range(len(D)):g=ls(K[k],D[t,k],W[t,k],np.full(K.shape[1],1.));o[t,i]=K[i]@g
    return o
def learn(Ds,Ws,r,seed):
    q=np.random.default_rng(seed);K=q.normal(0,1,(N,r))
    for _ in range(40):
        G_=[np.array([ls(K,D[t],W[t],np.full(r,1.)) for t in range(len(D))]) for D,W in zip(Ds,Ws)];g=np.concatenate(G_);D=np.concatenate(Ds);W=np.concatenate(Ws);K=np.array([ls(g,D[:,i],W[:,i],np.full(r,1.)) for i in range(N)]);K/=max(K.std(),1e-6)
    return K,sum((W*(D-g@K.T)**2).sum() for D,W,g in zip(Ds,Ws,G_))
def test(nm,Ds,Ws,r):
    a=[];b=[];sw=[[] for _ in range(20)];q=np.random.default_rng(0)
    for e in range(len(Ds)):
        t=[x for x in range(len(Ds)) if x!=e];K=min((learn([Ds[x] for x in t],[Ws[x] for x in t],r,s_) for s_ in range(3)),key=lambda v:v[1])[0];w=Ws[e]>.3;a.append(np.abs(Ds[e])[w]);b.append(np.abs(Ds[e]-drv(Ds[e],Ws[e],K))[w])
        for j in range(20):sw[j].append(np.abs(Ds[e]-drv(Ds[e],Ws[e],K[q.permutation(N)]))[w])
    m=[np.mean(np.concatenate(v)) for v in sw];A,B=np.concatenate(a),np.concatenate(b);print("%-40s drift mean/median %.2f/%.2f -> left %.2f/%.2f | swapped mean %.2f, as good %d of 20 | openings better %d of %d"%(nm,A.mean(),np.median(A),B.mean(),np.median(B),np.mean(m),sum(v<=B.mean() for v in m),sum(y.mean()<x.mean() for x,y in zip(a,b)),len(a)),flush=True)
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex:R=list(ex.map(job4,Lg))
    qm=np.median(np.concatenate([r[2].ravel() for r in R]));Ws=[np.clip(r[2]/qm,.05,2) for r in R];Ds=[r[1]-np.average(r[1],axis=0,weights=w) for r,w in zip(R,Ws)];Ds=[np.clip(D,-4,4) for D in Ds]
    r=np.random.default_rng(3);Kt=r.normal(0,1,(N,1))
    for nz in(.2,.6):
        Pl=[np.cumsum(r.normal(0,.6,(len(D),1)),0)@Kt.T+r.normal(0,nz,D.shape) for D in Ds];Pl=[p-p.mean(0) for p in Pl];test("PLANTED one common cause, noise %.1f"%nz,Pl,Ws,1)
    Pl=[np.cumsum(r.normal(0,.5,D.shape),0) for D in Ds];test("PLANTED every lash drifts freely",[p-p.mean(0) for p in Pl],Ws,1)
    for k in(1,2):test("REAL, %d common cause(s)"%k,Ds,Ws,k)
    L_=[x[3]-x[3].mean() for x in R];print("lid moves inside the openings, px (range):",[round(float(np.ptp(x[3])),1) for x in R])
    a=[];b=[];c=[];q=np.random.default_rng(1)
    for e in range(len(R)):
        t=[x for x in range(len(R)) if x!=e];l=np.concatenate([L_[x] for x in t]);D=np.concatenate([Ds[x] for x in t]);W=np.concatenate([Ws[x] for x in t]);k=(W*D*l[:,None]).sum(0)/((W*l[:,None]**2).sum(0)+5);w=Ws[e]>.3;a.append(np.abs(Ds[e])[w]);b.append(np.abs(Ds[e]-L_[e][:,None]*k)[w]);c.append(np.mean([np.abs(Ds[e]-L_[e][:,None]*k[q.permutation(N)])[w].mean() for _ in range(20)]))
    print("REAL, follows the lid height: %.2f -> %.2f px (swapped lashes %.2f), openings better %d of %d"%(np.concatenate(a).mean(),np.concatenate(b).mean(),np.mean(c),sum(y.mean()<x.mean() for x,y in zip(a,b)),len(a)))
    # smooth in time or jumps?
    s1=np.concatenate([np.abs(np.diff(r[1],axis=0)).ravel() for r in R]);print("step between neighbouring windows: median %.2f px, > 1.5 px in %.2f"%(np.median(s1),(s1>1.5).mean()));pickle.dump(R,open("detect/m2d_cause.pkl","wb"));print("CAUSEDONE")
