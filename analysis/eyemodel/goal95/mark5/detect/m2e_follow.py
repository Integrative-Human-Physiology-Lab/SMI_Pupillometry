# M2e. follow each lash through time: response of a line at every offset and tilt per frame, smooth path (jumps cost), against one fixed place. blocks of 3 frames left out and predicted from the frames around them. planted lines with known drift give the true error; settings chosen on planted (lashes 0-20), reported on planted 21-41, then real
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/m2b_direct.py").read();exec(s.split('\nif __name__=="__main__":')[0])
OFS=np.arange(-4,4.01,.1);TT=np.array([-1.,-.5,0.,.5,1.])
def resp(S):   # one strip -> offsets x tilts
    Q=S-g1(S,16,axis=1);R=-np.apply_along_axis(lambda v:np.convolve(v,KW,"same"),1,Q);R=np.minimum(R,np.quantile(R,.98));n=len(R);u=np.linspace(-1,1,n);return np.stack([mc(R,[np.repeat(np.arange(n)[:,None],len(OFS),1),(OFS[None]+t*u[:,None]-QF[0])/.25],order=1,mode="nearest").mean(0) for t in TT],1)
def path(E_,lam,pw):   # E_ frames x offsets (nan rows = left out); cost lam*|step/.1|^pw capped
    A=np.abs(OFS[:,None]-OFS[None]);C=lam*np.minimum(A**pw,1.5**pw);n=len(E_);V=np.nan_to_num(E_);c=V[0].copy();bk=[]
    for t in range(1,n):M=c[:,None]-C;k=M.argmax(0);bk.append(k);c=M.max(0)+V[t]
    z=[int(c.argmax())]
    for k in bk[::-1]:z.append(int(k[z[-1]]))
    return OFS[np.array(z[::-1])]
PR3=-.03*np.abs(OFS)
def ev(Es,lam,pw,true=None):   # Es frames x offsets x tilts
    n=len(Es);T_=Es.mean(0).max(0).argmax();E1=Es[:,:,T_];sc_=np.median(E1.max(1)-np.median(E1,1))+1e-6;E1=E1/sc_+PR3[None]*.3;full=path(E1,lam,pw);fx=OFS[(E1.mean(0)).argmax()];o=[]
    for a in range(0,n-2,3):
        b=slice(a,a+3);m=E1.copy();m[b]=np.nan;p=path(m,lam,pw)[b].mean();fo=OFS[np.nanmean(m,0).argmax()];y=OFS[E1[b].mean(0).argmax()];tr=np.nan if true is None else true[b].mean();o.append((p-y,fo-y,p-tr,fo-tr,full[b].mean()-tr,y-tr))
    return full,fx,np.array(o)
def job5(e):
    AF=affs();T=dens(np.nonzero(ep==e)[0]);Uc,_=cost(T,.012);z,m=solve(Uc,.02,.4);Yj=[list(moves(al[i]))[z[i]][1] for i in range(N)];st=strips(e,Yj,AF);r=np.random.default_rng(int(e)+7);n=len(st);RE=[];PL=[]
    for i in range(N):
        RE.append(np.array([resp(q[i]) for q in st]).astype(np.float32));u=np.linspace(-1,1,len(Yj[i]));sp=r.choice([-3.,3.])
        for amp in(4,8):
            d=np.cumsum(r.normal(0,1,n));d=g1(d,2,mode="nearest");d=(d-d.mean())/max(np.ptp(d),1e-6)*r.uniform(.3,2.);S=[]
            for t,q in enumerate(st):x=QF[None]-(sp+d[t]+r.normal(0,.2));S.append(np.roll(0*q[i],0)+q[i]-amp*np.exp(-.5*(x/1.1)**2))
            S=[mc(v,[np.repeat(np.arange(len(v))[:,None],len(QF),1),np.repeat(((QF+sp-QF[0])/.25)[None],len(v),0)],order=1,mode="nearest") for v in S];PL.append((i,amp,d,np.array([resp(v) for v in S]).astype(np.float32)))
    return int(e),n,RE,PL,m
def one(a):Es,l,p,t=a;return ev(Es,l,p,t)[2]
if __name__=="__main__":
    with ProcessPoolExecutor(12) as ex:
        R=list(ex.map(job5,Lg));CF=[(l,p) for p in(1,2) for l in(.1,.3,1,3,10)];sm=lambda v:"%.2f/%.2f"%(np.abs(v).mean(),np.median(np.abs(v)));best=None
        def run(sel,l,p):return np.concatenate(list(ex.map(one,[(x[3],l,p,x[2]) for r in R for x in r[3] if sel(x)],chunksize=8)))
        for l,p in CF:
            o=run(lambda x:x[0]<21,l,p);print("choose: cost %.1f, power %d | left-out block against truth %s"%(l,p,sm(o[:,2])),flush=True)
            if best is None or np.abs(o[:,2]).mean()<best[0]:best=(np.abs(o[:,2]).mean(),l,p)
        _,l,p=best;print("chosen",l,p)
        for amp in(4,8):o=run(lambda x:x[0]>=21 and x[1]==amp,l,p);print("PLANTED %d grey, mean/median px against truth: fixed place %s | followed, block left out %s | followed, all frames %s | block read alone %s || against the block's own reading (as for real): fixed %s, followed %s"%(amp,sm(o[:,3]),sm(o[:,2]),sm(o[:,4]),sm(o[:,5]),sm(o[:,1]),sm(o[:,0])))
        J=[(r[0],i) for r in R for i in range(N)];O_=list(ex.map(one,[(r[2][i],l,p,None) for r in R for i in range(N)],chunksize=8));st_=np.array([r[4][i] for r in R for i in range(N)]);a=np.concatenate(O_);print("REAL, block left out against its own reading: fixed place %s | followed %s"%(sm(a[:,1]),sm(a[:,0])))
        b=np.concatenate([o for o,k in zip(O_,st_>=np.median(st_)) if k]);print("REAL, surer half: fixed %s | followed %s | within .3 px: %.2f against %.2f"%(sm(b[:,1]),sm(b[:,0]),(np.abs(b[:,0])<.3).mean(),(np.abs(b[:,1])<.3).mean()));ob=[(np.abs(np.concatenate([O_[k] for k in range(len(J)) if J[k][0]==r[0]])[:,0]).mean(),np.abs(np.concatenate([O_[k] for k in range(len(J)) if J[k][0]==r[0]])[:,1]).mean()) for r in R];print("openings better when followed: %d of %d"%(sum(x<y for x,y in ob),len(ob)))
    pickle.dump(dict(l=l,p=p,R=[(r[0],r[1],r[2],r[4]) for r in R]),open("detect/m2e_follow.pkl","wb"));print("FOLLOWDONE")
