# T17: one lash or two, in the picture itself. profile across the pair (24-px sections, windows of <= 4 frames), one line of free width against two lines (free distance and ratio). shapes from half of the openings, judged on the other half and back. planted single (also wide) and double lines beside the real ones give both error rates; limits from half of the plants, reported on the rest
import sys;s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/five_tricks.py").read();exec(s.split('\nif __name__=="__main__":')[0])
import cv2,os
from scipy.ndimage import map_coordinates as mc
QF=np.arange(-9,9.01,.25);SH=np.arange(-3,3.01,.25);HG=np.asarray(Da["H"])
def affs():
    O=pickle.load(open("detect/strand_all.pkl","rb"));Cc=np.concatenate([np.asarray(c,float) for c in O["C"]]);co={}
    for f,o in O["OUT"].items():
        X=np.concatenate([np.asarray(x,float) for x in o["X"]]);A=np.c_[Cc,np.ones(len(Cc))];w=np.ones(len(X))
        for _ in range(6):c=np.linalg.lstsq(A*w[:,None],X*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(X-A@c).T)/.7))
        co[int(f)]=c
    return co
WN=[(e,k) for e in ue for F in [np.nonzero(ep==e)[0]] for k in np.array_split(F,max(1,int(np.ceil(len(F)/4))))]
def prof(mid,add=None,seed=0):   # windows x sections x offsets ; add = list of (offset, sigma, grey)
    global _I
    if "_I" not in globals():
        AF=affs();_I={}
        for f in HG:
            f=int(f);p=("fresh2/" if f>=56000 else "fresh/")+f"{f}.png";I=cv2.imread(p if os.path.exists(p) else f"f/{f}.png",0)
            if f in AF and I is not None:_I[f]=(cv2.GaussianBlur(I.astype(np.float32),(0,0),.5),AF[f])
    r=np.random.default_rng(seed);t=np.gradient(mid,axis=0);t/=np.hypot(*t.T)[:,None];n=np.c_[-t[:,1],t[:,0]];P=(mid[:,None]+QF[None,:,None]*n[:,None]).reshape(-1,2);A=np.c_[P,np.ones(len(P))];ns=max(1,len(mid)//8);o=np.full((len(WN),ns,len(QF)),np.nan)
    for w,(e,K) in enumerate(WN):
        d=r.normal(0,.7);v=[]
        for k in K:
            q=_I.get(int(HG[k]))
            if q is None:continue
            a=A@q[1];z=mc(q[0],[a[:,1],a[:,0]],order=1,mode="nearest").reshape(len(mid),-1)
            if add:
                j=d+r.normal(0,.25);z=z.copy()
                for c,sg,g in add:z-=g*np.exp(-.5*((QF-c-j)/sg)**2)
            v.append(z)
        if v:v=np.mean(v,0);o[w]=[v[a*8:a*8+8].mean(0) for a in range(ns)]
    return o
G_=lambda q,sg:np.exp(-.5*(q/sg)**2)
S1=[("1",sg,0,0) for sg in(.8,1.,1.25,1.5,1.8,2.2,2.7,3.3,4.)];S2=[("2",sg,d,r) for sg in(.8,1.,1.25,1.5,1.8,2.2,2.7,3.3,4.) for d in np.arange(2.,8.1,.5) for r in(.4,.65,1.,1.5,2.5)]
def bank(S):
    o=[]
    for m,sg,d,r in S:o.append([-(G_(QF-s,sg) if m=="1" else (G_(QF-s+d/2,sg)+r*G_(QF-s-d/2,sg))/max(1,r)) for s in SH])
    B=np.array(o);base=np.c_[np.ones(len(QF)),QF/9,(QF/9)**2];Qb=np.linalg.qr(base)[0];B=B-(B@Qb)@Qb.T;return B/np.linalg.norm(B,axis=-1,keepdims=True),Qb
B1,QB=bank(S1);B2,_=bank(S2)
def score(o):   # -> z of two against one on unseen openings, per pair
    W=np.array([e for e,_ in WN]);sg=np.nanstd(o)+1e-6;Y=o-(np.nan_to_num(o)@QB)@QB.T;ok=np.isfinite(o[:,:,0]);r1=[];r2=[]
    R=[]
    for B in(B1,B2):c=np.clip(np.einsum("wsq,mhq->wsmh",np.nan_to_num(Y),B),0,None).max(3)**2;R.append(np.where(ok[...,None],c,0).sum(1))   # explained power per window and shape
    half=np.isin(W,ue[::2]);g=np.zeros(len(W));sh_=[]
    for a,b in((half,~half),(~half,half)):m1,m2=R[0][a].sum(0).argmax(),R[1][a].sum(0).argmax();g[b]=R[1][b,m2]-R[0][b,m1];sh_.append((S1[m1][1],S2[m2][2]))
    tot=np.where(ok,(np.nan_to_num(Y)**2).sum(2),0).sum();G=np.array([g[W==e].sum() for e in ue]);return G.sum()/(G.std(ddof=1)*np.sqrt(len(G))+1e-9),G.sum()/tot,sh_
def mids(x,y):
    d,k=cKDTree(rs(y,1.)).query(x);m=d<8;return rs((x[m]+rs(y,1.)[k[m]])/2) if m.sum()>=8 else None
def job(a):mid,add,seed=a;return score(prof(mid,add,seed))
if __name__=="__main__":
    t0=time.time();R=pickle.load(open("detect/five_tricks.pkl","rb"));D=pickle.load(open("detect/five_doubles.pkl","rb"));F_=R["grown"];allT=cKDTree(np.concatenate([rs(x,1.) for x in F_+al]));r=np.random.default_rng(0);J=[];lab=[]
    while len(J)<480:   # plants: beside known lines, at least 5 px from any list line on average
        x=F_[r.integers(len(F_))];x=x[:max(9,min(len(x),int(r.integers(12,28))))];t=x[-1]-x[0];n=np.array([-t[1],t[0]])/np.hypot(*t);m=x+n*r.choice([-1,1])*r.uniform(8,22)
        if np.median(allT.query(m)[0])<4:continue
        k=len(J)%4;g=r.uniform(4,9);d=[0,0,r.uniform(3,4.5),r.uniform(4.5,7)][k];sg=r.uniform(1,2.2);add=[(0,sg,g)] if k==0 else [(0,r.uniform(2.2,3.3),g)] if k==1 else [(-d/2,sg,g),(d/2,sg,g*r.uniform(.6,1.4))];J.append((rs(m),add,len(J)));lab.append(k)
    lab=np.array(lab);Pr=[(i,j,d,mids(*sorted((F_[i],F_[j]),key=len))) for i,j,d in D["P"]];Pr=[p for p in Pr if p[3] is not None];Pk=[(i,j,d,mids(*sorted((al[i],al[j]),key=len))) for i,j,d in D["Pk"]];Pk=[p for p in Pk if p[3] is not None]
    with ProcessPoolExecutor(12) as ex:
        a=list(ex.map(job,J,chunksize=4));z=np.array([q[0] for q in a]);tr=np.arange(len(z))%8<4;one=lab<2
        for k,nm in enumerate(("one thin line","one wide line","two, 3-4.5 px","two, 4.5-7 px")):print("PLANTED %-16s z median %.1f, 10-90 %% %.1f to %.1f"%(nm,np.median(z[lab==k]),*np.quantile(z[lab==k],[.1,.9])))
        hi=np.quantile(z[tr&one],.95);lo=np.quantile(z[tr&~one],.05);print("limits: two above %.1f, one below %.1f"%(hi,lo));T=~tr
        say=lambda v:"one %.2f, two %.2f, cannot tell %.2f"%tuple(np.mean(q) for q in((v<min(lo,hi)),(v>max(lo,hi)),((v>=min(lo,hi))&(v<=max(lo,hi)))));print("other plants: true ONE ->",say(z[T&one]),"| true TWO (3-4.5) ->",say(z[T&(lab==2)]),"| true TWO (4.5-7) ->",say(z[T&(lab==3)]),flush=True)
        b=list(ex.map(job,[(p[3],None,0) for p in Pk]));print("your confirmed neighbours:",[("%s-%s"%p[:2],round(p[2],1),round(q[0],1)) for p,q in zip(Pk,b)],"->",say(np.array([q[0] for q in b])))
        c=list(ex.map(job,[(p[3],None,0) for p in Pr]));v=np.array([q[0] for q in c]);print("list pairs (%d) -> %s"%(len(v),say(v)))
        import collections;print("best width of ONE line, real pairs:",collections.Counter(float(h[0]) for q in c for h in q[2]),"| best distance:",collections.Counter(float(h[1]) for q in c for h in q[2]))
        for p,q in sorted(zip(Pr,c),key=lambda w:w[1][0]):print("  G%d-G%d %.1f px: z %.1f, best width / distance in the halves %s"%(p[0],p[1],p[2],q[0],q[2]))
    pickle.dump(dict(Pr=Pr,c=c,lo=lo,hi=hi,Pk=Pk,b=b),open("detect/one_two2.pkl","wb"));print("ONETWODONE %.0f s"%(time.time()-t0))
