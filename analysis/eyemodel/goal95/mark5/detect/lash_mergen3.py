# why do lines drop out between openings? three ways to line them up: flat move | own depth (frame's turn x depth, depth frozen on the finding half) | free sideways shift up to 5 px per opening. same scrambled control for each
import sys,numpy as np,pickle
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
def rs(x,n=2.):x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1]+1e-6,n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
D=pickle.load(open("detect/lash_frames_n3.pkl","rb"));FL=D["FL"];ep=np.asarray(D["ep"]);ue=np.unique(ep);HH=np.asarray(D["H"])
def turns():
    S=pickle.load(open("detect/strand_all.pkl","rb"));C=[np.asarray(c,float) for c in S["C"]];A=np.concatenate(C);nr=np.concatenate([(lambda g:np.c_[-g[:,1],g[:,0]]/np.hypot(*g.T)[:,None])(np.gradient(c,axis=0)) for c in C]);R=np.zeros((len(HH),len(A)))
    for i,h in enumerate(HH):
        X=np.concatenate([np.asarray(x,float) for x in S["OUT"][h]["X"]]);Q=np.c_[X,np.ones(len(X))];w=np.ones(len(X))
        for _ in range(6):c=np.linalg.lstsq(Q*w[:,None],A*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(A-Q@c).T)/.7))
        R[i]=((Q@c-A)*nr).sum(1)
    R-=np.median(R,0);r=np.random.default_rng(0);z=r.normal(size=len(A))
    for _ in range(40):
        t=np.stack([np.linalg.lstsq(np.clip(1/np.maximum(np.abs(q),.7),0,1.4)[:,None]*z[:,None]*nr,np.clip(1/np.maximum(np.abs(q),.7),0,1.4)*q,rcond=None)[0] for q in R]);G=t@nr.T;z=(G*R).sum(0)/((G*G).sum(0)+1e-6);k=0
        for c in C:u=np.linspace(-1,1,len(c));z[k:k+len(c)]=np.polyval(np.polyfit(u,z[k:k+len(c)],1),u);k+=len(c)
        z=(z-z.mean())/z.std()
    print("turn per frame: median size %.2f px per unit depth, 90 %% %.2f | known lashes left over %.2f -> %.2f px (same frames)"%(np.median(np.hypot(*t.T)),np.quantile(np.hypot(*t.T),.9),np.abs(R).mean(),np.abs(R-z*(t@nr.T)).mean()),flush=True);return t
PK={e:np.nonzero(ep==e)[0][np.unique(np.linspace(0,(ep==e).sum()-1,3).round().astype(int))] for e in ue}
def sh(e,on):
    g=np.random.default_rng(700+int(e));return g.choice([-1,1],2)*g.uniform(14,46,2) if on else np.zeros(2)
ZG=[(a,b) for a in np.arange(-2,2.1,.5) for b in(-1.,0.,1.)]
def job(a):
    mode,on,seeds,vot,TT=a;global _B
    if "_B" not in globals():_B={}
    if on not in _B:_B[on]={i:[(l.min(0)-9,l.max(0)+9,cKDTree(l)) for l in(rs(x,1.5)+sh(e,on) for x in FL[i] if len(x)>=14)] for e in ue for i in PK[e]}
    B=_B[on];o=[]
    for x,i0,fz in seeds:
        g=np.gradient(x,axis=0);n=np.c_[-g[:,1],g[:,0]]/np.hypot(*g.T)[:,None];lo,hi=x.min(0),x.max(0);u=np.linspace(-1,1,len(x))
        zs=[None] if mode=="flat" else ([ZG[fz]] if fz is not None else ZG) if mode=="depth" else list(range(-5,6));s=np.zeros((len(vot),len(zs)),bool)
        for j,e in enumerate(vot):
            for f in PK[e]:
                c=[t for b0,b1,t in B[f] if (b0<=hi).all() and (b1>=lo).all()]
                if not c:continue
                for k,z in enumerate(zs):
                    if s[j,k]:continue
                    y=x if mode=="flat" else x+np.outer(z[0]+z[1]*u,TT[f]-TT[i0]) if mode=="depth" else x+z*n
                    tol=2. if mode!="shift" else 1.4
                    s[j,k]=any((t.query(y,distance_upper_bound=tol)[0]<tol).mean()>=.7 for t in c)
        if mode=="shift":o.append((s.any(1).mean(),None))
        else:q=s.mean(0);k=int(q.argmax());o.append((q[k],k if fz is None else fz))
    return o
if __name__=="__main__":
    TT=turns();al=[rs(c) for c in pickle.load(open("detect/_al_tmp.pkl","rb"))];A,B=ue[::2],ue[1::2];ATr=cKDTree(np.concatenate([rs(a,1.) for a in al]));res={}
    with ProcessPoolExecutor(11) as ex:
        go=lambda mode,on,S,v:[q for r in ex.map(job,[(mode,on,S[i:i+20],v,TT) for i in range(0,len(S),20)]) for q in r]
        for mode in("flat","depth","shift"):
            for nme,fi,co in(("half 1",A,B),("half 2",B,A)):
                R={}
                for on in(0,1):S=[(rs(x,3.)+sh(e,on),PK[e][0],None) for e in fi for x in FL[PK[e][0]] if len(x)>=14];v=go(mode,on,S,fi);R[on]=(S,np.array([q[0] for q in v]),[q[1] for q in v])
                th=np.quantile(R[1][1],.999);m="%s, %s: threshold %.2f"%(mode,nme,th)
                for on in(0,1):
                    S,v,k=R[on];K=[]
                    for i in np.argsort(-(v*np.minimum([len(s[0]) for s in S],50)**.5)):
                        if v[i]<=th:continue
                        if K and any((cKDTree(S[q][0]).query(S[i][0])[0]<4).mean()>.5 for q in K):continue
                        K.append(i)
                    c=np.array([q[0] for q in go(mode,on,[(S[i][0],S[i][1],k[i]) for i in K],co)]) if K else np.zeros(0);Lk=[S[i][0] for i,q in zip(K,c) if q>th];m+=" | %s kept %d, confirmed %d"%("SCRAMBLED" if on else "real",len(K),len(Lk))
                    if not on:
                        q=np.array([[(cKDTree(rs(l,1.)).query(a)[0]<3).mean() for l in Lk] for a in al]);new=sum(3*(ATr.query(l)[0]>5).sum() for l in Lk);m+=", the 42: one line %.2f, whole %d, NEW length %d px"%(q.max(1).mean(),(q.max(1)>=.8).sum(),new);res[mode,nme]=Lk
                print(m,flush=True);pickle.dump(res,open("detect/lash_merge3.pkl","wb"))
    print("MERGE3DONE")
