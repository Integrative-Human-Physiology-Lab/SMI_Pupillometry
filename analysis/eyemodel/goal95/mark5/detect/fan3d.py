# one stiff curved 3D fan per clip from ALL lash lines; pose per frame; across-line distance only. fan3d.py CLIP(1-5)
import sys,pickle,json,numpy as np,time
from scipy.special import comb
F,Z0,K,ND=4764.1,70.,4,40;CEN=np.array([540.,560.]);u=np.linspace(0,1,ND);BZ=np.stack([comb(K-1,i)*u**i*(1-u)**(K-1-i) for i in range(K)],1);HUB=1.5
def rot(w):
    a=np.sqrt((w*w).sum(-1)+1e-14);k=w/a[...,None];z=0*a;X=np.stack([z,-k[...,2],k[...,1],k[...,2],z,-k[...,0],-k[...,1],k[...,0],z],-1).reshape(*a.shape,3,3);return np.eye(3)+np.sin(a)[...,None,None]*X+(1-np.cos(a))[...,None,None]*(X@X)
def proj(C,P,h,f,q):        # control pts of hair h, pose of frame f, curve index q (one row per observation)
    X=np.einsum("nk,nkd->nd",BZ[q],C[h]);Y=np.einsum("nij,nj->ni",rot(P[:,:3])[f],X)+P[f,3:];return F*Y[:,:2]/(Z0+Y[:,2])[:,None]
def curves(C,P):
    X=np.einsum("ks,hsd->hkd",BZ,C);Y=np.einsum("fij,hkj->fhki",rot(P[:,:3]),X)+P[:,None,None,3:];return F*Y[...,:2]/(Z0+Y[...,2:])
class Obs:
    def __init__(s,V,ks,fr,only=None):
        r=[]
        for a,f in enumerate(fr):
            for b,k in enumerate(ks):
                if (only is None or b in only) and f in V[k]:
                    p=V[k][f];n=len(p);i=np.arange(1,n-1,3);r.append(np.c_[np.full(len(i),a),np.full(len(i),b),p[i]-CEN,i/(n-1)])
        r=np.concatenate(r);s.f,s.h=r[:,0].astype(int),r[:,1].astype(int);s.p=r[:,2:4];s.u=r[:,4]
def match(C,P,o):
    M=curves(C,P)[o.f,o.h];q=((o.p[:,None]-M)**2).sum(-1).argmin(1);T=np.gradient(M,axis=1);n=np.arange(len(q));t=T[n,q];t/=np.hypot(*t.T)[:,None]+1e-9;return q,np.c_[-t[:,1],t[:,0]],t,((o.p-M[n,q])*np.c_[-t[:,1],t[:,0]]).sum(1)
def fit(C,P,o,shape=True,it=40,zw=.15,mu=1e-2):
    C,P=C.copy(),P.copy();nh,nf=len(C),len(P);nc=nh*K*3 if shape else 0;N=nc+nf*6;last=None;S2=np.zeros((K-2,K));[S2.__setitem__((i,slice(i,i+3)),[1,-2,1]) for i in range(K-2)]
    R1=np.kron(np.eye(nh),np.kron(.36*S2.T@S2,np.eye(3)))+np.diag(np.tile([0,0,zw**2],nh*K)) if shape else np.zeros((0,0));R2=np.diag(np.tile([.25,.25,.25,0,0,.25 if shape else 0.0],nf))*1.
    def cost(C,P):
        r=np.abs(match(C,P,o)[3]);x=np.r_[C.ravel(),P.ravel()] if shape else P.ravel();R=np.zeros((N,N));R[:nc,:nc]=R1;R[nc:,nc:]=R2;return np.where(r<HUB,r*r,2*HUB*r-HUB*HUB).sum()+x@R@x,R,x
    c,R,x=cost(C,P)
    for k in range(it):
        q,n,t,r=match(C,P,o);w=np.minimum(1,HUB/np.maximum(abs(r),1e-9));q0=np.clip((o.u*(ND-1)).round().astype(int),0,ND-1);b0=proj(C,P,o.h,o.f,q);b1=proj(C,P,o.h,o.f,q0);e2=((o.p-b1)*t).sum(1);A=np.zeros((N,N));g=np.zeros(N);cols=[];e=1e-5
        if shape:
            for i in range(K):
                for d in range(3):D=C.copy();D[:,i,d]+=e;cols.append((((proj(D,P,o.h,o.f,q)-b0)*n).sum(1)/e,((proj(D,P,o.h,o.f,q0)-b1)*t).sum(1)/e))
        for d in range(6):D=P.copy();D[:,d]+=e;cols.append((((proj(C,D,o.h,o.f,q)-b0)*n).sum(1)/e,((proj(C,D,o.h,o.f,q0)-b1)*t).sum(1)/e))
        J1=np.stack([a for a,_ in cols],1);J2=np.stack([a for _,a in cols],1);m=K*3 if shape else 0;H=np.einsum("ni,n,nj->nij",J1,w,J1)+.0009*np.einsum("ni,nj->nij",J2,J2);G=J1*(w*r)[:,None]+.0009*J2*e2[:,None];ix=np.c_[o.h[:,None]*m+np.arange(m)[None],nc+o.f[:,None]*6+np.arange(6)[None]] if shape else o.f[:,None]*6+np.arange(6)[None]
        np.add.at(g,ix.ravel(),G.ravel());np.add.at(A.reshape(-1),(ix[:,:,None]*N+ix[:,None,:]).ravel(),H.ravel());A+=R;g-=R@x;ok=False
        for _ in range(7):
            d=np.linalg.solve(A+mu*np.diag(np.diag(A)+1e-6),g);y=x+d;C2=y[:nc].reshape(C.shape) if shape else C;P2=y[nc:].reshape(P.shape);c2,_,_=cost(C2,P2)
            if c2<c:ok=True;mu=max(mu/4,1e-8);break
            mu*=6
        if not ok:break
        C,P,x=C2,P2,y;stop=c-c2<1e-4*c and k>8;c=c2
        if stop:break
    return C,P,c
def start(V,ks,fr,seed,flat):
    g=np.random.default_rng(seed);nh=len(ks);C=np.zeros((nh,K,3));mid=fr[len(fr)//2]
    for b,k in enumerate(ks):
        f=min(V[k],key=lambda q:abs(q-mid));p=V[k][f]-CEN;t=np.linspace(0,1,len(p));B=np.stack([comb(K-1,i)*t**i*(1-t)**(K-1-i) for i in range(K)],1);C[b,:,:2]=np.linalg.lstsq(B.T@B+1e-3*np.eye(K),B.T@p,rcond=None)[0]*Z0/F
    if not flat:C[...,2]=g.normal(0,.6,(nh,1))+g.normal(0,2.5)*np.linspace(0,1,K)+g.normal(0,1.5)*np.linspace(-1,1,K)**2
    P=np.zeros((len(fr),6));P[:,:3]=g.normal(0,.02,(len(fr),3))
    for a,f in enumerate(fr):
        d=[V[k][f].mean(0)-V[k][min(V[k],key=lambda q:abs(q-mid))].mean(0) for k in ks if f in V[k]];P[a,3:5]=np.median(d,0)*Z0/F if d else 0
    return C,P
def poses(C,V,ks,f,S,starts):
    o=Obs(V,ks,[f],set(S));best=None
    for p in starts:
        _,P,c=fit(C,p[None],o,False,25)
        if best is None or c<best[1]:best=(P,c)
    return best[0]
def err(C,P,V,ks,f,S):
    try:o=Obs(V,ks,[f],set(S))
    except ValueError:return np.zeros(0)
    return abs(match(C,P,o)[3])
def warp(V,ks,f,S,T,train):
    """2D affine warp of training frames' lines, chosen and fitted on the given lashes"""
    best=(9e9,np.zeros(0))
    for g in sorted(train,key=lambda q:abs(q-f))[:6]:
        ok=lambda js:[j for j in js if f in V[ks[j]] and g in V[ks[j]]];s=ok(S)
        if len(s)<3:continue
        A=np.array([[1.,0,0],[0,1,0]]);A[:,2]=np.median([V[ks[j]][f].mean(0)-V[ks[j]][g].mean(0) for j in s],0);c0=np.mean([V[ks[j]][g].mean(0) for j in s],0)
        def res(js,A):
            X=[];r=[];n_=[]
            for j in js:
                q=V[ks[j]][g];m=(q-c0)@A[:,:2].T+c0+A[:,2];o=V[ks[j]][f][1:-1:3];i=((o[:,None]-m[None])**2).sum(-1).argmin(1);t=np.gradient(m,axis=0);t/=np.hypot(*t.T)[:,None]+1e-9;n=np.c_[-t[i,1],t[i,0]];X.append(q[i]-c0);n_.append(n);r.append(((o-m[i])*n).sum(1))
            return np.concatenate(X),np.concatenate(n_),np.concatenate(r)
        for _ in range(20):
            X,n,r=res(s,A);w=np.minimum(1,HUB/np.maximum(abs(r),1e-9));J=np.c_[n[:,:1]*np.c_[X,np.ones(len(X))],n[:,1:]*np.c_[X,np.ones(len(X))]];A=A+np.linalg.solve((J*w[:,None]).T@J+np.diag([30.,30,.01,30,30,.01]),J.T@(w*r)).reshape(2,3)
        c=np.minimum(abs(res(s,A)[2]),5).mean();t_=ok(T)
        if c<best[0] and t_:best=(c,abs(res(t_,A)[2]))
    return best[1]
if __name__=="__main__":
    t0=time.time();c=int(sys.argv[1])-1;V=pickle.load(open("detect/fan_data.pkl","rb"))[c];ks=sorted(V,key=lambda k:np.median([p[:,0].mean() for p in V[k].values()]));fr=sorted({f for v in V.values() for f in v});fr=[f for f in fr if sum(f in V[k] for k in ks)>=.6*len(ks)]
    te=[f for i,f in enumerate(fr) if (i//4)%4==2];tr=[f for f in fr if all(abs(f-g)>1 for g in te)];tr=tr[::max(1,len(tr)//24)];print("clip",c+1,"lines",len(ks),"train frames",len(tr),"hidden",len(te),flush=True);o=Obs(V,ks,tr);S_=[]
    for s in range(8):C,P=start(V,ks,tr,s,False);C,P,k=fit(C,P,o);S_.append((k,C,P));print("  start",s,"cost %.0f"%k,"train miss %.2f"%abs(match(C,P,o)[3]).mean(),"depth range %.1f mm"%np.ptp(C[...,2]),"%.0f s"%(time.time()-t0),flush=True)
    S_.sort(key=lambda q:q[0]);C,P=start(V,ks,tr,0,True);fl=fit(C,P,o,zw=5.);print("  flat cost %.0f miss %.2f"%(fl[2],abs(match(fl[0],fl[1],o)[3]).mean()));H={0:[],1:[]};n=len(ks);H=[(range(0,n,2),range(1,n,2)),(range(1,n,2),range(0,n,2))];E={"3D":[],"flat":[],"2D warp":[]}
    for f in te:
        for S,T in H:
            for nm,(C,P) in (("3D",S_[0][1:]),("flat",fl[:2])):
                i=np.argsort([abs(g-f) for g in tr])[:4];p=poses(C,V,ks,f,S,P[i]);E[nm].append(err(C,p,V,ks,f,T))
            E["2D warp"].append(warp(V,ks,f,S,T,tr))
    pickle.dump(dict(ks=ks,tr=tr,te=te,sol=S_,flat=fl,E=E),open(f"detect/fan3d_{c+1}.pkl","wb"))
    for nm,e in E.items():a=np.concatenate(e);print("  HIDDEN lashes in hidden frames, %-8s mean %.2f median %.2f px, < 1 px %.0f%%"%(nm,a.mean(),np.median(a),100*(a<1).mean()))
    d=[np.mean(a)-np.mean(b) for a,b in zip(E["3D"],E["2D warp"]) if len(a) and len(b)];print("  3D better than 2D warp in %d of %d frame halves | %.0f s"%(sum(x<0 for x in d),len(d),time.time()-t0))
