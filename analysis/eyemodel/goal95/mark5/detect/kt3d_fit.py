# rigid curved 3D clump from lid motion: six identified lashes, per frame a rigid pose, camera of the rig model (F 4764.1 px)
import os,json,numpy as np,torch,sys,itertools,warnings;warnings.filterwarnings("ignore")
from scipy.special import comb
torch.set_default_dtype(torch.float64);torch.set_num_threads(3)
R=json.load(open("detect/kt3d_ridge_long.json" if os.environ.get("KT_LONG") else "detect/kt3d_ridge.json"));NM="ABCDEF";F=4764.1;Z0=70.;K=5;ND=48;CEN=np.array([540.,560.])
FRS=[f for f in R if int(f)-42608 not in(12,18,28)];LO=[f for f in FRS if int(f)-42608>=29];HI=[f for f in FRS if int(f)-42608<=17]
def obs(f,h):
    if h=="F" and int(f)-42608==31:return np.zeros((0,2)),np.zeros(0)
    p=np.array(R[f][h]["p"],float);c=np.array(R[f][h]["c"]);u=np.linspace(0,1,len(p));k=np.isfinite(p).all(1)&(c>.05)&(u>.03)&(u<.97);return p[k]-CEN,u[k]
OB={(f,h):obs(f,h) for f in FRS for h in NM}
u=np.linspace(0,1,ND);BZ=torch.tensor(np.stack([comb(K-1,i)*u**i*(1-u)**(K-1-i) for i in range(K)],1))
def rot(w):
    a=torch.sqrt((w*w).sum(-1)+1e-12);k=w/a[...,None];z=torch.zeros_like(a);Kx=torch.stack([z,-k[...,2],k[...,1],k[...,2],z,-k[...,0],-k[...,1],k[...,0],z],-1).reshape(*a.shape,3,3);s=torch.sin(a)[...,None,None];c=torch.cos(a)[...,None,None];return torch.eye(3)+s*Kx+(1-c)*(Kx@Kx)
def proj(C,P):              # C hairs x K x 3 (mm), P frames x 6 -> frames x hairs x ND x 2 px
    X=torch.einsum("ks,hsd->hkd",BZ,C);Y=torch.einsum("fij,hkj->fhki",rot(P[:,:3]),X)+P[:,None,None,3:];z=Z0+Y[...,2];return F*Y[...,:2]/z[...,None]
def assign(M,O):            # nearest point of each predicted curve: index, normal
    d=((O[0][:,None]-M[None])**2).sum(-1);i=d.argmin(1);t=np.gradient(M,axis=0);t/=np.hypot(*t.T)[:,None]+1e-9;return i,np.c_[-t[i,1],t[i,0]],t[i]
def lm(C,P,pairs,free_shape,it=25,flat=False):
    """pairs: list of (frame index, hair index, obs)"""
    C=C.copy();P=P.copy();last=None;mu=1e-2
    fi=np.concatenate([np.full(len(o[0]),a) for a,b,o in pairs]);hi=np.concatenate([np.full(len(o[0]),b) for a,b,o in pairs]);O=np.concatenate([o[0] for *_,o in pairs]);U=np.concatenate([o[1] for *_,o in pairs])
    for k in range(it):
        with torch.no_grad():M=proj(torch.tensor(C),torch.tensor(P)).numpy()
        I=np.zeros(len(O),int);N=np.zeros((len(O),2));T=np.zeros((len(O),2));n=0
        for a,b,o in pairs:m=len(o[0]);I[n:n+m],N[n:n+m],T[n:n+m]=assign(M[a,b],o);n+=m
        J0=np.clip((U*(ND-1)).round().astype(int),0,ND-1);r0=((O-M[fi,hi,I])*N).sum(1);w=np.sqrt(np.minimum(1,1.5/np.maximum(np.abs(r0),1e-9)))
        tN,tT,tO,tw=map(torch.tensor,(N,T,O,w));sp=P.size;nc=C.size if free_shape else 0
        def res(x):
            Cx=x[:nc].reshape(C.shape) if free_shape else torch.tensor(C);Px=x[nc:].reshape(P.shape);M=proj(Cx,Px);a=((tO-M[fi,hi,I])*tN).sum(1)*tw;b=.03*((tO-M[fi,hi,J0])*tT).sum(1);q=[a,b,1.*Px[:,:3].reshape(-1)*.5]
            if free_shape:q+=[.6*(Cx[:,2:]-2*Cx[:,1:-1]+Cx[:,:-2]).reshape(-1),(5. if flat else .15)*Cx[...,2].reshape(-1),.5*Px[:,5]]
            return torch.cat(q)
        x=torch.tensor(np.r_[C.ravel(),P.ravel()] if free_shape else P.ravel());r=res(x);c=float((r*r).sum())
        if last is not None and abs(last-c)<1e-5*c and k>6:break
        J=torch.func.jacfwd(res)(x);A=J.T@J;g=J.T@r;ok=False
        for _ in range(6):
            d=torch.linalg.solve(A+mu*torch.diag(torch.diag(A)+1e-6),-g);r2=res(x+d);c2=float((r2*r2).sum())
            if c2<c:ok=True;mu=max(mu/4,1e-7);break
            mu*=6
        if not ok:break
        x=(x+d).numpy();last=c2
        if free_shape:C=x[:nc].reshape(C.shape)
        P=x[nc:].reshape(P.shape)
    return C,P
def initC(f):
    C=np.zeros((6,K,3))
    for j,h in enumerate(NM):
        p=np.array(R[f][h]["p"],float);k=np.isfinite(p).all(1);q=p[k]-CEN;t=np.linspace(0,1,len(p))[k];B=np.stack([comb(K-1,i)*t**i*(1-t)**(K-1-i) for i in range(K)],1);C[j,:,:2]=np.linalg.lstsq(B.T@B+1e-3*np.eye(K),B.T@q,rcond=None)[0]*Z0/F
    return C
def shape(fr,seeds=4,flat=False):
    """start: flat lines of a middle frame with small random depths; both depth signs tried; best kept"""
    best=None;ref=fr[len(fr)//2];pr=[(i,j,OB[f,h]) for i,f in enumerate(fr) for j,h in enumerate(NM) if len(OB[f,h][0])>3];C0=initC(ref);c0=np.array([np.mean([np.nanmean(np.array(R[f][h]["p"],float),0) for h in NM],0) for f in fr])
    for s in range(1 if flat else seeds):
        g=np.random.default_rng(s);C=C0.copy()
        if not flat:C[...,2]=g.normal(0,1.5,(6,1))+g.normal(0,1.5)*np.linspace(-1,1,K)**2
        P=np.zeros((len(fr),6));P[:,3:5]=(c0-c0[len(fr)//2])*Z0/F;P[:,:3]=g.normal(0,.03,(len(fr),3));C,P=lm(C,P,pr,True,40,flat);e=errs(C,P,pr)
        if best is None or np.mean(np.minimum(e,5))<best[0]:best=(np.mean(np.minimum(e,5)),C,P)
    return best
def errs(C,P,pr):
    with torch.no_grad():M=proj(torch.tensor(C),torch.tensor(P)).numpy()
    e=[]
    for a,b,o in pr:i,n,_=assign(M[a,b],o);e.append(np.abs(((o[0]-M[a,b][i])*n).sum(1)))
    return np.concatenate(e)
def pose(C,f,S,starts):
    pr=[(0,j,OB[f,NM[j]]) for j in S if len(OB[f,NM[j]][0])>3];best=None
    for P0 in starts:
        q,P=lm(C,P0[None],pr,False,20);e=np.mean(np.minimum(errs(C,P,pr),5))
        if best is None or e<best[0]:best=(e,P)
    return best[1]
def affine(f,S,Tst,train):
    """best 2D affine warp of a training frame's measured lines: chosen by the given lashes S"""
    best=None
    for g in train:
        L={j:np.array(R[g][NM[j]]["p"],float)-CEN for j in range(6)};L={j:p[np.isfinite(p).all(1)] for j,p in L.items()}
        if any(len(L[j])<5 or len(OB[f,NM[j]][0])<4 for j in S):continue
        A=np.array([[1,0,0],[0,1,0.]]);A[:,2]=np.mean([OB[f,NM[j]][0].mean(0) for j in S],0)-np.mean([L[j].mean(0) for j in S],0)
        for _ in range(25):
            H,y=[],[]
            for j in S:
                m=L[j]@A[:,:2].T+A[:,2];i,n,t=assign(m,OB[f,NM[j]]);p=np.c_[L[j][i],np.ones(len(i))];r=((OB[f,NM[j]][0]-m[i])*n).sum(1);w=np.minimum(1,1.5/np.maximum(np.abs(r),1e-9))**.5;H.append(np.c_[p*n[:,:1],p*n[:,1:]]*w[:,None]);y.append((r+(m[i]*n).sum(1))*w);u_=OB[f,NM[j]][1];k=np.clip((u_*(len(m)-1)).round().astype(int),0,len(m)-1);p=np.c_[L[j][k],np.ones(len(k))];H.append(.03*np.c_[p*t[:,:1],p*t[:,1:]]);y.append(.03*(OB[f,NM[j]][0]*t).sum(1))
            H,y=np.vstack(H),np.concatenate(y);D=np.diag([300,300,1,300,300,1.])*.02;A=np.linalg.solve(H.T@H+D**2*.25,H.T@y+D**2*.25@np.array([1,0,A[0,2],0,1,A[1,2]])).reshape(2,3)
        def e(js):
            o=[]
            for j in js:
                if len(OB[f,NM[j]][0])<4 or len(L[j])<5:continue
                m=L[j]@A[:,:2].T+A[:,2];i,n,_=assign(m,OB[f,NM[j]]);o.append(np.abs(((OB[f,NM[j]][0]-m[i])*n).sum(1)))
            return np.concatenate(o) if o else np.zeros(0)
        v=np.mean(np.minimum(e(S),5))
        if best is None or v<best[0]:best=(v,e(Tst),g)
    return best[1]
SPL=[((0,3,5),(1,2,4)),((1,2,4),(0,3,5)),((0,2,5),(1,3,4)),((1,3,4),(0,2,5))]
def run(train,test,tag):
    b=shape(train);fl=shape(train,flat=True);E={"3D":[],"flat 3D":[],"2D warp":[]};pf={}
    for f in test:
        for S,T in SPL:
            if any(len(OB[f,NM[j]][0])<4 for j in S):continue
            pr=[(0,j,OB[f,NM[j]]) for j in T if len(OB[f,NM[j]][0])>3]
            if not pr:continue
            near=np.argsort([abs(int(g)-int(f)) for g in train])[[0,len(train)//2,-1]]
            for n,q in(("3D",b),("flat 3D",fl)):
                st=[]
                for i in near:
                    P0=q[2][i].copy();M=proj(torch.tensor(q[1]),torch.tensor(P0[None])).numpy()[0];P0[3:5]+=np.mean([OB[f,NM[j]][0].mean(0)-M[j].mean(0) for j in S],0)*Z0/F;st.append(P0)
                P=pose(q[1],f,S,st);e=errs(q[1],P,pr);E[n].append(e);pf.setdefault(f,{}).setdefault(n,[]).append(e.mean())
            e=affine(f,S,T,train);E["2D warp"].append(e);pf[f].setdefault("2D warp",[]).append(e.mean())
    print("%s | train %d test %d frames | fit error 3D %.2f, flat %.2f px"%(tag,len(train),len(test),b[0],fl[0]))
    for n,v in E.items():v=np.concatenate(v);print("    %-8s mean %.2f  median %.2f  90 %% %.2f px"%(n,v.mean(),np.median(v),np.percentile(v,90)))
    print("    by frame:"," ".join("%d:%s"%(int(f)-42608,"/".join("%.1f"%np.mean(p[n]) for n in E)) for f,p in pf.items()),flush=True);return b,E
if __name__=="__main__":
    import pickle;print("noise floor (still pairs, affine on ALL six lashes):",{p:round(float(affine(str(42608+p[0]),*2*[[j for j in range(6) if min(len(OB[str(42608+p[0]),NM[j]][0]),len(OB[str(42608+p[1]),NM[j]][0]))>4]],[str(42608+p[1])]).mean()),2) for p in((10,9),(16,15),(35,34),(36,35))},flush=True)
    te=FRS[1::3];tr=[f for f in FRS if f not in te];o={}
    o["thirds"]=run(tr,te,"every third frame held out");o["lo->hi"]=run(LO,HI,"shape from 29-42, predict 5-17");o["hi->lo"]=run(HI,LO,"shape from 5-17, predict 29-42");pickle.dump(o,open("detect/kt3d_fit.pkl","wb"))
