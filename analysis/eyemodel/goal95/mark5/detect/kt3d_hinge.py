# kt3d_fit.py + hinge: a lid pose is one number (how far it is lifted). Rotation and depth of a new frame are tied to the straight line through the training poses, as a function of the clump's image position. Whole lid positions left out.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from kt3d_fit import *
import kt3d_fit as K3
def lmp(C,P0,pr,mu0,sd,it=25):         # pose only, with prior mu0,sd on (rotation 3, tz)
    P=P0.copy();O=np.concatenate([o[0] for *_,o in pr]);U=np.concatenate([o[1] for *_,o in pr]);hi=np.concatenate([np.full(len(o[0]),b) for a,b,o in pr]);J0=np.clip((U*(ND-1)).round().astype(int),0,ND-1);tC=torch.tensor(C);m0=torch.tensor(mu0);s0=torch.tensor(sd);mu=1e-2
    for k in range(it):
        with torch.no_grad():M=proj(tC,torch.tensor(P[None])).numpy()[0]
        I=np.zeros(len(O),int);N=np.zeros((len(O),2));T=np.zeros((len(O),2));n=0
        for a,b,o in pr:m=len(o[0]);I[n:n+m],N[n:n+m],T[n:n+m]=assign(M[b],o);n+=m
        r0=((O-M[hi,I])*N).sum(1);w=torch.tensor(np.sqrt(np.minimum(1,1.5/np.maximum(np.abs(r0),1e-9))));tN,tT,tO=map(torch.tensor,(N,T,O))
        def res(x):M=proj(tC,x[None])[0];return torch.cat([((tO-M[hi,I])*tN).sum(1)*w,.03*((tO-M[hi,J0])*tT).sum(1),(torch.stack([x[0],x[1],x[2],x[5]])-m0)/s0*2.])
        x=torch.tensor(P);r=res(x);c=float(r@r);J=torch.func.jacfwd(res)(x);A=J.T@J;g=J.T@r
        for _ in range(6):
            d=torch.linalg.solve(A+mu*torch.diag(torch.diag(A)+1e-6),-g);r2=res(x+d)
            if float(r2@r2)<c:mu=max(mu/4,1e-7);break
            mu*=6
        else:break
        P=(x+d).numpy()
        if c-float(r2@r2)<1e-6*c and k>5:break
    return P,c
def hinge(P,fr,C):
    """rotation + tz as a straight line of the image position (tx, ty) along its main direction"""
    q=P[:,3:5];m=q.mean(0);_,_,V=np.linalg.svd(q-m);s=(q-m)@V[0];Y=np.c_[P[:,:3],P[:,5]];B=np.linalg.lstsq(np.c_[s,np.ones(len(s))]*1.,Y,rcond=None)[0];sd=np.maximum((Y-np.c_[s,np.ones(len(s))]@B).std(0),[.05,.05,.05,.3]);return m,V[0],B,sd
def go(train,test,tag):
    b=shape(train,6);fl=shape(train,flat=True);E={"3D hinge":[],"flat 3D hinge":[],"2D warp":[]};pf={}
    for f in test:
        for S,T in SPL:
            if any(len(OB[f,NM[j]][0])<4 for j in S):continue
            pr=[(0,j,OB[f,NM[j]]) for j in T if len(OB[f,NM[j]][0])>3];ps=[(0,j,OB[f,NM[j]]) for j in S]
            if not pr:continue
            for n,q in(("3D hinge",b),("flat 3D hinge",fl)):
                m,v,B,sd=hinge(q[2],train,q[1]);best=None
                for i in np.linspace(0,len(train)-1,4).astype(int):
                    P0=q[2][i].copy()
                    for _ in range(4):
                        M=proj(torch.tensor(q[1]),torch.tensor(P0[None])).numpy()[0];P0[3:5]+=np.mean([OB[f,NM[j]][0].mean(0)-M[j].mean(0) for j in S],0)*Z0/F;y=np.r_[(P0[3:5]-m)@v,1]@B;P0[:3],P0[5]=y[:3],y[3]
                    P,c=lmp(q[1],P0,ps,y,sd*1.5)
                    if best is None or c<best[0]:best=(c,P)
                e=errs(q[1],best[1][None],pr);E[n].append(e);pf.setdefault(f,{}).setdefault(n,[]).append(e.mean())
            e=affine(f,S,T,train);E["2D warp"].append(e);pf[f].setdefault("2D warp",[]).append(e.mean())
    print("%s | train %d test %d | fit 3D %.2f, flat %.2f px"%(tag,len(train),len(test),b[0],fl[0]))
    for n_,q in(("3D",b),("flat",fl)):print("    check %s: lash lengths mm %s | distance shift mm %.1f..%.1f | rotation range deg %s"%(n_,np.linalg.norm(np.diff(BZ.numpy()@q[1],axis=1),axis=2).sum(1).round(1).tolist(),q[2][:,5].min(),q[2][:,5].max(),np.degrees(np.ptp(q[2][:,:3],0)).round(0).tolist()))
    for n,v in E.items():v=np.concatenate(v);print("    %-14s mean %.2f  median %.2f  90 %% %.2f px"%(n,v.mean(),np.median(v),np.percentile(v,90)))
    print("    by frame:"," ".join("%d:%s"%(int(f)-42608,"/".join("%.1f"%np.mean(p[n]) for n in E)) for f,p in pf.items()),flush=True);return b,E
if __name__=="__main__":
    import pickle;n=lambda f:int(f)-42608;A=[f for f in FRS if n(f)<=11];Bq=[f for f in FRS if 13<=n(f)<=17];Cq=LO;te=FRS[1::3];o={}
    o["thirds"]=go([f for f in FRS if f not in te],te,"every third frame");o["A"]=go(Bq+Cq,A,"4-11 left out");o["B"]=go(A+Cq,Bq,"13-17 left out");o["C"]=go(A+Bq,Cq,"29-42 left out");b=shape(FRS,8);o["all"]=b;pickle.dump(o,open("detect/kt3d_hinge.pkl","wb"))
    C,P=b[1],b[2];print("all frames: fit %.2f px | depth of each lash (mm, towards / away from camera), root..tip:"%b[0]);[print("   ",PR,np.round(c[:,2]-C[...,2].mean(),1).tolist(),"length mm %.1f"%np.hypot.reduce(np.diff((BZ.numpy()@c),axis=0),axis=1).sum()) for PR,c in zip(("a","b","c","18","?","19"),C)];print("distance shift mm",P[:,5].min().round(1),P[:,5].max().round(1),"rotation range deg",np.degrees(np.ptp(P[:,:3],0)).round(1))
