"""track.py's band path on the GPU (Valentin: "why not use the GPU for this"). same idea, far more versions: every pair of frames up to 4 apart gets ~10 000 moves tried and the best 64 refined; 48 versions of the whole path stay alive, each re-fitted against the last 4 frames + one 9 back TOGETHER, so small errors do not add up.
then the same fragment Kalman filter (track.fragments, CPU). lines found in each frame are only the check."""
import os,sys,time;os.environ.setdefault("MC2_VRAM_FRAC","0.6")
sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2")
import lash_track as TR,band as BD,lash_strip as S,numpy as np,pickle,cv2
K=S.K;FF=TR.FF;ST={**TR.LOW,3:40};H3=TR.H3;SG=np.array([[100.,850,1],[650.,750,1],[400.,900,1]]).T
def main():
    import mc2_gpu as G;G.acquire("lash tracking gtrack")
    import torch,torch.nn.functional as Fn;dv="cuda";tt=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32,device=dv);t0=time.time();P={}
    for c in FF:
        for f in FF[c]:
            A,m,l=BD.band(f);e={}
            for q,sg in((4,1.6),(2,1.)):
                s=(A.shape[1]//q,A.shape[0]//q);a=cv2.resize(cv2.GaussianBlur(A,(0,0),sg),s,interpolation=cv2.INTER_AREA);k=cv2.resize(m,s,interpolation=cv2.INTER_NEAREST)>0;ys,xs=np.nonzero(k);rs=np.random.default_rng(0);j=rs.permutation(len(ys))[:(3500 if q==4 else 9000)];ys,xs=ys[j],xs[j]
                e[q]=(tt(np.stack([a,k.astype(np.float32)]))[None],tt(np.c_[xs*q+(q-1)/2,ys*q+(q-1)/2,np.ones(len(xs))]),tt(a[ys,xs]),s)
            P[f]=(e,np.polyfit(np.arange(787),l,1),l)
    print("frames on the GPU",len(P),"%.0f s"%(time.time()-t0),flush=True)
    def ncc(a,b,W,q):   # W (B,2,3): place in b -> place in a. masked correlation per version
        I,_,_,s=P[a][0][q];_,p,v,_=P[b][0][q];x=torch.einsum("bij,pj->bpi",W,p);x=(x-(q-1)/2)/q;g=torch.stack([x[...,0]*2/(s[0]-1)-1,x[...,1]*2/(s[1]-1)-1],-1);o=Fn.grid_sample(I,g[None],align_corners=True)[0];w=(o[1]>.5).float();n=w.sum(1);y=o[0];n1=n.clamp(min=1);my=(y*w).sum(1)/n1;mv=(v*w).sum(1)/n1;dy=(y-my[:,None])*w;d=(v-mv[:,None])*w;c=(dy*d).sum(1)/torch.sqrt((dy*dy).sum(1)*(d*d).sum(1)+1e-6);return c-.6*(1-n/len(p)-.45).clamp(min=0)
    inv=lambda M:np.linalg.inv(M)[:,:2];SC=tt([[.0006,.0006,1.2],[.0006,.0006,1.2]])
    def refine(W0,terms,q,it,lr=1.):      # W (B,3,3) f0-free: maximise the weighted mean of ncc over terms (a, pre): map b->a = pre @ W
        W=tt(W0);z=torch.zeros(len(W),2,3,device=dv,requires_grad=True);op=torch.optim.Adam([z],lr=lr);ctr=tt([[1,0,-400],[0,1,-800],[0,0,1]]);bot=tt([[0,0,1]]).expand(len(W),1,3)
        def full():Z=torch.cat([torch.eye(2,3,device=dv)+z*SC@ctr*1.,bot],1);return W@Z
        for i in range(it):
            U=full();l=sum(w*ncc(a,b,torch.einsum("bij,bjk->bik",pre,U)[:,:2] if pre is not None else U[:,:2],q) for a,b,pre,w in terms);op.zero_grad();(-l.sum()).backward();op.step()
        with torch.no_grad():U=full();l=sum(w*ncc(a,b,torch.einsum("bij,bjk->bik",pre,U)[:,:2] if pre is not None else U[:,:2],q) for a,b,pre,w in terms);return U.double().cpu().numpy(),l.cpu().numpy()
    def cands(a,b,keep=8):
        pa,pb=P[a][1],P[b][1];dh=abs(S.H[b]-S.H[a]);wide=36+min(dh,250)*.5
        dx=np.arange(-wide,wide+1,5 if dh<15 else 6);sy=np.array([.86,.93,1,1.08,1.17]) if dh<15 else np.geomspace(.45,2.2,13);sh=np.linspace(-.2,.2,7) if dh<15 else np.linspace(-1.1,1.1,19)
        D,Y,Q=[v.ravel() for v in np.meshgrid(dx,sy,sh,indexing="ij")];M=np.zeros((len(D),3,3));M[:,2,2]=1;M[:,0,0]=1-Q*pa[0];M[:,0,1]=Q;M[:,0,2]=D-Q*pa[1];M[:,1]=pb[0]*M[:,0]+np.c_[-Y*pa[0],Y,-Y*pa[1]+pb[1]]
        W=np.linalg.inv(M)
        with torch.no_grad():v=torch.cat([ncc(a,b,tt(W[i:i+1500,:2]),4) for i in range(0,len(W),1500)]).cpu().numpy()
        p=(M@SG)[:,:2];o=[]
        for i in np.argsort(-v)[:600]:
            if all(np.abs(p[i]-p[j]).max()>10 for j in o):o.append(i)
            if len(o)>=64:break
        U,l=refine(W[o],[(a,b,None,1.)],4,45);M=np.linalg.inv(U);p=(M@SG)[:,:2];r=[]
        for i in np.argsort(-l):
            if all(np.abs(p[i]-p[j]).max()>5 for j in r):r.append(i)
            if len(r)>=keep:break
        return [(float(l[i]),M[i]) for i in r]
    C={};J=[]
    for c,t in ST.items():
        for seq in(FF[c][t:],FF[c][t::-1]):J+=[(seq[j],seq[i]) for i in range(1,len(seq)) for j in range(max(0,i-4),i)]
    for n,(a,b) in enumerate(J):
        C[a,b]=cands(a,b)
        if n in(0,20,200):torch.cuda.synchronize();print("pair",n,"of",len(J),"%.0f s"%(time.time()-t0),"best",[round(q[0],2) for q in C[a,b]][:4],flush=True)
    pickle.dump(C,open(K.OUT+"gcands.pkl","wb"));print("moves done %.0f s"%(time.time()-t0),flush=True);out=[]
    for c,t in ST.items():
        for d,seq in((1,FF[c][t:]),(-1,FF[c][t::-1])):
            V=[(0.,{seq[0]:np.eye(3)})];log={}
            for i in range(1,len(seq)):
                f=seq[i];N=[]
                for h,(sc,X) in enumerate(V):
                    for a in seq[max(0,i-4):i]:
                        for z,M in C[a,f]:N.append((sc,h,M@X[a]))
                T=[(a,1.) for a in seq[max(0,i-4):i]];far=seq[max(0,i-9)]
                if i>5:T.append((far,1.))
                hs=np.array([q[1] for q in N]);Y=np.stack([q[2] for q in N]);ps=np.array([q[0] for q in N]);Yi=np.linalg.inv(Y)          # f -> f0
                pre=lambda idx,a:tt(np.stack([V[h][1][a] for h in idx]))
                with torch.no_grad():v=sum(ncc(a,f,torch.einsum("bij,bjk->bik",pre(hs,a),tt(Yi))[:,:2],4)*w for a,w in T).cpu().numpy()/len(T)
                lf=np.array([TR.linefit(seq[0],f,y) for y in Y]);tot=ps+v-.02*np.maximum(lf-6,0);p=(Y@SG)[:,:2];o=[]
                for j in np.argsort(-tot):
                    if all(np.abs(p[j]-p[k]).max()>4 for k in o):o.append(j)
                    if len(o)>=48:break
                U,l=refine(Yi[o],[(a,f,pre(hs[o],a),w/len(T)) for a,w in T],2 if len(T)<4 else 4,25,.7);Y2=np.linalg.inv(U);lf=np.array([TR.linefit(seq[0],f,y) for y in Y2]);tot=ps[o]+l-.02*np.maximum(lf-6,0);p=(Y2@SG)[:,:2];k=[]
                for j in np.argsort(-tot):
                    if all(np.abs(p[j]-p[m]).max()>3 for m in k):k.append(j)
                V=[(float(tot[j]),{**V[hs[o[j]]][1],f:Y2[j]}) for j in k];log[f]=(float(l[k[0]]),len(k),float(tot[k[0]]-tot[k[1]]) if len(k)>1 else 9.)
            out.append((c,t,d,V[:12],log));print("path clip",c+1,d,"%.0f s"%(time.time()-t0),"agreement"," ".join("%.2f"%log[f][0] for f in list(log)[:16]),flush=True)
    pickle.dump(out,open(K.OUT+"gpaths.pkl","wb"));print("GPU part done %.0f s, memory %.1f GB"%(time.time()-t0,torch.cuda.max_memory_allocated()/1e9),flush=True);G.release()
def frag(a):
    c,t,d,X=a;cv2.setNumThreads(1);seq=FF[c][t:] if d>0 else FF[c][t::-1];return c,t,d,{"band only":TR.fragments(seq,X,kal=False),"band + Kalman":TR.fragments(seq,X,smooth=False),"band + Kalman, smoothed":TR.fragments(seq,X)}
def report(RR,tag="gtrack"):
    N=["1","2-3","4-6","7-10","11+"];NM=("band only","band + Kalman","band + Kalman, smoothed");D={(c,nm):{} for c in ST for nm in NM}
    for c,t,d,r in RR:
        for nm in r:D[c,nm].update(r[nm][0])
    def tab(get,cl):
        g={}
        for c in cl:
            for i,f in enumerate(FF[c]):
                d=abs(i-ST[c])
                if d:U=[K.touv(f,q) for q in get(c,f)];g.setdefault(0 if d<=1 else 1 if d<=3 else 2 if d<=6 else 3 if d<=10 else 4,{}).setdefault(c,[]).append((S.online(f,U).mean(),np.mean([S.online(f,U,s).mean() for s in TR.SH])))
        return " | ".join("%s: %.2f (%.2f)"%(N[b],*np.mean([np.mean(v,0) for v in g[b].values()],0)) for b in sorted(g))
    for cl,ti in((list(TR.LOW),"FOUR BLINKS, frames from the lowest lid: on a separately found line (sideways)"),([3],"clip 4, no blink"),*[([c],"clip %d"%(c+1)) for c in TR.LOW]):
        print("\n"+ti)
        for nm in NM:print("  %-26s"%nm,tab(lambda c,f:D[c,nm][f],cl))
    BP={q[0]:q[3] for q in pickle.load(open(K.OUT+"band.pkl","rb")) if q[2]};print("  %-26s"%"before, one guess (blinks)",tab(lambda c,f:[K.toxy(f,q) for q in BP[c][f][0]],list(TR.LOW)))
    for nm in("band only","band + Kalman, smoothed"):
        bk=[]
        for c,t in TR.LOW.items():
            F=FF[c]
            for a in F[:t-3]:
                for b in F[t+4:]:
                    if abs(S.H[a]-S.H[b])<8 and S.H[F[t]]-S.H[a]>60:
                        A,B=[np.array([K.touv(f,q) for q in D[c,nm][f]]) for f in(a,b)];E=np.array([[np.hypot(*(x-y).T).mean() for y in A] for x in B]);k=(S.online(a,A)>.6)&(S.online(b,B)>.6);bk+=[(c,E[i,i]<8,E[i].argmin()==i,E[i,i]) for i in np.where(k)[0]]
        q=np.array(bk,float).reshape(-1,4);print("through the blink [%s], both ends on a line: %d cases, back within 8 px %.2f, own place nearest %.2f, median miss %.0f px"%(nm,len(q),*(q[:,1:3].mean(0) if len(q) else (0,0)),np.median(q[:,3]) if len(q) else 0))
    pickle.dump(RR,open(K.OUT+tag+".pkl","wb"))
if __name__=="__main__":
    main()
    from concurrent.futures import ProcessPoolExecutor
    O=pickle.load(open(K.OUT+"gpaths.pkl","rb"))
    with ProcessPoolExecutor(10) as ex:RR=list(ex.map(frag,[(c,t,d,V[0][1]) for c,t,d,V,_ in O]))
    report(RR);print("GTRACKDONE")
