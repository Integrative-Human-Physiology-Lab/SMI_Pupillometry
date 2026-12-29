# change signal (#165) on the real video: known 42 lashes, new pieces found inside the opening, and both pushed 9-40 px aside (null). frame pairs 1-4 apart in the 4 long openings where the piece moves >= 2 px across itself
import numpy as np,pickle,cv2,os
from scipy.ndimage import map_coordinates as mc
def rs(x,n=1.5):x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1]+1e-6,n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
S=pickle.load(open("detect/strand_all.pkl","rb"));C=np.concatenate([np.asarray(c,float) for c in S["C"]]);R=pickle.load(open("detect/lash_inside.pkl","rb"));al=[rs(c) for c in pickle.load(open("detect/_al_tmp.pkl","rb"))]
def aff(h):
    X=np.concatenate([np.asarray(x,float) for x in S["OUT"][h]["X"]]);Q=np.c_[C,np.ones(len(C))];w=np.ones(len(C))
    for _ in range(6):c=np.linalg.lstsq(Q*w[:,None],X*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(X-Q@c).T)/.7))
    return c
o=np.arange(-8,8.01,.5);g=lambda d,s=1.6:np.exp(-.5*((o-d)/s)**2);hp=lambda p:p-p.mean();un=lambda k:hp(k)/np.linalg.norm(hp(k));rng=np.random.default_rng(4);tot={}
for e in(55625,62020,62192,62231):
    F=[int(h) for h in R[e]["F"]];I={h:cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0)[:,:787].astype(float) for h in F};A={h:aff(h) for h in F};old=[a[k:k+17] for a in al for k in range(0,len(a)-16,16)];new=[rs(p) for p in R[e]["new"]];st={}
    # own movement of each piece: sideways path through the frames (+-4 px round the prediction, at most 1.5 px change per frame), chosen on DARKNESS; the change is then judged between frames >= 2 apart. pushed ones get the same search
    OF=np.arange(-4,4.01,.5)
    def sc(p,a):
        pr=[];ps=[];ok=[]
        for h in F:
            x=np.c_[p,np.ones(len(p))]@A[h];t=np.gradient(x,axis=0);n=np.c_[-t[:,1],t[:,0]]/np.hypot(*t.T)[:,None];x=x+a*n;w=np.arange(-14,14.01,.5);G=[(x[:,None,1]+w*n[:,1:2]),(x[:,None,0]+w*n[:,:1])]
            if G[0].min()<1 or G[0].max()>1078 or G[1].min()<1 or G[1].max()>785:continue
            q=mc(I[h],G,order=1).mean(0);pr.append([-hp(q[int((f+14-8)*2):int((f+14-8)*2)+33])@un(g(0)) for f in OF]);ps.append((h,x,n));ok.append(h)
        if len(ok)<6:return None
        pr=np.array(pr);c=pr[0].copy();bk=[]
        for k in range(1,len(pr)):
            M=c[:,None]-np.where(np.abs(OF[:,None]-OF[None])<=1.5*(ok[k]-ok[k-1]),.6*np.abs(OF[:,None]-OF[None]),1e9);bk.append(M.argmax(0));c=M.max(0)+pr[k]
        z=[int(c.argmax())]
        for b in bk[::-1]:z.append(int(b[z[-1]]))
        z=z[::-1];ch=[];X=[x+OF[z[k]]*n for k,(h,x,n) in enumerate(ps)]
        for i_ in range(len(ok)):
            for j_ in range(i_+1,len(ok)):
                if not 2<=ok[j_]-ok[i_]<=6:continue
                x,y,n=X[i_],X[j_],ps[i_][2];d=((y-x)*n).sum(1).mean()
                if not 2<=abs(d)<=7:continue
                G=[(x[:,None,1]+o*n[:,1:2]),(x[:,None,0]+o*n[:,:1])]
                if G[0].min()<1 or G[0].max()>1078 or G[1].min()<1 or G[1].max()>785:continue
                D=hp(mc(I[ok[j_]],G,order=1).mean(0)-mc(I[ok[i_]],G,order=1).mean(0));a_=hp(g(0));a_=a_-(a_@hp(g(d)))/(hp(g(d))@hp(g(d)))*hp(g(d));b_=hp(g(d));b_=b_-(b_@hp(g(0)))/(hp(g(0))@hp(g(0)))*hp(g(0));ch.append(min(D@a_/np.linalg.norm(a_),-(D@b_)/np.linalg.norm(b_)))   # BOTH must hold: lighter where it left AND darker where it came
        return (np.mean(ch),np.mean([pr[k][z[k]] for k in range(len(z))]),len(ch)) if len(ch)>=4 else None
    sets={"known":(old,[0]),"new":(new,[0]),"pushed aside":(old+new,[-38,-27,-17,-9,9,17,27,38])}
    for k,(P,sh) in sets.items():st[k]=np.array([q for p in P for a in sh for q in[sc(p,a)] if q is not None]).reshape(-1,3)
    N=st["pushed aside"];m="opening %d: "%e
    for k in("known","new"):
        v=st[k]
        if len(v):m+="%s %d pieces, over 95 %% of pushed ones: CHANGE %.2f, darkness %.2f | "%(k,len(v),np.mean(v[:,0]>np.quantile(N[:,0],.95)),np.mean(v[:,1]>np.quantile(N[:,1],.95)))
    print(m+"pushed %d"%len(N),flush=True);tot[e]=st
pickle.dump(tot,open("detect/change_own.pkl","wb"));print("CHANGEDONE")
for e,s_ in tot.items():
    N=s_["pushed aside"][:,:2];qa=[np.quantile(N[:,0],.95),np.quantile(N[:,1],.95)];k=s_["known"];w=s_["new"];f=lambda v:(np.mean((v[:,0]>qa[0])&(v[:,1]>qa[1])),np.mean((v[:,0]>qa[0])&(v[:,1]<=qa[1])),np.mean(v[:,0]>0)) if len(v) else (0,0,0);print(e,"both / change only / change has the right sign: known %.2f %.2f %.2f"%f(k),"new %.2f %.2f %.2f"%f(w),"pushed %.2f %.2f %.2f"%f(N))
