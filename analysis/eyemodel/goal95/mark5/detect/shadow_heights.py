# shadows choose the heights. per lash: its OBSERVED line in each frame lifted by a height profile (root 1.36 mm, tip 1.5-7 mm, straight or late rise), shadow from each lamp on eye with cornea; tip + lamp + rise chosen on training frames, scored on unseen frame blocks (5-frame gap). wrong sets (lines slid sideways / mirrored) go through the SAME search. no lid motion model. PLANT=x adds shadows (sd x) with random tip heights
import sys,os;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import pickle,numpy as np,cv2;from multiprocessing import Pool
import fan_eye as E,fan_shadow as FS,gaze as GZ
LD=None;GP=5;TIP=np.arange(1.5,7.01,.1);RISE=(1.,2.);LN=FS.NAMES;PL=float(os.environ.get("PLANT","0"));CC=np.array([0,0,-5.96])
def cast(X,L,ax=np.array([0,0,-1.])):   # ax (3,) or like X: where the eye looks
    CC=5.96*np.asarray(ax,float)   # eye = 12 mm ball plus the corneal bulge
    v=X-L;v/=np.linalg.norm(v,axis=-1)[...,None]
    def sp(c,r):o=L-c;b=(v*o).sum(-1);q=b*b-((o*o).sum(-1)-r*r);return np.where(q>0,-b-np.sqrt(np.maximum(q,0)),np.nan)
    t=sp(np.zeros(3),12.);tc=sp(CC,7.89);P=L+tc[...,None]*v-CC;hh=(P*ax).sum(-1);cor=np.isfinite(tc)&(hh>0)&(np.sqrt(np.maximum((P*P).sum(-1)-hh**2,0))<6)&~(t<tc);t=np.where(cor,tc,t);o=E.cam(L+t[...,None]*v);bad=~np.isfinite(t)|(t<np.linalg.norm(X-L,axis=-1));o[bad]=-999;return o
def rs(p,n=24):d=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];s=np.linspace(0,d[-1],n);return np.c_[np.interp(s,d,p[:,0]),np.interp(s,d,p[:,1])]
def run(c):
    LD=pickle.load(open("detect/layer_data.pkl","rb"));V=pickle.load(open("detect/fan_data.pkl","rb"))[c];good=pickle.load(open("clean/detect/fan_data.pkl","rb"))[c];ks=[k for k in V if k in good];E.BALL[:]=np.array(E.G["T"][c])+[-2.78,0,0];fr=[f for f in sorted({f for k in ks for f in V[k]}) if LD.get(f) is not None and sum(f in V[k] for k in ks)>=.5*len(ks)];n=len(fr);F_=np.array(fr);AX=GZ.clip_axes(c,fr);u=np.linspace(0,1,24)
    P=np.full((len(ks),n,24,2),np.nan)
    for a,k in enumerate(ks):
        for i,f in enumerate(fr):
            if f in V[k]:p=V[k][f];P[a,i]=rs(p if p[0,1]<=p[-1,1] else p[::-1])
    D=np.stack([LD[f]["D"][:540,:394].astype(np.float32) for f in fr]);OK=np.stack([LD[f]["ok"][:540,:394] for f in fr])&(abs(D)<9.5);sd=D[OK].std();lam={l:FS.LAMPS[l] for l in LN}
    prof=[1.36+(t-1.36)*u**r for r in RISE for t in TIP];CD=[(l,r,t) for l in LN for r in RISE for t in TIP]
    def shad(Q,h,l,ax=None):return cast(E.lift(Q.reshape(-1,2),np.broadcast_to(h,Q.shape[:-1]).reshape(-1)).reshape(*Q.shape[:-1],3),lam[l],AX[:,None] if ax is None else ax)
    rng=np.random.default_rng(3);tr_h=rng.uniform(2,6,len(ks))
    if PL:
        for i in range(n):
            S=np.zeros((540,394),np.float32)
            for a in range(len(ks)):
                if np.isfinite(P[a,i]).all():
                    q=shad(P[a,i],1.36+(tr_h[a]-1.36)*u**1.5,"near",AX[i])/2;g=q[:,0]>-50
                    if g.sum()>2:cv2.polylines(S,[np.round(q[g]*8).astype(np.int32)],False,1.,2,8,3)
            S=FS.dog(cv2.GaussianBlur(S,(0,0),1.));D[i]+=PL*sd*S/.15
    lidy=np.array([np.median(LD[f]["lid"]) for f in fr]);bl=np.minimum(np.arange(n)//max(n//4,1),3);EX=[np.array([(abs(F_[i]-F_[bl==b])<=GP).any() for i in range(n)]) for b in range(4)]
    def glued(b):   # picture minus the training frames' mean pattern at equal distance from the lid (moved with the lid line)
        T=[i for i in range(n) if not EX[b][i]];o=np.zeros_like(D);xx,yy=np.meshgrid(np.arange(394,dtype=np.float32),np.arange(540,dtype=np.float32));L=np.stack([np.asarray(LD[f]["lid"],np.float32)[::2][:394]/2 for f in fr]);m=L.mean(0);A=0;W=0
        for i in T:A=A+cv2.remap(np.where(OK[i],D[i],0),xx,yy-m+L[i],1);W=W+cv2.remap(OK[i].astype(np.float32),xx,yy-m+L[i],1)
        g=np.where(W>=2,A/np.maximum(W,.5),0).astype(np.float32);G=np.stack([cv2.remap(g,xx,yy-L[i]+m,1) for i in range(n)]);t=np.array(T);w=(G[t]*D[t])[OK[t]].sum()/max((G[t]**2)[OK[t]].sum(),1e-6);return D-w*G
    RES=[glued(b) for b in range(4)];k5=lambda R:np.stack([(cv2.GaussianBlur(np.where(o,r,0),(0,0),1.5)-cv2.GaussianBlur(np.where(o,r,0),(0,0),6)) for r,o in zip(R,OK)]);RF=[k5(R) for R in RES];RAW=k5(D)
    def table(Q):   # -> for raw and each block: sum of filtered contrast along the shadow, count; [cand, lash, frame]
        o=[];cnt=[]
        fin=np.isfinite(Q).all((2,3));Qz=np.where(np.isfinite(Q),Q,0)
        for l in LN:
            for h in prof:
                q=np.round(shad(Qz,h,l)/2).astype(int);g=(q[...,0]>=0)&(q[...,0]<394)&(q[...,1]>=0)&(q[...,1]<540)&fin[...,None];x,y=np.where(g,q[...,0],0),np.where(g,q[...,1],0);fi=np.arange(n)[None,:,None];g=g&OK[fi,y,x];cnt.append(g.sum(2));o.append([(M[fi,y,x]*g).sum(2) for M in [RAW]+RF])
        return np.array(o),np.array(cnt)
    def score(Q):
        o,m=table(Q);out=[];ch=[]
        for v in("raw","res"):
            num=den=0.;pick=[]
            for b in range(4):
                T=~EX[b];H=bl==b;S=o[:,0 if v=="raw" else 1+b];s=S[:,:,T].sum(2)/np.sqrt(m[:,:,T].sum(2)+60);s[m[:,:,T].sum(2)<40]=-9;j=s.argmax(0);a=np.arange(len(ks));k=s[j,a]>0;num+=S[j,a][k][:,H].sum();den+=m[j,a][k][:,H].sum();pick.append(np.where(k,j,-1))
            out.append(num/max(den,1));ch.append(pick)
        return out,ch
    mid=np.nanmedian(P[:,n//2,:,0]);sets={"real":P};Lm=lambda x,i:np.interp(x,np.arange(787),np.asarray(LD[fr[i]]["lid"],float))
    def slide(dx,mir):
        Q=P.copy()
        for i in range(n):x=P[:,i,:,0];r0=x[:,:1];X=(2*mid-x if mir else x)+dx;R0=(2*mid-r0 if mir else r0)+dx;Q[:,i,:,0]=X;Q[:,i,:,1]=P[:,i,:,1]-Lm(r0,i)+Lm(R0,i)
        return Q
    for dx in(-160,-130,-100,-75,-50,-35,35,50,75,100,130,160):sets[f"slid{dx}"]=slide(dx,False)
    for dx in(-120,-80,-40,-15,15,40,80,120):sets[f"mir{dx}"]=slide(dx,True)
    R={k:score(q) for k,q in sets.items()};ch=R["real"][1];res=[]
    for v in(0,1):
        pk=np.array(ch[v]);tp=np.where(pk>=0,np.array([x[2] for x in CD])[pk],np.nan);lp=np.where(pk>=0,np.array([LN.index(x[0]) for x in CD])[pk],-1);sp=np.nanmedian(np.nanmax(tp,0)-np.nanmin(tp,0));res.append((sp,[int((lp==j).sum()) for j in range(3)],np.nanmedian(tp,0)))
    return c,n,len(ks),{k:v[0] for k,v in R.items()},res,tr_h
if __name__=="__main__":
    with Pool(2) as p:Z=p.map(run,[0,1,2,4],chunksize=1)
    pickle.dump(Z,open("detect/shadow_heights%s.pkl"%(PL or ""),"wb"));tot={}
    for c,n,k,R,res,th in Z:
        for v,nm in enumerate(("raw picture","minus glued")):
            a=R["real"][v];w=np.array([x[v] for q,x in R.items() if q!="real"]);tot.setdefault(nm,[]).append((a-w.mean())/w.std());print("clip %d %-12s %d lashes: contrast on unseen frames %+.3f | wrong sets %+.3f (sd %.3f, best %+.3f) | beats %d of %d | lamps near/far/temporal %s, tip height spread between blocks %.1f mm%s"%(c+1,nm,k,a,w.mean(),w.std(),w.max(),(a>w).sum(),len(w),res[v][1],res[v][0]," | height corr with planted %.2f, median error %.1f mm"%(np.ma.corrcoef(np.ma.masked_invalid(res[v][2]),th)[0,1],np.nanmedian(abs(res[v][2]-th))) if PL else ""))
    for k,v in tot.items():print(k,"z per clip",np.round(v,2),"combined z %.2f"%(np.sum(v)/2))
