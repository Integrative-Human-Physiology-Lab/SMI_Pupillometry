"""follow lashes by ID card, after WhiskEras 2.0 (kalmanFitting, recognition, N_expert, P_expert, estimateWhiskers), rebuilt.
start = lowest-lid frame of the blink (Valentin #188/#189; theirs: first frame), passed both ways.
check (not used by the follower): two frames, before and after the blink, with the lid at the same height: does a number come back to the same place on the lid? control: numbers dealt at random among the lines of the after frame."""
import pickle,json,sys,numpy as np
import cards as K
C=pickle.load(open(K.OUT+"cards.pkl","rb"));FR=K.FR
V=lambda k:np.array([k["p"],k["a"],k["b"],k["L"]])
MAXD=np.array([50,np.radians(15),.01,1000.])       # their per-frame limits
def score(P,D,how,rng):
    d=np.abs(P[:,None]-D[None])
    if how=="theirs":return np.sqrt((((d/rng)*[2.5,1.5,.05,.01])**2).sum(-1))
    return np.sqrt(((d/[9,np.radians(8),.006,60])**2).sum(-1))
def greedy(S,lim,ok):
    S=np.where(ok,S,np.inf);o=np.full(len(S),-1)
    while S.size and np.isfinite(S.min()) and S.min()<lim:i,j=np.unravel_index(S.argmin(),S.shape);o[i]=j;S[i]=np.inf;S[:,j]=np.inf
    return o
def svm(X,y,n,C_=1.,it=30,rs=np.random.default_rng(0)):  # linear, one against one, dual coordinate descent (LIBLINEAR method)
    W={}
    Xb=np.c_[X,np.ones(len(X))];q=(Xb**2).sum(1)+.5/C_
    for i in range(n):
        for j in range(i+1,n):
            k=np.where((y==i)|(y==j))[0]
            if (y[k]==i).sum()<3 or (y[k]==j).sum()<3:continue
            s=np.where(y[k]==i,1.,-1);a=np.zeros(len(k));w=np.zeros(Xb.shape[1])
            for _ in range(it):
                for m in rs.permutation(len(k)):g=s[m]*(w@Xb[k[m]])-1+a[m]*.5/C_;z=max(a[m]-g/q[k[m]],0);w+=(z-a[m])*s[m]*Xb[k[m]];a[m]=z
            W[i,j]=w
    return W
def follow(seq,how="ours",move=True,rescue=True,learn=None,lim=None):
    """seq: frames from the start outward. returns {frame:[index of the line or -1 per lash]}, states"""
    s=np.array([V(k) for k in C[seq[0]]]);n=len(s);H=[[x] for x in s];st=s.copy();lost=np.zeros(n,int);out={seq[0]:np.arange(n)};ST={seq[0]:st.copy()};lim=lim or (50 if how=="theirs" else 4.)
    for f in seq[1:]:
        D=np.array([V(k) for k in C[f]]).reshape(-1,4);P=st.copy()
        for i in range(n):
            h=np.array(H[i][-10:])
            if len(h)>=4:t=np.arange(len(h));P[i,:2]=[np.polyval(np.polyfit(t[-4:],h[-4:,c],1),t[-1]+1) for c in(0,1)]
            P[i,2:]=np.median(h[:,2:],0)
        rng=np.maximum(np.ptp(st,0),1e-6)
        if move and len(D):      # ours: common movement first, tried over shifts; theirs predicts each lash alone
            best=min(((np.minimum(score(P+[u,v,0,0],D,"ours",rng).min(1),3).mean(),u,v) for u in range(-40,41,4) for v in np.radians([-15,-10,-5,0,5,10,15])),key=lambda q:q[0]+.002*abs(q[1])/4);P=P+[best[1],best[2],0,0]
        ok=(np.abs(P[:,None]-D[None])<=MAXD*(1+np.minimum(lost,3)[:,None,None]*.5)).all(-1);S=score(P,D,how,rng)
        if learn is not None:    # vote of the learned lashes, then N (limits) and P (rescue) as in the original
            W,mu,sd=learn;m=st[:,:2].mean(0);X=np.c_[D[:,0],1/np.tan(D[:,1]),np.full(len(D),m[0]),np.full(len(D),1/np.tan(m[1])),D[:,3],D[:,2]];X=np.c_[(X-mu)/sd,np.ones(len(X))];vt=np.zeros((n,len(D)))
            for (i,j),w in W.items():g=X@w;vt[i]+=g>0;vt[j]+=g<=0
            ch=vt.argmax(0);o=np.full(n,-1)
            for i in range(n):
                c=[j for j in range(len(D)) if ch[j]==i and ok[i,j]]
                if c:o[i]=min(c,key=lambda j:S[i,j])
            if rescue:
                fr=np.ones(len(D),bool);fr[o[o>=0]]=False;o2=greedy(S,lim,ok&(o<0)[:,None]&fr[None]);o=np.where(o<0,o2,o)
        else:o=greedy(S,lim,ok)
        hit=o>=0;new=st.copy();new[hit]=D[o[hit]]
        if hit.sum()>2:mv=np.median(new[hit]-st[hit],0)
        else:mv=np.zeros(4)
        new[~hit,:2]=st[~hit,:2]+mv[:2];lost=np.where(hit,0,lost+1)
        for i in np.where(hit)[0]:H[i].append(D[o[i]])
        st=new;out[f]=o;ST[f]=st.copy()
    return out,ST
def both(F,t,**k):
    a,sa=follow(F[t:],**k);b,sb=follow(F[t::-1],**k);return {**a,**b},{**sa,**sb}
def learned(F,t,**k):    # pass 1 follows, pass 2 learns every lash from pass 1 and follows again
    o,st=both(F,t,**k);X=[];y=[]
    for f in F:
        m=st[f][:,:2].mean(0)
        for i,j in enumerate(o[f]):
            if j>=0:v=V(C[f][j]);X.append([v[0],1/np.tan(v[1]),m[0],1/np.tan(m[1]),v[3],v[2]]);y.append(i)
    X=np.array(X);y=np.array(y);mu,sd=X.mean(0),X.std(0)+1e-6;return both(F,t,learn=(svm((X-mu)/sd,y,len(o[F[t]])),mu,sd),**k)
from scipy.spatial import cKDTree
def gap(A,B):      # share of the shorter line lying within 6 px of the other, lid coordinates
    a,b=(A,B) if len(A)<len(B) else (B,A);return (cKDTree(b).query(a)[0]<6).mean()
H={f:float(np.mean(K.TOP[f][:787])) for f in C}
def pairs(F,t):
    P=[]
    for a in F[:max(t-3,0)]:
        for b in F[t+4:]:
            if abs(H[a]-H[b])<8 and H[F[t]]-H[a]>60:P.append((a,b))
    return P
def check(F,t,o,rs):
    P=pairs(F,t);r=[];c=[];ex=0;
    for a,b in P:
        ia,ib=o[a],o[b];k=np.where((ia>=0)&(ib>=0))[0];ub=[max([gap(q["uv"],z["uv"]) for z in C[b]]+[0])>=.7 for q in C[a]];ex+=np.sum(ub)
        for i in k:r.append(gap(C[a][ia[i]]["uv"],C[b][ib[i]]["uv"])>=.7)
        p=rs.permutation(len(C[b]))[:len(k)]
        for i,j in zip(k,p):c.append(gap(C[a][ia[i]]["uv"],C[b][j]["uv"])>=.7)
        # nearest-number control: the number next to it
    return len(P),len(r),int(np.sum(r)),int(np.sum(c)),int(ex)
if __name__=="__main__":
    rs=np.random.default_rng(1);LOW={0:30,1:21,2:49,4:35};res={}
    for nm,fn,k in(("their matching, as published",both,dict(how="theirs",move=False)),("+ common movement first",both,dict(how="theirs")),("our scales, no common movement",both,dict(move=False)),("our scales + common movement",both,dict()),("+ learned lash by lash",learned,dict())):
        T=np.zeros(5,int);line=[]
        for c,t in LOW.items():
            F=[f for q,f in FR if q==c];o,st=fn(F,t,**k);res[nm,c]=(o,st);q=check(F,t,o,rs);T+=q;line.append("clip %d: lashes %d, matched per frame %.2f, frame pairs %d, back in place %d of %d (random %d)"%(c,len(o[F[t]]),np.mean([np.mean(o[f]>=0) for f in F]),q[0],q[2],q[1],q[3]))
        print("\n%s: BACK IN PLACE %.2f, random %.2f; lines that exist in both frames per pair %.1f, numbers in both per pair %.1f"%(nm,T[2]/max(T[1],1),T[3]/max(T[1],1),T[4]/max(T[0],1),T[1]/max(T[0],1)));print("  "+"\n  ".join(line),flush=True)
    pickle.dump(res,open(K.OUT+"follow.pkl","wb"));print("FOLLOWDONE")
