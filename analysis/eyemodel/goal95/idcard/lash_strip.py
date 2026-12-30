"""find each lash from the frame before (Valentin 2026-12-29: "finding lashes from prior frames is important we should be able to do that").
a lash = curve in lid coordinates + the strip of picture along it. next frame: (1) one movement for all lashes together (slide, turn, stretch, varying along the lid), (2) each lash alone near that, (3) Kalman filter per lash on its own slide/turn/bend beside the others (uncertainty grows when the strip is not found).
NOT used by the follower: strand_trace lines of the new frame (that is the check)."""
import pickle,sys,numpy as np,cv2
import cards as K
from scipy.spatial import cKDTree
C=pickle.load(open(K.OUT+"cards.pkl","rb"));FR=K.FR;NS,HW=16,9;OFF=np.arange(-HW,HW+1,1.5)
IM={};B={}
def load(f):
    if f not in IM:
        g=cv2.imread(f"f/{f}.png",0).astype(np.float32);bad=cv2.dilate((g>205).astype(np.uint8),np.ones((9,9)));g=cv2.inpaint(np.clip(g,0,255).astype(np.uint8),bad,3,cv2.INPAINT_TELEA).astype(np.float32);IM[f]=cv2.GaussianBlur(g,(0,0),1.);B[f]=K.base(f)
    return IM[f],B[f]
def resamp(q):s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.linspace(0,s[-1],NS);return np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])]
def moved(q,Z):     # q (NS,2), Z (n,4): slide px, turn rad, stretch log, bend
    r=np.array([q[0,0]-q[0,1]*0,0.]);d=q-r;s=np.linspace(0,1,NS);c,n=np.cos(Z[:,1])[:,None],np.sin(Z[:,1])[:,None];e=np.exp(Z[:,2])[:,None];x,y=d[None,:,0],d[None,:,1];h=Z[:,3][:,None]*4*s*(1-s)
    v=d[-1]/(np.hypot(*d[-1])+1e-6);x=x-v[1]*h;y=y+v[0]*h;return np.stack([r[0]+Z[:,0][:,None]+e*(c*x-n*y),e*(n*x+c*y)],-1)
def strips(f,Q):    # Q (n,NS,2) -> normalised strips (n,NS*len(OFF)), share inside the picture
    g,b=load(f);n=len(Q);X=K.toxy(f,Q.reshape(-1,2),b).reshape(n,NS,2);T=np.gradient(X,axis=1);T/=np.linalg.norm(T,axis=2,keepdims=True)+1e-6;N=np.stack([-T[...,1],T[...,0]],-1);S=X[:,:,None]+N[:,:,None]*OFF[None,None,:,None]
    m=S.reshape(n,-1,2).astype(np.float32);v=cv2.remap(g,m[...,0],m[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(n,NS,-1);inn=((X[...,0]>3)&(X[...,0]<784)&(X[...,1]>3)&(X[...,1]<1076)).mean(1)
    v=v-v.mean(2,keepdims=True);v=v/(np.sqrt((v**2).mean((1,2),keepdims=True))+2.);return v.reshape(n,-1),inn
def ncc(a,b):return (a*b).mean(-1)
rs=np.random.default_rng(0)
def step(f,Q,R,X,P,lost,use_kal=True,joint=True):
    """Q list of curves in the last frame, R reference strips, X (n,8) own state [slide,turn,stretch,bend + speeds], P (n,8,8)"""
    n=len(Q);u0=np.array([q[0,0] for q in Q])/400;w=np.exp(-lost/2.)
    def common(p):return np.c_[p[0]+p[1]*u0,np.full(n,p[2])+p[3]*u0,np.full(n,p[4]),np.zeros(n)]
    best=np.zeros(5)
    if joint:
        sg=np.array([14,8,.16,.12,.14]);G=None
        for it in range(6):
            p=best+rs.normal(size=(260,5))*sg;p[0]=best;A=np.zeros(260)
            Z=np.stack([common(q) for q in p])
            for i in range(n):s,inn=strips(f,moved(Q[i],Z[:,i]));A+=w[i]*np.clip(ncc(s,R[i]),0,1)*(inn>.7)
            A=A/w.sum()-.02*((p/np.array([25,15,.35,.25,.3]))**2).sum(1);best=p[A.argmax()];sg=sg*.6
    Zc=common(best);F=np.eye(8);F[:4,4:]=np.eye(4)*.5;F[4:,4:]*=.5;Qn=np.diag(np.r_[np.array([2.,.03,.03,1.])**2,np.array([1.,.015,.015,.5])**2]);out=[];co=np.zeros(n)
    for i in range(n):
        if use_kal:x=F@X[i]*np.r_[0,0,0,0,1,1,1,1]+np.r_[(F@X[i])[:4]*0+X[i][4:]*.5,np.zeros(4)];Pp=F@P[i]@F.T+Qn
        else:x=np.zeros(8);Pp=Qn*4
        sd=np.sqrt(np.diag(Pp)[:4]);m=x[:4];sc=np.minimum(sd*1.5,[9,.16,.12,4]);lp0=np.maximum(sd,[3,.05,.05,1.2])
        for it in range(3):
            z=m+rs.normal(size=(400,4))*sc;z[0]=m;s,inn=strips(f,moved(Q[i],z+Zc[i]));v=ncc(s,R[i])*(inn>.7);l=v/.06-.5*(((z-x[:4])/lp0)**2).sum(1)*.5;p=np.exp(l-l.max());p/=p.sum();m=p@z;sc=np.maximum(np.sqrt(p@(z-m)**2),sc*.35)
        k=l.argmax();v=v[k];z=z[k];co[i]=v
        if v>.45:
            Rm=np.diag(np.maximum(sc,[.7,.012,.01,.4])**2)*(1/max(v,.1));H=np.eye(4,8);Kg=Pp@H.T@np.linalg.inv(H@Pp@H.T+Rm);x=x+Kg@(z-x[:4]);Pp=(np.eye(8)-Kg@H)@Pp
        out.append(moved(Q[i],(x[:4]+Zc[i])[None])[0]);X[i]=x;P[i]=Pp
        P[i][:4,:]=P[i][:,:4]=0;P[i][:4,:4]=np.diag(np.where(v>.45,0,sd**2)*.5)
    return out,co,X,P
def follow(seq,**k):
    Q=[resamp(c["uv"]) for c in C[seq[0]]];n=len(Q);R=[strips(seq[0],q[None])[0][0] for q in Q];R0=[r.copy() for r in R];X=np.zeros((n,8));P=np.tile(np.diag(np.r_[np.zeros(4),np.array([2,.03,.02,.5])**2]),(n,1,1));lost=np.zeros(n);out={seq[0]:(Q,np.ones(n))}
    for f in seq[1:]:
        Q,co,X,P=step(f,Q,R,X,P,lost,**k);lost=np.where(co>.45,0,lost+1)
        for i in range(n):
            if co[i]>.45:r=strips(f,Q[i][None])[0][0];R[i]=.6*r+.4*R[i]
        out[f]=(Q,co)
    return out
def online(f,Q,sh=0):  # share of a curve lying on the independent lines of the frame (4 px, 20 deg)
    L=[resamp(c["uv"]) for c in C[f]];A=np.concatenate(L);T=np.concatenate([np.gradient(q,axis=0) for q in L]);D=np.concatenate([np.linspace(q[0],q[-1],2) for q in L]);A2=np.concatenate([np.c_[np.interp(np.linspace(0,NS-1,90),np.arange(NS),q[:,0]),np.interp(np.linspace(0,NS-1,90),np.arange(NS),q[:,1])] for q in L]);T2=np.concatenate([np.c_[np.interp(np.linspace(0,NS-1,90),np.arange(NS),t[:,0]),np.interp(np.linspace(0,NS-1,90),np.arange(NS),t[:,1])] for t in [np.gradient(q,axis=0) for q in L]]);k=cKDTree(A2);r=[]
    for q in Q:d,i=k.query(q+[sh,0]);t=np.gradient(q,axis=0);c=np.abs((t*T2[i]).sum(1))/(np.hypot(*t.T)*np.hypot(*T2[i].T)+1e-9);r.append(np.mean((d<4)&(c>np.cos(np.radians(20)))))
    return np.array(r)
H={f:float(np.mean(K.TOP[f][:787])) for f in C}
def run(a):
    c,t,nm,k=a;cv2.setNumThreads(1);F=[f for q,f in FR if q==c];return c,t,nm,{**follow(F[t:],**k),**follow(F[t::-1],**k)}
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    J=[("full",{}),("no Kalman",dict(use_kal=False)),("no common movement",dict(joint=False))];LOW={0:30,1:21,2:49,4:35};A=[(c,t,nm,k) for nm,k in J for c,t in LOW.items()]+[(3,40,nm,k) for nm,k in J]
    with ProcessPoolExecutor(8) as ex:RR=list(ex.map(run,A))
    pickle.dump(RR,open(K.OUT+"strip.pkl","wb"))
    for nm,_ in J:
        print("\n==",nm);bk=[];rk=[]
        for c,t,m,o in RR:
            if m!=nm:continue
            F=[f for q,f in FR if q==c];g={}
            for i,f in enumerate(F):
                if f==F[t]:continue
                d=abs(i-t);b=1 if d<=1 else 3 if d<=3 else 8 if d<=8 else 99;on=online(f,o[f][0]);sw=np.mean([online(f,o[f][0],s) for s in(-36,-28,-20,20,28,36)],0);g.setdefault(b,[]).append((on.mean(),sw.mean(),(o[f][1]>.45).mean()))
            print("clip %d (%d lashes) on an independent line, frames away from start:"%(c,len(o[F[t]][0]))," | ".join("%s: %.2f (sideways %.2f, strip found %.2f)"%({1:"1",3:"2-3",8:"4-8",99:"9+"}[b],*np.mean(g[b],0)) for b in sorted(g)))
            if c==3:continue
            for a in F[:t-3]:
                for b in F[t+4:]:
                    if abs(H[a]-H[b])<8 and H[F[t]]-H[a]>60:
                        qa,qb=o[a][0],o[b][0];D=np.array([[np.hypot(*(x-y).T).mean() for y in qa] for x in qb]);oa,ob=online(a,qa)>.6,online(b,qb)>.6
                        for i in np.where(oa&ob)[0]:bk.append((c,D[i,i]<8,D[i].argmin()==i));rk.append(np.mean(np.delete(D[i],i)<8))
        q=np.array(bk,float).reshape(-1,3);print("through the blink, both ends on a real line: %d cases, back within 8 px %.2f, own place is the nearest %.2f, another lash's place within 8 px %.3f"%(len(q),q[:,1].mean() if len(q) else 0,q[:,2].mean() if len(q) else 0,np.mean(rk) if rk else 0),{int(c):(int((q[:,0]==c).sum()),round(q[q[:,0]==c,1].mean(),2)) for c in set(q[:,0])})
    print("STRIPDONE")
