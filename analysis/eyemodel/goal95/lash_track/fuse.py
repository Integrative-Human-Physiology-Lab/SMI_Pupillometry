from com import *
import pickle,time
from multiprocessing import Pool
K=len(GX);grid=np.stack(np.meshgrid(GX,GX),-1).reshape(-1,2).astype(np.float32)
def tapfield(D,c,i,d,T):
    s=min(range(0,T,6),key=lambda s:(abs(s-(i+d*.5)),s));a,tr,vi=D[(c,s)]
    if not(0<=i-a<len(tr) and 0<=i+d-a<len(tr)):return None
    p,q=tr[i-a],tr[i+d-a];w=(vi[i-a]*vi[i+d-a]).clip(.02);u=q-p;D2=((grid[:,None]-p[None])**2).sum(-1);k=np.exp(-D2/2/24**2)*w[None]+1e-9;F=(k@u)/k.sum(1)[:,None]
    r=np.linalg.norm(u[None]-F[:,None],axis=-1);k=k/(1+(r/3)**2);return ((k@u)/k.sum(1)[:,None]).reshape(K,K,2).astype(np.float32)
def smooth(F,w,s):
    g=lambda x:cv2.GaussianBlur(x,(0,0),s,borderType=cv2.BORDER_REFLECT);W=g(w)+1e-6
    # local affine fit (keeps rotation and stretch)
    y,x=np.mgrid[0:K,0:K].astype(np.float32);B=[np.ones_like(x),x,y];A=np.stack([np.stack([g(w*p*q) for q in B],-1) for p in B],-2)+1e-4*np.eye(3);o=np.empty_like(F)
    for k in(0,1):b=np.stack([g(w*p*F[...,k]) for p in B],-1)[...,None];z=np.linalg.solve(A,b)[...,0];o[...,k]=z[...,0]+z[...,1]*x+z[...,2]*y
    return o
def refine(A,Bm,F,wt,n=4,r=14):
    P=grid;TA=patches(A,P,r,2);F=F.reshape(-1,2).copy();best=ncc(TA,patches(Bm,P+F,r,2));st=2.
    for _ in range(n):
        for dx,dy in((st,0),(-st,0),(0,st),(0,-st),(st,st),(-st,-st),(st,-st),(-st,st)):
            q=F+[dx,dy];s=ncc(TA,patches(Bm,P+q,r,2));m=s>best+.002;F[m]=q[m];best=np.where(m,s,best)
        st/=2
    return F.reshape(K,K,2).astype(np.float32),best.reshape(K,K)
def pair(a):
    c,i,d,C=a;H=HH[c];A,B=H[i],H[i+d];R=cv2.blur(ridge(A),(33,33))[np.ix_(GX,GX)];wt=(R/np.quantile(R,.9)).clip(.05,1).astype(np.float32)
    S=[];TA=patches(A,grid,16,2)
    for F in C:S.append(ncc(TA,patches(B,grid+F.reshape(-1,2),16,2)).reshape(K,K))
    S=np.stack(S);C=np.stack(C);lab=S.argmax(0);cur=np.take_along_axis(C,lab[None,...,None],0)[0]
    for lam,s in((.0,3.),(.02,2.5),(.03,2.),(.03,1.6)):
        w=wt*np.take_along_axis(S,lab[None],0)[0].clip(.05,1)**2;M=smooth(cur,w.astype(np.float32),s);E=1-S+lam*np.minimum(np.linalg.norm(C-M,axis=-1),20);lab=E.argmin(0);cur=np.take_along_axis(C,lab[None,...,None],0)[0]
    w=wt*np.take_along_axis(S,lab[None],0)[0].clip(.05,1)**2;F=smooth(cur,w.astype(np.float32),1.6)
    for s in(1.3,1.,.8):F,b=refine(A,B,F,wt);F=smooth(F,(wt*b.clip(.05,1)**2).astype(np.float32),s)
    return F,lab
def init(h):global HH;HH=h
def score(c,i,d,F,L):
    A,B=L[c][i],L[c][i+d];P=lashpts(A,300,i);return ncc(patches(A,P),patches(B,P+samp(F,P)))
if __name__=="__main__":
    Z=np.load("hp.npz");H=[Z[str(c)].astype(np.float32) for c in range(5)];O=pickle.load(open("fields.pkl","rb"));D={k:pickle.load(open(f"tap_{k}.pkl","rb")) for k in("cot","boot") if os.path.exists(f"tap_{k}.pkl")}
    J=[];ALL={}
    for c in range(5):
        T=len(H[c])
        for d in(1,-1):
            for n,i in enumerate(range(T) if d>0 else range(1,T)):
                if not 0<=i+d<T:continue
                q={m:O[(m,c,d)][n] for m in("aff","block","dis","disb","raft")};q["still"]=np.zeros((K,K,2),np.float32)
                for k in D:
                    f=tapfield(D[k],c,i,d,T)
                    if f is not None:q[k]=f
                ALL[(c,i,d)]=q;J.append((c,i,d,list(q.values())))
    t=time.time()
    with Pool(3,init,(H,)) as p:R=p.map(pair,J,chunksize=8)
    print("fused",round(time.time()-t));FU={(c,i,d):r[0] for (c,i,d,_),r in zip(J,R)};pickle.dump(FU,open("fused.pkl","wb"))
    names=["still","aff","block","dis","disb","raft","cot","boot","FUSED"];tab={}
    for (c,i,d),q in ALL.items():
        for m in names:
            F=FU[(c,i,d)] if m=="FUSED" else q.get(m)
            if F is not None:tab.setdefault(m,{}).setdefault(c,[]).append(score(c,i,d,F,H))
    print("lash patch match to the next frame: median | share > 0.7, per clip")
    for m in names:
        if m in tab:print("%6s"%m,"  ".join("%.2f|%2.0f%%"%(np.median(np.concatenate(tab[m][c])),100*np.mean(np.concatenate(tab[m][c])>.7)) for c in range(5)))
    fb=[];mo=[]
    for (c,i,d) in FU:
        if d>0:P=lashpts(H[c][i],200,i);u=samp(FU[(c,i,1)],P);v=samp(FU[(c,i+1,-1)],P+u);fb.append((c,np.median(np.linalg.norm(u+v,axis=1)),np.median(np.linalg.norm(u,axis=1))))
    for c in range(5):q=np.array([x[1:] for x in fb if x[0]==c]);print("clip",c+1,"there-and-back error px median %.2f p90 %.2f max %.1f | motion median %.1f max %.1f"%(np.median(q[:,0]),np.percentile(q[:,0],90),q[:,0].max(),np.median(q[:,1]),q[:,1].max()))
