"""lash numbers passed frame by frame through the blink (clip 1) by order matching of the 4 arcs; a number survives a step only if going there and back returns within 5 px. control: next frame's rows mirrored"""
from arcs import *;from arcs_order import nz,R,SS,ST
from scipy.signal import find_peaks
def shift(A,Bm,lam=.6):
    n=len(U)//ST;C=np.zeros((n,len(SS)),np.float32)
    for a,b in zip(A,Bm):
        a,_=nz(a);b,_=nz(b)
        for j,s in enumerate(SS):q=np.zeros(len(U),np.float32);i=np.arange(max(0,-s),min(len(U),len(U)-s));q[i]=a[i]*b[i+s];C[:,j]+=q[:n*ST].reshape(n,ST).mean(1)/len(A)
    S=C[0].copy();P=np.zeros((n,len(SS)),int);p=np.full(1,-1e9,np.float32)
    for i in range(1,n):c=np.stack([np.r_[p,S[:-1]]-lam*.1,S,np.r_[S[1:],p]-lam*.1]);k=c.argmax(0);P[i]=np.arange(len(SS))+k-1;S=c[k,np.arange(len(SS))]+C[i]
    j=int(S.argmax());w=np.empty(n,int)
    for i in range(n-1,-1,-1):w[i]=j;j=P[i,j]
    return lambda u:u+np.interp(u,np.arange(n)*ST+ST/2,SS[w])
def step(pos,A,Bm):
    f,b=shift(A,Bm),shift(Bm,A);o={}
    for k,u in pos.items():
        v=float(f(u))
        if 0<=v<len(U) and abs(float(b(v))-u)<=5 and np.isfinite(Bm[1][int(v)]):o[k]=v
    return o
if __name__=="__main__":
    F=[f for c,f in FR if c==1];X=[rect(f) for f in F];D={f:d.astype(np.float32) for f,d,_ in X}
    with ProcessPoolExecutor(8) as ex:Q={f:q for f,_,q in ex.map(rect,[f for c,f in FR if c!=1 and __import__("os").path.exists(f"{B}maps/{f}.npy")],chunksize=4)}
    at=model(Q,{0,2,3,4});O={f:at(f) for f in F};RW={f:[row(D[f],dist(O[f],k)) for k in range(4)] for f in F}
    i0=5;a=np.nan_to_num(RW[F[i0]][1]);p,_=find_peaks(-cv2.GaussianBlur(a[None],(0,0),2)[0],prominence=.05,distance=12);pos={i0:{n+1:float(u) for n,u in enumerate(p)}};mir=[]
    for i in range(i0,38):
        pos[i+1]=step(pos[i],RW[F[i]],RW[F[i+1]]);J=abs(Zh[F[i]]-Zh[F[i+1]]);m=step(pos[i],RW[F[i]],[r[::-1] for r in RW[F[i+1]]]) if pos[i] else {}
        print(f"frame {i}->{i+1} lid {J:3.0f} px: numbers {len(pos[i])} -> {len(pos[i+1])} (mirrored control would keep {len(m)})")
    rng=np.random.default_rng(1);col={k:tuple(int(x) for x in cv2.cvtColor(np.uint8([[[k*47%180,200,255]]]),cv2.COLOR_HSV2BGR)[0,0]) for k in pos[i0]};S=[]
    for i in(5,12,15,17,18,19,20,22,24,26,28,34):
        f=F[i];a,b,ok=grid(f);q=cv2.cvtColor(np.clip(cv2.imread(f"{M}f/{f}.png",0)[:,:787]*1.7,0,255).astype(np.uint8),8);v=np.clip(np.round(dist(O[f],1)-V[0]).astype(int),0,len(V)-1)
        for k,u in pos[i].items():
            x,y=int(a[v[int(u)],int(u)]),int(b[v[int(u)],int(u)]);cv2.circle(q,(x,y),7,col[k],-1,cv2.LINE_AA)
            for c,t in(((0,0,0),5),(col[k],2)):cv2.putText(q,str(k),(x-9,y-16-(k%2)*22),0,.75,c,t,cv2.LINE_AA)
        y=int(np.clip(TOP[f][:787].min()-90,0,600));q=q[y:y+480].copy();cv2.putText(q,f"frame {i}: {len(pos[i])} numbers",(12,465),0,1,(0,0,0),6);cv2.putText(q,f"frame {i}: {len(pos[i])} numbers",(12,465),0,1,(255,255,255),2);S.append(cv2.resize(q,(630,384),interpolation=cv2.INTER_AREA))
    cv2.imwrite("arcs_show.png",np.vstack([np.hstack(S[i:i+3]) for i in range(0,12,3)]))
