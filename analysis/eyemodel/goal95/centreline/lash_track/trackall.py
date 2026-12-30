from band import *
import heapq,pickle
from multiprocessing import Pool
W,HH=340,180;SP=40;NX=np.arange(0,BW+1,SP);NY=np.arange(0,BH+1,SP);NG=np.stack(np.meshgrid(NX,NY),-1).astype(float);nx,ny=len(NX),len(NY);BR=cv2.BORDER_REPLICATE
def at(F,p):
    p=np.asarray(p,float);m=(p.reshape(-1,2)/SP).astype(np.float32);return np.stack([cv2.remap(F[...,k].astype(np.float32),m[:,0][None],m[:,1][None],1,borderMode=BR)[0] for k in(0,1)],1).reshape(p.shape)
class Map:   # x -> (x-c)A'+c2 + residual(x)
    def __init__(s,A,c,c2,R=None):s.A,s.c,s.c2,s.R=A,np.array(c,float),np.array(c2,float),np.zeros((ny,nx,2)) if R is None else R
    def __call__(s,p):p=np.asarray(p,float);return (p-s.c)@s.A.T+s.c2+at(s.R,p)
def inv(f,g,y,n=25):   # solve f(x)=y, start from affine inverse g
    x=(y-f.c2)@np.linalg.inv(f.A).T+f.c
    for _ in range(n):x=x-.7*((f(x)-y)@np.linalg.inv(f.A).T)
    return x
def gsm(R,w,s,prior):
    g=lambda x:cv2.GaussianBlur(x,(0,0),s,borderType=cv2.BORDER_CONSTANT);W_=g(w)+prior;return np.stack([g(w*R[...,k])/W_ for k in(0,1)],-1)
def local(hi,hj,m):
    e=cv2.GaussianBlur(np.maximum(ridge(hi),0),(0,0),22);rw=cv2.remap(e,NG[...,0].astype(np.float32),NG[...,1].astype(np.float32),1,borderMode=BR);rw=(rw/np.quantile(e,.97)).clip(0,1).astype(np.float32);bi=cv2.GaussianBlur(hi,(0,0),1.2);bj=cv2.GaussianBlur(hj,(0,0),1.2)
    for half,st,rad,ds,sg,pr in((60,5,16,4,2.,.08),(44,4,8,2,1.5,.06),(30,3,3,1,1.1,.05),(24,2,1,.5,1.,.05)):
        o=np.arange(-half,half+1,st);q=np.stack(np.meshgrid(o,o),-1).reshape(-1,2).astype(float);P=NG.reshape(-1,2);k=np.where(rw.ravel()>.12)[0];P=P[k];T=cv2.remap(bi,(P[:,0,None]+q[:,0]).astype(np.float32),(P[:,1,None]+q[:,1]).astype(np.float32),1,borderMode=BR);T=T-T.mean(1,keepdims=True);T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-6
        C=m(P);Q=C[:,None]+q[None]@m.A.T;d=np.arange(-rad,rad+.01,ds);S=[];D=[(x,y) for x in d for y in d]
        for x,y in D:
            B=cv2.remap(bj,(Q[...,0]+x).astype(np.float32),(Q[...,1]+y).astype(np.float32),1,borderMode=BR);B=B-B.mean(1,keepdims=True);S.append((T*B).sum(1)/(np.linalg.norm(B,axis=1)+1e-6))
        S=np.array(S)-.0008*np.array([x*x+y*y for x,y in D])[:,None];b=S.argmax(0);dl=np.array(D,float)[b];s=S.max(0).clip(0)
        R=np.zeros((ny*nx,2),np.float32);w=np.zeros(ny*nx,np.float32);R[k]=dl;w[k]=(s**2)*rw.ravel()[k];tot=m.R+gsm(R.reshape(ny,nx,2),w.reshape(ny,nx),sg,pr).astype(float);m=Map(m.A,m.c,m.c2,tot)
    return m,float(np.median(s))
def edge(a):   # template round cen in frame i -> frame j of clip cj
    ci,i,cj,j,cen,wide=a;hi,hj=full(ci,i),full(cj,j);b=match(hi,hj,cen,W,HH,near=None if wide else cen,rad=None if wide else 60+90*min(abs(i-j),3));v,A,c2=fine(hi,hj,cen,b[1],b[2],W,HH);return v,A,c2
def run(cseed):
    c,seed,cen=cseed;cv2.setNumThreads(2);a0,b0,_=CL[c];T={seed:dict(par=None,s=1.,A=np.eye(2),cen=np.array(cen,float),c2=np.array(cen,float))};heap=[]
    def push(i):
        for d in(1,-1,2,-2,3,-3,5,-5,8,-8,14,-14,24,-24,40,-40):
            j=i+d
            if a0<=j<=b0 and j not in T:
                cn=T[i]["c2"]
                if not(60<cn[0]<BW-60 and 30<cn[1]<BH-20):continue
                v,A,c2=edge((c,i,c,j,cn,False));heapq.heappush(heap,(-v,i,j,A,c2,cn))
    push(seed)
    while heap:
        v,i,j,A,c2,cn=heapq.heappop(heap)
        if j in T:continue
        T[j]=dict(par=i,s=-v,A=A,cen=cn,c2=c2);push(j)
    M={seed:Map(np.eye(2),cen,cen)};Q={seed:1.};via={seed:seed};hs=full(c,seed)
    def aff(j):   # seed -> j, affine only, by composition
        if j==seed:return np.eye(2),np.array(cen,float)
        t=T[j];A,p=aff(t["par"]);return t["A"]@A,(p-t["cen"])@t["A"].T+t["c2"]
    for j in sorted(T,key=lambda j:0 if j==seed else -T[j]["s"]):
        if j==seed:continue
        A,p=aff(j);v,A1,p1=fine(hs,full(c,j),np.array(cen,float),A,p,W,HH)
        if v<.45:   # too different from the start frame: pass through the best ancestor
            M[j]=None;T[j]["direct"]=v;continue
        M[j],q=local(hs,full(c,j),Map(A1,cen,p1));Q[j]=v;via[j]=seed;T[j]["direct"]=v
    def get(j):
        if M.get(j) is not None:return M[j]
        t=T[j];pm=get(t["par"]);lm,q=local(full(c,t["par"]),full(c,j),Map(t["A"],t["cen"],t["c2"]));P=pm(NG);D=lm(P);A,p=aff(j);R=D-((NG-np.array(cen))@A.T+p);M[j]=Map(A,cen,p,R);Q[j]=min(Q[t["par"]],t["s"]);via[j]=t["par"];return M[j]
    for j in T:get(j)
    return c,seed,cen,{j:dict(A=M[j].A,c=M[j].c,c2=M[j].c2,R=M[j].R,q=Q[j],s=T[j]["s"],par=T[j]["par"]) for j in T}
if __name__=="__main__":
    t=time.time();P=json.load(open("../../physics/data/partly.json"));mid=lambda g:np.median(np.vstack([np.array(v,float) for k,v in P[str(g)].items() if k[0]!="S"]),0)+[235-BX,-BY]
    seeds=[(0,50009,mid(50009)),(1,42616,mid(42616)),(2,42955,mid(42955))]
    # clips 4 and 5: find the clump from the three known frames
    for c in(3,4):
        best=(-1,)
        for ci,i,cn in seeds[:3]:
            for j in range(CL[c][0],CL[c][1]+1,6):
                v,A,c2=edge((ci,i,c,j,cn,True))
                if v>best[0]:best=(v,j,c2,i)
        print("clip",c+1,"found from",best[3],"in frame",best[1],"score %.2f"%best[0],best[2].round(),flush=True);seeds.append((c,best[1],best[2]))
    with Pool(3) as p:out=[]; 
    with Pool(3) as p:
        for r in p.imap_unordered(run,seeds):
            out.append(r);c=r[0];s=np.array([r[3][j]["q"] for j in sorted(r[3])]);print("clip",c+1,"frames",len(s),"match score median %.2f, below 0.5 in %d: %s"%(np.median(s),(s<.5).sum(),[j for j in sorted(r[3]) if r[3][j]["q"]<.5]),round(time.time()-t),"s",flush=True);pickle.dump(out,open("maps.pkl","wb"))
