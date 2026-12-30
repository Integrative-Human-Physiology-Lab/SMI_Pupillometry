# which line finder repeats best on REAL frames? same line in neighbouring frames; best affine between them removed; leftover across the line / sqrt 2 = error of one frame. also share of points kept
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import pickle,numpy as np,cv2;from multiprocessing import Pool
import subpix as S;from subpix import mc
def smooth(v,k):return np.convolve(np.pad(v,k,mode="edge"),np.ones(2*k+1)/(2*k+1),"valid")
def pre(f,s):return cv2.GaussianBlur(np.minimum(cv2.medianBlur(cv2.imread(f"f/{f}.png",0)[:,:787],3),190).astype(np.float32),(0,0),s)
def ridgepath(g,p,sg,R=4.,lam=.6,along=4):
    """smooth sub-pixel path: dark-ridge strength at scale sg on .25 px steps, dynamic programming along the line, parabola at the end"""
    n=S.normals(p);x=np.arange(-R,R+.01,.25);L=np.log(g+6);h=int(3*sg*4);t=np.arange(-h,h+1)/4;k=(t*t/sg**2-1)*np.exp(-t*t/2/sg**2);k-=k.mean();k/=abs(k).sum();xx=np.arange(-R-h/4,R+h/4+.01,.25);V=np.stack([mc(L,(p+a*n).T[::-1],order=3,mode="nearest") for a in xx],1);E=np.stack([np.convolve(v,k,"valid") for v in V]);E=cv2.GaussianBlur(E.astype(np.float32),(1,4*along+1),along);E/=max(np.median(E.max(1)),1e-4);N,m=E.shape;C=E[0].copy();B=np.zeros((N,m),int);D=-lam*((x[:,None]-x[None])/.25)**2*.25
    for i in range(1,N):q=C[None]+D;B[i]=q.argmax(1);C=q.max(1)+E[i]
    j=np.zeros(N,int);j[-1]=C.argmax()
    for i in range(N-1,0,-1):j[i-1]=B[i,j[i]]
    a=np.arange(N);jj=np.clip(j,1,m-2);l,c,r=E[a,jj-1],E[a,jj],E[a,jj+1];o=np.clip(.5*(l-r)/(l-2*c+r-1e-9),-.5,.5);return p+(x[jj]+.25*smooth(o,3))[:,None]*n,c
def all_(f,p):
    o={"carried + whole-pixel snap (now)":p};g=pre(f,.7)
    for sg in(1.5,2.2,3.):o["smooth path, scale %.1f"%sg]=ridgepath(g,p,sg)[0]
    X0=S.X;w=np.exp(-.5*(X0/2.5)**2);q=p.copy();n=S.normals(p);V=np.stack([mc(g,(p+a*n).T[::-1],order=3,mode="nearest") for a in X0],1);V=cv2.GaussianBlur(V.astype(np.float32),(1,9),3);base=np.minimum(V[:,:6].mean(1),V[:,-6:].mean(1))[:,None];d=np.clip(base-V,0,None)*w;o["centre of darkness"]=p+smooth((d*X0).sum(1)/np.maximum(d.sum(1),1e-3),3)[:,None]*n;return o
def pair(a):
    f,h,ls=a;cv2.setNumThreads(1);R=[]
    for p,q in ls:
        A,B=all_(f,p),all_(h,q);r=[]
        for k in A:
            u,v=A[k],B[k];M=np.c_[u,np.ones(len(u))];t=S.normals(v)
            W=np.eye(3)[:,:2]
            from scipy.spatial import cKDTree
            for _ in range(6):m=M@W;d,i=cKDTree(v).query(m);nn=t[i];e=((v[i]-m)*nn).sum(1);J=np.c_[M*nn[:,:1],M*nn[:,1:]];c=M[:,:2].mean(0);W=W+np.linalg.lstsq(np.r_[J,1e-1*np.eye(6)*[60,60,.1,60,60,.1]],np.r_[e,np.zeros(6)],rcond=None)[0].reshape(2,3).T
            m=M@W;d,i=cKDTree(v).query(m);e=((v[i]-m)*t[i]).sum(1)[4:-4];r.append((abs(e).mean()/1.414,np.sqrt((e**2).mean()/2)))
        R.append(r)
    return R
if __name__=="__main__":
    W=pickle.load(open("detect/fan_data.pkl","rb"));good=pickle.load(open("clean/detect/fan_data.pkl","rb"));J=[]
    for c,V in W.items():
        by={}
        for k in good[c]:
            for f in V[k]:
                if f+1 in V[k] and f%3==0 and len(V[k][f])>25:by.setdefault(f,[]).append((V[k][f],V[k][f+1]))
        J+=[(f,f+1,v) for f,v in by.items()]
    with Pool(3) as P:R=[x for r in P.map(pair,J,chunksize=1) for x in r]
    R=np.array(R);nm=list(all_(J[0][0],J[0][2][0][0]));print(len(R),"line pairs")
    for i,k in enumerate(nm):print("%-36s one-frame error: median %.3f px, mean %.3f, best quarter %.3f | lines under .2 px %.0f%% | better than now in %.0f%%"%(k,np.median(R[:,i,0]),R[:,i,0].mean(),np.percentile(R[:,i,0],25),100*(R[:,i,0]<.2).mean(),100*(R[:,i,0]<R[:,0,0]).mean()))
    # truth on drawn hairs is in subpix.py; crowded truth: two extra hairs 6-10 px away
    rng=np.random.default_rng(1);import json;from scipy.special import erf;F=[f for _,f in json.load(open("frames.json"))];T={k:[] for k in nm}
    for _ in range(120):
        f=int(rng.choice(F));I=cv2.imread(f"f/{f}.png",0)[:,:787].astype(np.float32);x0,y0=rng.uniform(250,600),rng.uniform(520,680);a=rng.uniform(.3,1.4);t=np.linspace(0,1,50);P0=np.c_[x0+90*t*np.cos(a)+12*t*t,y0+90*t*np.sin(a)];n=S.normals(P0);H=[P0,P0+n*(rng.uniform(5,10)+rng.uniform(-3,6)*t)[:,None],P0-n*(rng.uniform(5,10)+rng.uniform(-3,6)*t)[:,None]];y1,x1=int(y0)-30,int(x0)-30;yy,xx=np.mgrid[y1:y1+160,x1:x1+180];ok=(xx<787)&(xx>=0);Q=np.c_[xx[ok],yy[ok]].astype(float);J_=I.copy()
        for h in H:
            d=np.full(len(Q),1e9)
            for u,v in zip(h[:-1],h[1:]):ab=v-u;q=np.clip(((Q-u)@ab)/(ab@ab),0,1);d=np.minimum(d,np.hypot(*(Q-u-q[:,None]*ab).T))
            al,b,w=rng.uniform(.06,.25),rng.uniform(1.4,2.2),rng.uniform(2,5);J_[yy[ok],xx[ok]]*=1-al*.5*(erf((d+w/2)/(1.414*b))-erf((d-w/2)/(1.414*b)))
        cv2.imwrite("sub/_t.png",np.clip(J_+rng.normal(0,1.2,I.shape),0,255).astype(np.uint8));st=P0+n*(rng.uniform(-1.5,1.5)+np.interp(t,[0,.5,1],rng.normal(0,.5,3)))[:,None];g=cv2.imread("sub/_t.png",0);old=cv2.imread
        cv2.imread=lambda *_:g
        try:o=all_(0,st)
        finally:cv2.imread=old
        for k in nm:T[k].append(abs(((o[k]-P0)*n).sum(1))[4:-4])
    print("CROWDED FAINT drawn hairs (contrast 6-25 %, neighbours 5-10 px away):")
    for k in nm:e=np.concatenate(T[k]);print("%-36s median %.3f mean %.3f px, within .2 px %.0f%%"%(k if "now" not in k else "start, before refining",np.median(e),e.mean(),100*(e<.2).mean()))
