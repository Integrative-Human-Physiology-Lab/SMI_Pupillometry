# carry the lash list outward from the good frames, frame by frame, with the toolbox: movement (dense flow on fine detail) -> affine of the whole band -> pull onto the lash map made of 17 still views (rule learnt on clip 1 only) -> small own move per lash.
# test: start at one good frame, arrive at another good frame that is NOT used; compare with its own positions. against: lines left where they were, movement only, mirrored own-move control
import sys,os,json,pickle,numpy as np,cv2,warnings;warnings.filterwarnings("ignore");sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import map_coordinates as mc,gaussian_filter1d as g1
cv2.setNumThreads(1);T="../../track/";L=json.load(open("../../lashview/lines.json"));G={int(k):[np.array(l) for l in v] for k,v in L["frames"].items()};good=sorted(G);N0=49380
ST=["raw","local","log","flat","hp","mid","ridge","ridgew","orient","hat","bright","grad","loggrad","sharp","deconv","deep","contour"]
def feats(V,f,pts):
    o=[]
    for k in ST:
        I=V.make(k,f);I=I if I.ndim==3 else cv2.cvtColor(I,cv2.COLOR_GRAY2BGR);o.append(cv2.GaussianBlur(I.astype(np.float32),(0,0),.6))
    A=np.concatenate(o,2)
    if pts is None:return A
    return np.stack([mc(A[...,c],[pts[:,1],pts[:,0]],order=1) for c in range(A.shape[2])],1)
def rule():
    import views as V
    X=[np.asarray(x,float) for x in pickle.load(open("detect/strand_em.pkl","rb"))["clip"]["X"]];F=[int(f) for f in pickle.load(open("detect/strand_all.pkl","rb"))["G0"]["F"]];A=[];y=[]
    for t in range(0,len(F),2):
        al=np.concatenate([x[t] for x in X]);P=[]
        for x in X:
            a=x[t][::4];d=np.gradient(a,axis=0);d/=np.hypot(*d.T)[:,None]+1e-9;n=np.c_[-d[:,1],d[:,0]];P+=[(p,1) for p in a]
            for s in(-1,1):P+=[(p,0) for p in a+6*s*n if np.hypot(*(al-p).T).min()>4.5]
        A.append(feats(V,F[t],np.array([p for p,_ in P])));y+=[k for _,k in P]
    A=np.concatenate(A);y=np.array(y);A=np.c_[A,A**2/255.];m,s=A.mean(0),A.std(0)+1e-6;Z=(A-m)/s;S=np.cov(Z[y==1].T)+np.cov(Z[y==0].T)+.05*np.eye(Z.shape[1]);w=np.linalg.solve(S,Z[y==1].mean(0)-Z[y==0].mean(0));q=Z@w;c=(q[y==1].mean()+q[y==0].mean())/2;return m,s,w,c,(q[y==1].std()+q[y==0].std())/2
def lashmap(a):
    f,I,R=a;import views as V;V.im=lambda g:I.astype(np.float32);A=feats(V,f,None);m,s,w,c,d=R;n=A.shape[2];q=np.tensordot(A,(w[:n]/s[:n]).astype(np.float32),1)+np.tensordot(A*A/255.,(w[n:]/s[n:]).astype(np.float32),1)-float((m/s)@w)-c;return f,(1/(1+np.exp(-np.clip(q/d*2,-20,20)))*255).astype(np.uint8)
def nrm(x):d=np.gradient(x,axis=0);d/=np.hypot(*d.T)[:,None]+1e-9;return np.c_[-d[:,1],d[:,0]]
def hpv(I):m=np.minimum(I.astype(np.float32),190);return np.clip(128+4*(cv2.GaussianBlur(m,(0,0),1)-cv2.GaussianBlur(m,(0,0),9)),0,255).astype(np.uint8)
def rob(P,Q,ridge=0):
    A=np.c_[P-P.mean(0),np.ones(len(P))];w=np.ones(len(P));D=Q-P
    for _ in range(8):W=A*w[:,None];c=np.linalg.solve(W.T@W+np.diag([ridge,ridge,1e-6]),W.T@(D*w[:,None]));r=np.hypot(*(D-A@c).T);w=1/np.sqrt(np.maximum(1,r/1.))
    return P+A@c
OF=np.arange(-4,4.01,.25)
def step(x,Ia,Ib,E,mode):   # lines x (list) from picture a to b
    P=np.concatenate(x);cut=np.cumsum([len(l) for l in x])[:-1];x0,y0=np.maximum(P.min(0)-60,0).astype(int);x1,y1=np.minimum(P.max(0)+60,[960,1080]).astype(int);d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(np.ascontiguousarray(hpv(Ia)[y0:y1,x0:x1]),np.ascontiguousarray(hpv(Ib)[y0:y1,x0:x1]),None);u=np.stack([mc(d[...,k],[P[:,1]-y0,P[:,0]-x0],order=1,mode="nearest") for k in(0,1)],1);P1=rob(P,P+u,200.)
    if mode=="flow":return np.split(P1,cut)
    for wide in(1.,.6):      # pull the whole band onto the lash map, across the lashes only
        l=np.split(P1,cut);n=np.concatenate([nrm(q) for q in l]);S=mc(E,[P1[:,1,None]+OF[None]*n[:,1:],P1[:,0,None]+OF[None]*n[:,:1]],order=1);S=np.concatenate([g1(s,2,axis=0,mode="nearest") for s in np.split(S,cut)])-.02*255*np.abs(OF)*wide**-1;k=S.argmax(1);h=S.max(1)-np.median(S,1);w=np.clip(h/60.,0,1)+1e-3;b=OF[k];A=np.c_[(P1-P1.mean(0))/100,np.ones(len(P1))];M=np.concatenate([A*n[:,:1],A*n[:,1:]],1);r=b.copy()
        for _ in range(8):W=M*w[:,None];c=np.linalg.solve(W.T@W+np.diag([30,30,.1]*2),W.T@(b*w));e=np.abs(b-M@c);w=(np.clip(h/60.,0,1)+1e-3)/np.sqrt(np.maximum(1,e/.8))
        P1=P1+np.c_[A@c[:3],A@c[3:]]
    if mode=="band":return np.split(P1,cut)
    o=[]
    for q in np.split(P1,cut):    # own small move: one shift and one tilt per lash, costs movement
        n=nrm(q);S=mc(E,[q[:,1,None]+OF[None]*n[:,1:],q[:,0,None]+OF[None]*n[:,:1]],order=1);v=np.linspace(-1,1,len(q));b=(-1e9,0,0)
        for t in(-1,-.5,0,.5,1):
            for s in np.arange(-1.5,1.51,.25):z=np.mean([S[i,int(np.clip(round((s+t*v[i]+4)/.25),0,32))] for i in range(len(q))])-14*abs(s)-10*abs(t);b=max(b,(z,s,t))
        o.append(q+(b[1]+b[2]*v)[:,None]*n*.6)
    return o
def supp(x,E):   # lash map on the line against 6 px beside, per lash
    r=[]
    for q in x:n=nrm(q);f=lambda s:mc(E,[q[:,1]+s*n[:,1],q[:,0]+s*n[:,0]],order=1).mean();r.append((f(0)-(f(6)+f(-6))/2)/255)
    return np.array(r)
def load(rng):return {f:(np.load(T+f"p{f}.npy"),cv2.imread(T+f"m{f}.png",0)) for f in rng}
def dist(x,y):return np.array([np.median(np.abs(((a-b)*nrm(b)).sum(1))) for a,b in zip(x,y)])
def pair(a):
    a_,b_=a;s=1 if b_>a_ else -1;fs=list(range(a_,b_+s,s));D=load(fs);o={}
    for m in("flow","band","own"):
        x=G[a_]
        for f,g in zip(fs,fs[1:]):x=step(x,D[f][0],D[g][0],D[g][1].astype(np.float32),m)
        o[m]=dist(x,G[b_])
    o["still"]=dist(G[a_],G[b_]);o["other lash"]=np.array([dist([x[i]],[G[b_][j]])[0] if len(x[i])==len(G[b_][j]) else np.nan for i,j in zip(range(22),np.r_[1:22,0])]);return a_,b_,o
def main():
    z=np.load("../../../fullrec/frames.npz",allow_pickle=True);op=z["openness"];REACH=25;W=set()
    for g in good:
        for s in(-1,1):
            for k in range(REACH+1):
                f=g+s*k
                if not N0<=f<N0+24119 or not op[f]>.12:break
                W.add(f)
    PR=[(a,b) for i,a in enumerate(good) for b in good[i+1:] if 2<=b-a<=20 and all(f in W for f in range(a,b+1))];print("frames in reach",len(W),"test pairs",len(PR),flush=True);R=rule()
    pts=np.array(json.load(open("../../lashview/pts.json")));cap=cv2.VideoCapture("C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622_V0215_20780207_165810_1.mp4");need=sorted(f for f in W if not os.path.exists(T+f"m{f}.png"))
    def gen():
        i=N0
        while need and i<=need[-1]:
            ok=cap.grab()
            if not ok:break
            if i in W and i>=need[0] and not os.path.exists(T+f"m{i}.png"):I=cv2.cvtColor(cap.retrieve()[1],cv2.COLOR_BGR2GRAY)[:,900:1860];np.save(T+f"p{i}.npy",I);yield i,I,R
            i+=1
    with ProcessPoolExecutor(12) as ex:
        import itertools;it=gen();n=0
        while True:
            c=list(itertools.islice(it,96))
            if not c:break
            for f,E in ex.map(lashmap,c):cv2.imwrite(T+f"m{f}.png",E)
            n+=len(c);print("maps",n,"of",len(need),flush=True) if n%960==0 else None
        r=np.random.default_rng(0);PR=[PR[i] for i in sorted(r.permutation(len(PR))[:400])];O=list(ex.map(pair,PR+[(b,a) for a,b in PR],chunksize=4))
    pickle.dump(O,open(T+"test.pkl","wb"));gap=np.array([abs(b-a) for a,b,_ in O]);mv=np.array([np.nanmedian(o["still"]) for *_,o in O])
    for nm,k in[("gap %d-%d"%g,(gap>=g[0])&(gap<=g[1])) for g in((2,4),(5,9),(10,20))]+[("lashes moved %g-%g px"%g,(mv>=g[0])&(mv<g[1])) for g in((0,3),(3,10),(10,99))]:
        if k.sum():
            print("%-24s pairs %d |"%(nm,k.sum())," | ".join("%s %.2f (within 2 px %.2f)"%(m,np.nanmedian(q),np.nanmean(q[~np.isnan(q)]<2)) for m in("still","flow","band","own","other lash") for q in [np.concatenate([o[m] for (_,_,o),z_ in zip(O,k) if z_])]),flush=True)
    print("TRACKTEST DONE")
if __name__=="__main__":main()
