"""Kalman filter on the LID (Valentin 2026-12-30). state = height of the lash line at 5 places across the picture. forward filter + backward smoother (RTS).
prediction: the lid stays, uncertainty grows with how much the PICTURE changed (still picture = lid still). measurements: every candidate line (own find old/new, usual shape at this height); the one nearest the prediction in filter units, weighed with its match, is used; too far = no measurement, keep predicting.
output top_kalman.npz; tests: one-frame jumps, and a planted wrong line in 20 % of open frames."""
import sys,os,json,numpy as np,cv2;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));from lashdata import DATA
N=DATA if DATA.endswith("/") else DATA+"/";M=N+"centreline/mark5/";X=np.arange(787.);KX=np.array([60,230,400,570,740])
L=lambda n:(lambda z:({int(f):t for f,t in zip(z["f"],z["top"])},{int(f):float(m) for f,m in zip(z["f"],z["match"])}))(np.load(N+"blend/"+n))
A,ma=L("top_before_fix.npz");B,mb=L("top_new.npz");FR=json.load(open(M+"frames.json"));cs=sorted({c for c,_ in FR});FF={c:[f for k,f in FR if k==c] for c in cs}
SH=np.array([B[f][KX] for _,f in FR]);SC=np.array([c for c,_ in FR])
def usual(c,h):  # upper line of the usual shape at this height: other clips only; right end = upper quarter, since the known error drops it
    s=SH[SC!=c];k=np.argsort(np.abs(s[:,1]-h))[:60];d=s[k]-s[k][:,1:2];return h+np.r_[np.median(d[:,:3],0),np.percentile(d[:,3:],25,axis=0)]
im={f:cv2.GaussianBlur(cv2.imread(M+f"f/{f}.png",0)[:,:787],(0,0),3).astype(np.float32) for _,f in FR}
def kf(c,plant=None):
    F=FF[c];n=len(F);R0=np.diag([3.,2.,2.,4.,6.])**2;xs=[];Ps=[];xp=[];Pp=[];used=[]
    cand=lambda f:([plant[f]] if plant and f in plant else [A[f][KX],B[f][KX]])
    y=min(((u,abs(u-usual(c,u[1])).sum()) for f in F[:8] for u in cand(f)),key=lambda q:q[1])[0];x=y.copy();P=np.eye(5)*400.
    h0=np.median([B[f][KX[1]] for f in F[:12]])
    for i,f in enumerate(F):
        ch=np.abs(im[f]-im[F[i-1]]).mean() if i else 0;q=4.+(max(0,ch-2.5)*14)**2;Q=q*(.85*np.ones((5,5))+.15*np.eye(5));P=P+Q if i else P;xp.append(x.copy());Pp.append(P.copy());S=P+R0;Si=np.linalg.inv(S);Z=[]
        for u in cand(f):
            U=usual(c,u[1]);near=u[1]<h0+45;Z+= [(u,0.,1.)]+([] if not near or plant and f in plant else [(np.r_[u[:3],U[3:]],.5,2.)])
        d=[((z-x)@Si@(z-x)+pen+((z-usual(c,z[1]))[3:]**2/18**2).sum()*(z[1]<h0+45),z,k) for z,pen,k in Z];b=min(d,key=lambda t:t[0])
        if b[0]<16:G=P@np.linalg.inv(P+R0*b[2]);x=x+G@(b[1]-x);P=(np.eye(5)-G)@P;used.append(f)
        xs.append(x.copy());Ps.append(P.copy())
    for i in range(n-2,-1,-1):C=Ps[i]@np.linalg.inv(Pp[i+1]);xs[i]=xs[i]+C@(xs[i+1]-xp[i+1]);Ps[i]=Ps[i]+C@(Ps[i+1]-Pp[i+1])@C.T
    return dict(zip(F,xs)),used
def full(f,k):       # filtered 5 heights -> whole curve: detail from the closer candidate, bent smoothly to the filtered heights
    t=min((A[f],B[f]),key=lambda t:np.abs(t[KX]-k).sum());p=np.polyfit(KX/400-1,k-t[KX],4);xx=np.clip(X,KX[0],KX[-1])/400-1;return t+np.polyval(p,xx)
if __name__=="__main__":
    K={};nu=0;rng=np.random.default_rng(4);E=[];jump=lambda D,F:(lambda d:int(((np.abs(d[:-1])>10)&(np.abs(d[1:])>10)&(d[:-1]*d[1:]<0)).sum()))(np.diff([D[f].mean() for f in F]));o=[]
    for c in cs:
        F=FF[c];k,u=kf(c);nu+=len(F)-len(u);T={f:full(f,k[f]) for f in F};K.update(T);o.append((c+1,jump(A,F),jump(B,F),jump(T,F)))
        op=[f for f in F if k[f].mean()<k[F[4]].mean()+15];pl={f:k[f]+np.array([0,0,5.,30.,50.]) for f in op if rng.random()<.2};k2,_=kf(c,pl);E+=[(np.abs(pl[f]-k[f]).max(),np.abs(k2[f]-k[f]).max()) for f in pl]
    print("jumps there and back, clip: old, time path, Kalman",o);E=np.array(E);print("planted wrong lines in %d open frames: off by %.0f px, Kalman off by median %.1f, 95%% %.1f"%(len(E),E[:,0].mean(),*np.percentile(E[:,1],[50,95])),"| frames run on prediction",nu)
    np.savez(N+"blend/top_kalman.npz",f=[f for _,f in FR],top=np.array([K[f] for _,f in FR]),match=[max(ma[f],mb[f]) for _,f in FR])
    for part in(0,1):
        S=[]
        for c in cs[part*8:part*8+8]:
            F=FF[c];h=[K[f].mean() for f in F];l=int(np.argmax(h));r=[]
            for i in(4,12,max(0,l-2),max(0,l-1),l,min(46,l+1),min(46,l+3),min(46,l+6),42):
                b=cv2.cvtColor(np.clip(cv2.imread(M+f"f/{F[i]}.png",0)[:,:787]*1.4,0,255).astype(np.uint8),8)
                for D,col in((A,(60,60,255)),(K,(0,220,255))):cv2.polylines(b,[np.int32(np.c_[X,D[F[i]]])],False,col,6)
                b=cv2.resize(b,(175,240),interpolation=cv2.INTER_AREA);cv2.putText(b,"%d/%d"%(c+1,i+1),(4,14),0,.45,(80,255,80),1);r.append(b)
            S.append(np.hstack(r))
        cv2.imwrite(N+f"blend/lidkalman_{part}.png",np.vstack(S))
    print("LIDDONE")
