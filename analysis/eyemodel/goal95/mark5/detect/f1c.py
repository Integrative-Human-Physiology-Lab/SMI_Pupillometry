# frame 1: full-length upper lashes. Each line is grown at its lower end along the dark ridge until the ridge ends; then settled on the dark centre
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from chain1 import *
f=42609;a=cv2.GaussianBlur(np.log(np.minimum(im(f),170).astype(np.float32)+8),(0,0),1.6);N=cv2.imread(f"v/lashnet/{f}.png",0).astype(np.float32)/255;N=cv2.GaussianBlur(N,(0,0),1.2)
def con(p,t,w=8):
    s=np.arange(-6,7,3.)[:,None]*t+p;n=np.array([-t[1],t[0]]);S=lambda q:mc(a,[q[:,1],q[:,0]],order=1,mode="nearest");return float((np.minimum(S(s+n*w),S(s-n*w))-S(s)).mean())
def grow(q,mx=90):
    q=list(q);t=q[-1]-q[-10];t/=np.linalg.norm(t);bad=0;n0=len(q)
    while len(q)-n0<mx/2 and bad<6:
        b=max(((con(q[-1]+2*r,r)+.12*float(mc(N,[[(q[-1]+4*r)[1]],[(q[-1]+4*r)[0]]],order=1)[0])-.25*abs(an),r) for an in np.radians(np.arange(-16,17,4)) for r in [np.array([t[0]*np.cos(an)-t[1]*np.sin(an),t[0]*np.sin(an)+t[1]*np.cos(an)])]),key=lambda z:z[0]);t=.6*t+.4*b[1];t/=np.linalg.norm(t);p=q[-1]+2*t
        if not(5<p[0]<780 and 5<p[1]<1070):break
        q.append(p);bad=bad+1 if con(p,t)<.035 else 0
    return np.array(q[:len(q)-bad]),(len(q)-bad-n0)*2
out={};rep={}
for n,q in zip(SRC,V):
    q,g=(q,0) if n=="65" else grow(q);q=gf(q,3,axis=0,mode="nearest");d=np.gradient(q,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]+1e-9;m=np.c_[-d[:,1],d[:,0]];k=np.arange(-5,5.1,.5);X=np.stack([mc(a,[q[:,1]+m[:,1]*j,q[:,0]+m[:,0]*j],order=1,mode="nearest") for j in k],1);X=gf(X,4,axis=0,mode="nearest")+.002*k**2;o=gf(k[X.argmin(1)],5,mode="nearest");out[n]=q+m*o[:,None];rep[n]=g
print("grown px:",rep);json.dump({n:q[::4].round(2).tolist() for n,q in out.items()},open("detect/f1c.json","w"))
z=2.5;X0=(150,690);u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8)[690:1060,150:787],None,fx=z,fy=z,interpolation=2);e=u.copy()
for i,(n,q) in enumerate(out.items()):
    k=((q-X0+.5)*z).astype(np.int32);co=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[i*20,220,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(e,[k],0,co,2,16);cv2.putText(e,n,tuple(int(v) for v in k[-1]+[3,14]),0,.7,co,2,16)
cv2.imwrite("nets/chk.png",np.vstack([u,e]))
