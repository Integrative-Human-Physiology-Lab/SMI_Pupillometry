# K and trident as two groups in 3D: placed in frame 18 at height h above the 12 mm eye, carried by the lid (turn about the eye centre), seen by the page's camera. Heights = Valentin's K settings. How much higher / lower is the trident? Data: how far the two move apart in the blink.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from kt5 import *
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
g=GE;C=np.array(g["T"][4],float);pos,fw,rt,upv=(np.array(g[k],float) for k in("pos","fwd","rt","up"));W,Hh,F,Re=g["W"],g["H"],g["F"],g["R"]
def lift(P,h):
    P=np.asarray(P,float);sx=W-1-(P[:,0]-235);sy=Hh-P[:,1];d=fw+rt*((sx-W/2)/F)[:,None]+upv*((sy-Hh/2)/F)[:,None];d/=np.linalg.norm(d,axis=1)[:,None];c=pos-C;q=d@c;r=Re+h;return pos+d*(-q-np.sqrt(np.maximum(q*q-c@c+r*r,0)))[:,None]
def proj(X):c=X-pos;z=c@fw;return np.c_[W-1-(W/2+F*(c@rt)/z)+235,Hh-(Hh/2+F*(c@upv)/z)]
def rot(ax,a):ax=ax/np.linalg.norm(ax);k=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]);return np.eye(3)+np.sin(a)*k+(1-np.cos(a))*k@k
raw=lambda p:p+[900,0]
f0=42717;KL=[q[:int(len(q)*.75):6] for n,q in K.items() if n!="tail"];TL=[q[::8] for q in T.values()]
def ev(f):
    a=L.rd(f"f/{f}.png");m=(a<150)&(L.y_>250);n=lambda z:L.nrm(L.ridge(z.astype(np.float32)),m);return cv2.GaussianBlur((n(np.minimum(a,150))+n(150-L.rd(f"v/lashnet2/{f}.png")*150/255)+n(150-L.rd(f"v/ucs/{f}.png")*150/255))/3*m,(0,0),1.5).astype(np.float32)
def shift(E,P,r=18):
    P=np.vstack(P);s=np.arange(-r,r+1);M=np.array([[map_coordinates(E,[P[:,1]+dy,P[:,0]+dx],order=1).mean() for dx in s] for dy in s]);M=M-.0004*np.hypot(*np.meshgrid(s,s));j,i=np.unravel_index(M.argmax(),M.shape);return np.array([s[i],s[j]],float),M.max()
fr=[f for f in b["frames"] if f-42699 in range(1,32)];O={}
for f in fr:E=ev(f);k=[Q.back(q,f) for q in KL];t=[Q.back(q,f) for q in TL];sk,ck=shift(E,k);st,ct=shift(E,t);O[f]=(raw(np.vstack(k)+sk),raw(np.vstack(t)+st))
kb,tb=box([raw(Q.back(q,f0)) for q in K.values()]),box([raw(Q.back(q,f0)) for q in T.values()]);k0,t0=O[f0];HK=hgt(kb(k0));HTown=hgt(tb(t0));HTsame=hgt(kb(t0));HTsame=np.maximum(HTsame,0)
print("height above the eye, mm: K %.1f to %.1f (mean %.1f) | trident, same settings in its own box %.1f to %.1f (mean %.1f)"%(HK.min(),HK.max(),HK.mean(),HTown.min(),HTown.max(),HTown.mean()))
def fit(hk,ht,F_,full=False):
    X=lift(k0,hk);Y=lift(t0,ht);n=len(F_)
    def res(p):
        ax=np.array([1,p[0],p[1]]);r=[]
        for i,f in enumerate(F_):
            R=rot(ax,p[2+2*i]);sl=np.array([p[3+2*i],0]);a,bb_=proj((X-C)@R.T+C)+sl-O[f][0],proj((Y-C)@R.T+C)+sl-O[f][1];r+=[a.ravel()/np.sqrt(len(a)),bb_.ravel()/np.sqrt(len(bb_)),[p[3+2*i]/20]]
        return np.concatenate(r)
    s=least_squares(res,np.zeros(2+2*n),x_scale=np.r_[.1,.1,np.tile([.02,2],n)],loss="soft_l1",f_scale=3,max_nfev=60);r=res(s.x);d=np.sqrt(np.mean(r**2)*len(r)/(4*n));return (d,s) if full else d
FR_=[f for f in fr if (f-42699)%2==0 or f==f0]
base=fit(HK,HTown,FR_);print("error px (both groups, even frames): K settings on the trident in its own box %.2f | one shared height map, so touching where they cross %.2f"%(base,fit(HK,HTsame,FR_)))
D=np.arange(-5,5.1,1.);e=[fit(HK,np.maximum(HTown+d,.1),FR_) for d in D];print("trident raised by mm:",{float(d):round(v,2) for d,v in zip(D,e)})
odd=[f for f in fr if (f-42699)%2==1];e2=[fit(HK,np.maximum(HTown+d,.1),odd) for d in D];print("same on odd frames:   ",{float(d):round(v,2) for d,v in zip(D,e2)})
for nm,h in(("K flat 2, T flat 2",(2,2)),("K 4, T 2",(4,2)),("K 2, T 4",(2,4)),("K 6, T 2",(6,2))):print(nm,round(fit(np.full(len(k0),h[0]*1.),np.full(len(t0),h[1]*1.),FR_),2),end=" | ")
