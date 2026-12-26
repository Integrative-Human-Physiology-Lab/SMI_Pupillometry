# trace the shadow stripes S1..S4 on the white of the eye in frame 16 and carry them through 7..17 (picture darkness only)
import sys;sys.path[:0]=["detect","."]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from f2c import *
    from rigid import rs
from scipy.ndimage import map_coordinates as mc
from scipy.optimize import differential_evolution as DE
def E(f):
    a=np.log(np.minimum(im(42608+f),200).astype(np.float32)+8);a[im(42608+f)>185]=np.nan;m=np.isfinite(a).astype(np.float32);a=np.nan_to_num(a);b=lambda s:cv2.GaussianBlur(a,(0,0),s)/np.maximum(cv2.GaussianBlur(m,(0,0),s),1e-3);return np.clip(b(14)-b(2.5),-.15,.15)
EE={f:E(f) for f in range(7,18)}
G={"S1":[(309,392),(306,410),(302,430),(297,450),(293,465)],"S2":[(360,405),(351,420),(341,438),(331,456),(323,472)],"S3":[(403,422),(393,434),(380,448),(367,463),(354,478)],"S4":[(456,462),(453,480),(447,498),(436,516),(420,532),(406,546)]}
def carry(f,q,big):
    e=EE[f];c=q.mean(0);R=28 if big else 12;g=lambda m:(q-c)@np.array([[np.cos(m[2]),-np.sin(m[2])],[np.sin(m[2]),np.cos(m[2])]]).T+c+m[:2]
    d=np.gradient(q,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];N=np.c_[-d[:,1],d[:,0]]
    s=lambda m:-(lambda p:(mc(e,p.T[::-1],order=1)-.5*(mc(e,(p+11*N).T[::-1],order=1)+mc(e,(p-11*N).T[::-1],order=1))).mean())(g(m))+.02*((m[0]**2+m[1]**2)/R**2+(m[2]/.25)**2)
    r=DE(s,[(-R,R),(-R,R*(3.2 if big else 1)),(-.3,.3)],seed=0,maxiter=60,popsize=12);return g(r.x),-s(r.x)
if __name__=="__main__":
    O={}
    for k,q in G.items():
        q=rs(settle(q,-EE[16]*3),25);t={16:q};c={}
        t[17],c[17]=carry(17,q,0)
        for f in range(15,6,-1):t[f],c[f]=carry(f,t[f+1],f in(12,))
        b=t[8]
        for f in range(9,17):b,_=carry(f,b,f==13)
        D=np.hypot(*(b[:,None]-t[16][None]).transpose(2,0,1));O[k]=t;print(k,"there and back 16->8->16: %.1f px"%np.median(D.min(1)),{f:round(float(c[f]),3) for f in sorted(c)})
    json.dump({k:{str(f):q.round(2).tolist() for f,q in t.items()} for k,t in O.items()},open("detect/stripes.json","w"))
    R=[]
    for f in(8,11,12,13,14,16):
        y0=480 if f<12 else 420 if f==12 else 360;u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),190)),8)[y0:y0+220,240:500],None,fx=2.2,fy=2.2,interpolation=2);e=u.copy()
        for (k,t),c_ in zip(O.items(),((120,230,120),(80,220,255),(255,190,90),(200,140,255))):cv2.polylines(e,[((t[f]-[240,y0]+.5)*2.2).astype(np.int32)],0,c_,2,16)
        cv2.putText(u,"frame %d"%f,(6,22),0,.7,(80,255,255),2);R.append(np.hstack([u,e]))
    cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[i:i+2]) for i in(0,2,4)]))
