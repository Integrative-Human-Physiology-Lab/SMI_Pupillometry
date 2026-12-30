import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from rigid import rs
    from feat import im
import json,cv2,numpy as np
from scipy.ndimage import map_coordinates as mc
from scipy.optimize import differential_evolution as DE
def E(f):
    n=cv2.imread(f"v/ucs/{42608+f}.png",0).astype(np.float32)/255;l=cv2.imread(f"v/lashnet/{42608+f}.png",0).astype(np.float32)/255
    a=cv2.GaussianBlur(np.log(np.minimum(im(42608+f),170).astype(np.float32)+8),(0,0),1.5);r=np.clip(cv2.GaussianBlur(a,(0,0),9)-a,-.1,.2)
    return .5*cv2.GaussianBlur(n,(0,0),1.5)+.3*cv2.GaussianBlur(l,(0,0),1.5)+2*r
EE={f:E(f) for f in range(5,18)}
def carry(f,q,big):
    e=EE[f];c=q.mean(0);R=30 if big else 14
    g=lambda m:(q-c)@np.array([[np.cos(m[2]),-np.sin(m[2])],[np.sin(m[2]),np.cos(m[2])]]).T*(1+m[3])+c+m[:2]
    s=lambda m:-mc(e,g(m).T[::-1],order=1,mode="constant").mean()+.05*((m[0]**2+m[1]**2)/R**2+(m[2]/.2)**2+(m[3]/.15)**2)
    r=DE(s,[(-R,R),(-R*(2.5 if big else 1),R*(2.5 if big else 1)),(-.3,.3),(-.15,.15)],seed=0,maxiter=70,popsize=12);return g(r.x),float(mc(e,g(r.x).T[::-1],order=1).mean())
T=json.load(open("detect/tri16.json"));C3=json.load(open("detect/f3c.json"));O={}
def nd(P,Q):D=np.hypot(*(P[:,None]-Q[None]).transpose(2,0,1));return min(np.median(D.min(1)),np.median(D.min(0)))
for k,q in T.items():
    q=rs(np.array(q),40);tr={16:q};sc={16:float(mc(EE[16],q.T[::-1],order=1).mean())}
    for f in(17,):tr[f],sc[f]=carry(f,q,0)
    for f in range(15,4,-1):tr[f],sc[f]=carry(f,tr[f+1],f==11 or f==12)
    b=tr[5]
    for f in range(6,17):b,_=carry(f,b,f in(12,13))
    O[k]=tr;print(k,"there and back %.1f px"%nd(b,tr[16]),"strength",{f:round(sc[f],2) for f in sorted(sc)})
    for f in(5,8,11):print("    frame",f,"distance to known lashes",{n:round(float(nd(tr[f],rs(np.array(p),80))),1) for n,p in C3[str(42608+f)].items() if n in("66","67","68","71","72")})
json.dump({k:{str(f):np.round(q,2).tolist() for f,q in t.items()} for k,t in O.items()},open("detect/triback.json","w"))
z=2;x0=480;R=[];CC={"A":(120,230,120),"B":(80,220,255),"C":(255,190,90),"D":(200,140,255)}
for f in(5,8,11,12,13,16):
    y0=470 if f<12 else 420 if f==12 else 390
    u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),8)[y0:y0+270,x0:x0+307],None,fx=z,fy=z,interpolation=2);e=u.copy()
    if f<12:
        for n in("66","68","71","72"):p=((np.array(C3[str(42608+f)][n])-[x0,y0]+.5)*z).astype(np.int32);cv2.polylines(e,[p],0,(255,255,255),1,16);cv2.putText(e,n,tuple(int(v) for v in p[0]),0,.5,(255,255,255),1,16)
    for k,t in O.items():cv2.polylines(e,[((t[f]-[x0,y0]+.5)*z).astype(np.int32)],0,CC[k],2,16)
    cv2.putText(u,"frame %d"%f,(6,22),0,.7,(80,255,255),2);R.append(np.hstack([u,e]))
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[i:i+2]) for i in(0,2,4)]))
