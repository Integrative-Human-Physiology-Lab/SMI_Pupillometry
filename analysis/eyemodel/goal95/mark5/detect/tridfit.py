# snap the carried trident onto the hairs, frames 28-41: one shared affine for all three (they move as one) + small bend per lash; darkness from a ridge filter. Starts at several shifts, all optima printed.
import json,numpy as np,cv2
from scipy.optimize import least_squares as LS
o=json.load(open("_test/trid.json"));I=np.load("../phone_map/full.npz")["42609"]
def rs(q,n=25):
    q=np.array(q,float);s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.linspace(0,s[-1],n);return np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])]
def ridge(n):
    g=np.log(np.minimum(I[n-1],190).astype(np.float32)+8);R=0
    for sg in(2,3,4):
        b=cv2.GaussianBlur(g,(0,0),sg);xx=cv2.Sobel(b,5,2,0,ksize=3);yy=cv2.Sobel(b,5,0,2,ksize=3);xy=cv2.Sobel(b,5,1,1,ksize=3);R=np.maximum(R,sg*sg*((xx+yy)/2+np.sqrt(((xx-yy)/2)**2+xy**2)))
    return np.clip(R/.25,0,1.5).astype(np.float32)
at=lambda R,p:cv2.remap(R,p[:,0][None].astype(np.float32),p[:,1][None].astype(np.float32),1)[0]
L0={q[0]:rs(q[3]) for q in o["42639"]["l"] if q[0] in(12,18,19)};K=[18,12,19];c=np.vstack(list(L0.values())).mean(0);u=np.linspace(-1,1,25)
def mv(z):
    A=np.eye(2)+np.reshape(z[2:6],(2,2))/10;out={}
    for i,k in enumerate(K):
        q=(L0[k]-c)@A.T+c+z[:2];t=np.gradient(q,axis=0);t/=np.hypot(*t.T)[:,None];out[k]=q+(z[6+i]*(1-u*u))[:,None]*np.c_[-t[:,1],t[:,0]]
    return out
def fit(R,z0,sm=(6,3,0)):
    z=np.array(z0,float)
    for s in sm:
        Q=R if not s else cv2.GaussianBlur(R,(0,0),s);z=LS(lambda z:np.concatenate([1.2-at(Q,q) for q in mv(z).values()]+[.6*z[2:6],.12*z[6:]]),z,diff_step=1e-2,x_scale=[5,5,.3,.3,.3,.3,3,3,3]).x
    return z,np.mean([at(R,q).mean() for q in mv(z).values()])
if __name__=="__main__":
    R=ridge(31);S=[]
    for d in range(-36,37,6):
        n=np.array([.78,-.62]);z,v=fit(R,[*(n*d),*[0]*7]);S.append((v,d,z))
    S.sort(key=lambda t:-t[0]);print("carried score %.2f"%np.mean([at(R,q).mean() for q in L0.values()]))
    for v,d,z in S[:7]:print("score %.2f start %+d shift %s bends %s"%(v,d,z[:2].round(1),z[6:].round(1)),{k:round(float(at(R,q).mean()),2) for k,q in mv(z).items()})
    U=[]
    for v,d,z in S:
        if all(np.hypot(*(mv(z)[12]-mv(w)[12]).T).mean()>4 for _,w in U):U.append((v,z))
    g=cv2.createCLAHE(3,(4,4)).apply(np.minimum(I[30],190)[500:840,1400:1690]);T=[]
    for v,z in [(None,None)]+U[:3]:
        a=cv2.cvtColor(cv2.resize(g,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC),8)
        if z is not None:
            for k,q in mv(z).items():p=((q-[1400,500])*3).astype(int);cv2.polylines(a,[p],False,{18:(120,255,120),12:(80,220,255),19:(255,160,120)}[k],2,cv2.LINE_AA);cv2.putText(a,str(k),tuple(int(t) for t in p[-1]),0,.8,(255,255,255),2)
        cv2.putText(a,"frame 31 "+("raw" if z is None else "%.2f"%v),(8,26),0,.8,(80,255,255),2);T.append(a)
    T+= [np.zeros_like(T[0])]*(4-len(T));cv2.imwrite("nets/chk.png",np.hstack(T));json.dump([[float(v),z.tolist()] for v,z in U],open("detect/tridfit31.json","w"))
