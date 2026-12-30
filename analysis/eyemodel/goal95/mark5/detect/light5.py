# 2 unknowns: light direction. For each direction, every stripe gives one 3D lash (quadratic, 9 numbers, lid frame) whose shadow must follow that stripe in ALL frames (lid motion fixed from open3d). Then: does that lash land on real lashes in the camera pictures (never used in the fit)?
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from open3d import *
from scipy.ndimage import map_coordinates as mc
import time
O4=json.load(open("detect/stripes2.json"));J=json.load(open("detect/open3d.json"));RM={int(f):Ro.from_rotvec(m[:3]).as_matrix() for f,m in J["M"].items()};TR={int(f):np.array(m[3:]) for f,m in J["M"].items()}
FF=[8,9,10,11,13,14,15,16,17];u3=np.linspace(0,1,14);B3=np.array([(1-u3)**2,2*u3*(1-u3),u3**2]).T
def eye(q):X,_=lift(np.array(q)[::3],np.zeros(9));return X   # stripe points on the eye
SP={(k,f):eye(O4[k][str(f)]) for k in O4 for f in FF}
NET={f:cv2.GaussianBlur(np.maximum(cv2.imread(f"v/lashnet/{42608+f}.png",0),cv2.imread(f"v/ucs/{42608+f}.png",0)).astype(np.float32)/255,(0,0),2) for f in FF}
def Ld(az,el):a,e=np.radians([az,el]);return np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
def solve(k,Lp,fr,h0=3.):
    # rays from stripe points to the lamp, moved into the lid frame; the lash curve must pass through every ray, in order
    A_=[];D_=[]
    for f in fr:
        P=SP[k,f];d=Lp-P;d/=np.linalg.norm(d,axis=1)[:,None];A_.append((P-T-TR[f])@RM[f]+T);D_.append(d@RM[f])
    A_=np.array(A_);D_=np.array(D_);r=np.linspace(0,1,A_.shape[1]);b=np.array([(1-r)**2,2*r*(1-r),r**2]).T
    # linear least squares: lash point c(r_i) to ray i, each frame with its own offset/scale of r ignored (same ends) -> weak ridge to height h0
    tg=np.gradient(A_,axis=1);n_=np.cross(D_,tg);n_/=np.linalg.norm(n_,axis=2)[...,None];PjT=n_[...,:,None]*n_[...,None,:];M=np.zeros((9,9));y=np.zeros(9)
    N=A_.mean(0)-T;N/=np.linalg.norm(N,axis=1)[:,None];G=A_.mean(0)+N*h0
    for i in range(len(r)):
        W_=PjT[:,i].sum(0);w=np.einsum("fab,fb->a",PjT[:,i],A_[:,i]);Bk=np.kron(b[i],np.eye(3));M+=Bk.T@(W_+.003*np.eye(3))@Bk;y+=Bk.T@(w+.003*G[i])
    C=np.linalg.solve(M,y).reshape(3,3);c=b@C;res=np.sqrt((np.einsum("fiab,fib->fia",PjT,c[None]-A_)**2).sum(2)).mean();return C,res
def view(C,f):X=(B3@C-T)@RM[f].T+T+TR[f];return proj(X),np.linalg.norm(X-T,axis=1)-12
def netscore(C,fr):
    v=[]
    for f in fr:
        p,h=view(C,f);v.append(mc(NET[f],p.T[::-1],order=1,mode="constant").mean()*((h>.2)&(h<11)).mean())
    return np.mean(v)
AZ=list(range(-84,85,4));EL=list(range(-60,77,4))
def scan(fr,order=None,flip=False):
    a=np.full((len(AZ),len(EL),2),np.nan)
    for i,z in enumerate(AZ):
        for j,e in enumerate(EL):
            Lp=T+70*Ld(z,e);r=[solve(k,Lp,fr) for k in O4];a[i,j]=np.mean([x[1] for x in r]),np.mean([netscore(x[0],fr) for x in r])
    return a
if __name__=="__main__":
    base=dict(SP);ks=list(O4);res={}
    for lab,sh in(("real",0),("stripes mismatched by one",1),("mismatched the other way",-1)):
        SP.clear();SP.update(base)
        if sh:
            for i,k in enumerate(ks):
                for f in(13,14,15,16,17):SP[k,f]=base[ks[(i+sh)%4],f]
        a=scan(FF);E_=a[...,0];N_=a[...,1];i=np.argsort(-N_.ravel())[:6];print(lab,"misfit min %.3f median %.3f"%(E_.min(),np.median(E_)),"| lashes hit best",[(AZ[x//len(EL)],EL[x%len(EL)],round(float(N_.ravel()[x]),2),round(float(E_.ravel()[x]),3)) for x in i],"| near far temporal net",[round(float(np.mean([netscore(solve(k,np.array(S_),FF)[0],FF) for k in O4])),2) for S_ in([-23.566,.622,-27.048],[-63.91,1.69,-63.15],[23.335,-2.377,-23.398])],flush=True)
    SP.clear();SP.update(base)
    # lid motion check on the left side: does the frame-11 lash network, moved with the lid (3 mm off the eye), land on the lash network of 13..17?
    yy,xx=np.mgrid[440:520:6,290:420:6];q=np.c_[xx.ravel(),yy.ravel()].astype(float);w=mc(NET[11],q.T[::-1],order=1);q=q[w>.35]
    for h_ in(1.,3.,5.):
        X_,_=lift(q,np.full(len(q),h_));print("left side, height",h_,{f:round(float(np.corrcoef(mc(NET[11],q.T[::-1],order=1),mc(NET[f],proj((X_-T)@RM[f].T+T+TR[f]).T[::-1],order=1,mode="constant"))[0,1]),2) for f in(10,13,16)},"mean network",{f:round(float(mc(NET[f],proj((X_-T)@RM[f].T+T+TR[f]).T[::-1],order=1,mode="constant").mean()),2) for f in(10,13,16)},"moved px",(proj((X_-T)@RM[16].T+T+TR[16])-q).mean(0).round().tolist())
