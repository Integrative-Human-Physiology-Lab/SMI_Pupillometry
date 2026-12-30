"""Position AND pose of the lash-carrying lid strip, measured in 3D from real photos (Valentin 2026-12-30: "a lid model that has position and pose"; start from the SHUT lid: Valentin, and Bermano 2015).
Multiface person 5372021, several calibrated cameras. Skin points on the strip above the lashes are found on the shut lid, matched between cameras (3D), then followed frame to frame in every camera and rebuilt in 3D; head movement removed; one solid piece fitted (rotation + position) per frame. Leftover = how solid it really is.
python -I tracker/lid_pose3d.py <MULTIFACE_blink folder> <picture folder>"""
import sys,glob,os,cv2,numpy as np
from scipy.spatial.transform import Rotation as Ro
M,OUT=sys.argv[1:3];CAM="400028 400004 400017 400018 400037".split();REF,LAST=31,60
L=[l.split() for l in open(glob.glob(M+"/photos_5372021/**/KRT",recursive=True)[0])];C={};i=0
while i<len(L):
    if len(L[i])==1:r=[list(map(float,x)) for x in L[i+1:i+8] if x];C[L[i][0]]=(np.array(r[:3]),np.array(r[-3:]));i+=8
    else:i+=1
O=sorted(glob.glob(M+"/data/5372021*/**/*.obj",recursive=True));PM={c:C[c][0]@C[c][1] for c in CAM}
mesh=lambda f:np.array([list(map(float,l.split()[1:4])) for l in open(O[f-1]) if l.startswith("v ")])
_g={}
def im(c,f):
    if (c,f) not in _g:
        n=os.path.basename(O[f-1])[:-4];a=cv2.imread(glob.glob(M+f"/photos_5372021/**/{c}/{n}.png",recursive=True)[0]);g=a[...,1].astype(np.float32);b=cv2.GaussianBlur(g,(0,0),12);s=np.sqrt(cv2.GaussianBlur((g-b)**2,(0,0),12))+2;_g[c,f]=np.clip(128+45*(g-b)/s,0,255).astype(np.uint8)
    return _g[c,f]
def pj(c,X):q=np.c_[X,np.ones(len(X))]@PM[c].T;return q[:,:2]/q[:,2:]
def tri(U):   # U: cam -> n x 2 (nan = unseen); robust: drop the worst camera while its miss > 1 px
    n=len(next(iter(U.values())));X=np.full((n,3),np.nan);E=np.full(n,np.nan);N=np.zeros(n,int)
    for k in range(n):
        cs=[c for c in U if np.isfinite(U[c][k]).all()]
        while len(cs)>=3:
            A=np.concatenate([np.stack([U[c][k,0]*PM[c][2]-PM[c][0],U[c][k,1]*PM[c][2]-PM[c][1]]) for c in cs]);x=np.linalg.svd(A)[2][-1];x=x[:3]/x[3];e=np.array([np.hypot(*(pj(c,x[None])[0]-U[c][k])) for c in cs])
            if e.max()<1.:X[k],E[k],N[k]=x,e.mean(),len(cs);break
            cs.pop(int(e.argmax()))
    return X,E,N
def kabsch(A,B):a,b=A.mean(0),B.mean(0);u,_,v=np.linalg.svd((A-a).T@(B-b));d=np.sign(np.linalg.det(v.T@u.T));R=v.T@np.diag([1,1,d])@u.T;return R,b-R@a
def solid(A,B,tol=.35,it=400,seed=0):
    k=np.where(np.isfinite(A).all(1)&np.isfinite(B).all(1))[0]
    if len(k)<8:return None
    g=np.random.default_rng(seed);best=k[:0]
    for _ in range(it):
        s=g.choice(k,4,False);R,t=kabsch(A[s],B[s]);q=k[np.linalg.norm(A[k]@R.T+t-B[k],axis=1)<tol]
        if len(q)>len(best):best=q
    if len(best)<6:return None
    for _ in range(3):R,t=kabsch(A[best],B[best]);r=np.linalg.norm(A[k]@R.T+t-B[k],axis=1);best=k[r<tol]
    return R,t,len(best),len(k),np.sqrt((r[r<tol]**2).mean()),best
LK=dict(winSize=(17,17),maxLevel=2,criteria=(3,40,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
def flow(a,b,p,g):
    ok=np.isfinite(p).all(1)&np.isfinite(g).all(1);o=np.full_like(p,np.nan)
    if not ok.any():return o
    P=p[ok].astype(np.float32)[:,None];q,s,_=cv2.calcOpticalFlowPyrLK(a,b,P,g[ok].astype(np.float32)[:,None].copy(),**LK);r,s2,_=cv2.calcOpticalFlowPyrLK(b,a,q,P.copy(),**LK);good=(s[:,0]==1)&(s2[:,0]==1)&(np.linalg.norm(r-P,axis=2)[:,0]<.7);q=q[:,0].astype(float);q[~good]=np.nan;o[ok]=q;return o
UPB=[2342,2341,2340,2339,2353,2319,2352,2351,2318,2334,2336];UPA=[6372,6371,6370,6369,6406,6405,6404,6403,6402,6401,6400,6399]
V0=mesh(REF);c0=CAM[0];ctr=pj(c0,V0[UPB].mean(0)[None])[0].astype(int);org=ctr-[100,120]
EDGE=np.array([[0,253],[50,257],[100,258],[150,258],[200,255],[240,243],[280,225],[330,195]])/1.9+org      # shut lid edge in camera 28, read from the picture
def band(lo,hi,step=3):
    x=np.arange(EDGE[0,0]+4,EDGE[-1,0]-2,step);y=np.interp(x,EDGE[:,0],EDGE[:,1]);return np.array([(a,b-d) for a,b in zip(x,y) for d in np.arange(lo,hi,step)])
if __name__=="__main__":
    a=cv2.cvtColor(im(c0,REF),8);cv2.polylines(a,[np.int32(EDGE)],False,(0,140,255),1);P=np.r_[band(5,26),band(32,60,4)];Z=np.r_[np.zeros(len(band(5,26)),int),np.ones(len(band(32,60,4)),int)]
    # shut lid: depth along the ray of camera 28 by matching patches in the others
    K,Rt=C[c0];o3=-Rt[:,:3].T@Rt[:,3];D=(np.c_[P,np.ones(len(P))]@np.linalg.inv(K).T)@Rt[:,:3];D/=np.linalg.norm(D,axis=1)[:,None];z0=np.linalg.norm(V0[UPB].mean(0)-o3);h=9;G={c:im(c,REF) for c in CAM};zz=np.arange(-14,14.1,.2);SC=np.zeros((len(P),len(zz)))
    for k in range(len(P)):
        T=cv2.getRectSubPix(G[c0],(2*h+1,)*2,tuple(map(float,P[k]))).astype(np.float32);T=(T-T.mean())/(T.std()+1e-6)
        for j,z in enumerate(zz):
            s=[]
            for c in CAM[1:]:u=pj(c,(o3+D[k]*(z0+z))[None])[0];W=cv2.getRectSubPix(G[c],(2*h+1,)*2,tuple(map(float,u))).astype(np.float32);s.append((T*(W-W.mean())/(W.std()+1e-6)).mean())
            SC[k,j]=np.mean(sorted(s)[1:])
    b=SC.argmax(1);X0=o3+D*(z0+zz[b])[:,None];ok=SC.max(1)>.55;U={c0:np.where(ok[:,None],P,np.nan)}
    for c in CAM[1:]:U[c]=flow(G[c0],G[c],U[c0],pj(c,X0))
    X,E,N=tri(U);kp=np.isfinite(X).all(1);print("shut lid: %d strip + %d upper points in 3D of %d; camera agreement %.2f px"%(kp[Z==0].sum(),kp[Z==1].sum(),len(P),np.nanmean(E)))
    for p,g in zip(P[kp],Z[kp]):cv2.circle(a,tuple(int(v) for v in p),1,((255,220,0),(80,255,80))[g],-1)
    cv2.imwrite(OUT+"/pose_ref.png",cv2.resize(a[org[1]:org[1]+240,org[0]:org[0]+230],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
    P,Z,X={0:P[kp]}[0],Z[kp],X[kp];U={c:pj(c,X) if c!=c0 else P for c in CAM}
    # head axes: across (toward temple), up, forward; face mesh far from the eyes and mouth gives the head movement
    e,ea=V0[UPB].mean(0),V0[UPA].mean(0);ax=(e-ea)/np.linalg.norm(e-ea);f=-C["400064"][1][:,:3].T@C["400064"][1][:,3]-(e+ea)/2;f-=f@ax*ax;f/=np.linalg.norm(f);up=np.cross(f,ax);AX=np.stack([ax,up,f])
    if (-C["400037"][1][:,:3].T@C["400037"][1][:,3]-e)@up<0:AX[1]*=-1
    q=(V0-(e+ea)/2)@AX.T;hd=(np.linalg.norm(V0-e,axis=1)>28)&(np.linalg.norm(V0-ea,axis=1)>28)&(q[:,1]>-45)&(q[:,1]<60)&(np.abs(q[:,0])<65)&(q[:,2]>-50);cen=X[Z==0].mean(0);X1=X.copy();rows=[];S3={REF:X}
    vel=np.zeros_like(X);prev=X
    for fr in range(REF+1,LAST+1):
        Un={};gs=np.where(np.isfinite(prev),prev+vel,np.nan)
        for c in CAM:Un[c]=flow(im(c,fr-1),im(c,fr),U[c],pj(c,gs))
        Y,E,N=tri(Un);V=mesh(fr);Rh,th=kabsch(V[hd],V0[hd]);Yh=Y@Rh.T+th;r=[solid(np.where((Z==z)[:,None],X,np.nan),Yh) for z in(0,1)];S3[fr]=Yh;row=[fr]
        for w in r:
            if w is None:row+=[np.nan]*9;continue
            R,t,ni,nk,rms,_=w;rv=Ro.from_matrix(AX@R@AX.T).as_rotvec(degrees=True);d=AX@(R@cen+t-cen);row+=[*rv,*d,ni,nk,rms]
        rows.append(row);print("frame %d | STRIP turn (nod, yaw, roll) %5.1f %5.1f %5.1f deg | moved (temple, up, fwd) %5.1f %5.1f %5.1f mm | solid %s of %s, leftover %.2f mm | skin above: nod %.1f, solid %s of %s"%(fr,*row[1:7],row[7],row[8],row[9],row[10],row[16],row[17]))
        if r[0] is None:print("strip lost");break
        # next guess: solid piece fills in lost strip points; only seen points are ever used for the fit
        R,t=r[0][:2];F=np.where((Z==0)[:,None],X@R.T+t,Yh);F=(F-th)@Rh;full=np.where(np.isfinite(Y),Y,np.where((Z==0)[:,None],F,np.nan));vel=np.nan_to_num(full-prev);prev=full
        U={c:np.where(np.isfinite(Y).all(1)[:,None],Un[c],np.nan) for c in CAM}
    np.savez(M+"/photos_5372021/lid_pose3d.npz",rows=np.array(rows),X=X,Z=Z,cen=cen,AX=AX,S3=np.array([S3[k] for k in sorted(S3)]),frames=sorted(S3))
