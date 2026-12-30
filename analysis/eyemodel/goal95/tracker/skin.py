"""SKIN tracker for the lid (from centreline/lash_track/lidtrack.py, 2026-12-26): patches of lid skin above the lashes, followed frame to frame, robust common movement (affine), checked there-and-back; re-anchored on the open reference frame when the direct match agrees. run.py tracker/skin.py [clip ...]"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lid3d import *
import cv2,pickle
RD=lambda f:cv2.imread(os.environ["LASH_DATA"]+"/centreline/mark5/f/%d.png"%f,0)[:1080,:787];_I={}
def im(f):
    if f not in _I:g=np.log(np.clip(RD(f).astype(np.float32),5,170));_I[f]=g-cv2.GaussianBlur(g,(0,0),12)
    return _I[f]
ap2=lambda M,p:p@M[:,:2].T+M[:,2]
def step(f,g,p,A0=None,half=26,rad=90):
    pred=p if A0 is None else ap2(A0,p);J=cv2.copyMakeBorder(im(g),150,150,150,150,cv2.BORDER_REPLICATE);q=[];w=[];r=rad if A0 is None else 10
    for s,t in zip(p,pred):
        q.append(t);w.append(0)
        if not(half<s[0]<787-half and half<s[1]<1080-half):continue
        T=cv2.getRectSubPix(im(f),(2*half+1,)*2,(float(s[0]),float(s[1])));x,y=np.round(t).astype(int);x0,y0=x-half-r+150,y-half-r+150;n=2*(half+r)+1
        if x0<0 or y0<0 or T.std()<.02:continue
        W=J[y0:y0+n,x0:x0+n]
        if W.shape!=(n,n):continue
        c=cv2.matchTemplate(W,T,cv2.TM_CCOEFF_NORMED);_,v,_,(mx,my)=cv2.minMaxLoc(c);dx=dy=0
        if 0<mx<c.shape[1]-1 and 0<my<c.shape[0]-1:u=c[my,mx-1:mx+2];z=c[my-1:my+2,mx];dx=(u[0]-u[2])/(2*(u[0]-2*u[1]+u[2])-1e-9);dy=(z[0]-z[2])/(2*(z[0]-2*z[1]+z[2])-1e-9)
        q[-1]=(x+mx-r+dx,y+my-r+dy);w[-1]=v
    q=np.array(q,float);w=np.array(w);k=w>.45
    if k.sum()<8:return None,0.,0.
    cv2.setRNGSeed(1);M,inl=cv2.estimateAffine2D(p[k].astype(np.float32),q[k].astype(np.float32),ransacReprojThreshold=2.5,maxIters=5000,confidence=.999)
    return (None,0.,0.) if M is None else (M,float(inl.sum()/len(p)),float(np.median(w[k])))
def both(f,g,p):
    M,n,v=step(f,g,p)
    if M is None:return M,n,v
    M2,n2,v2=step(f,g,p,M);return (M2,n2,v2) if n2>=n else (M,n,v)
def grid(fr):return np.array([(x,topx(fr,np.array([x]))[0]-d) for x in range(30,760,24) for d in (30,50,70,95,120,150)],float)
C3=lambda A,B:np.c_[A[:,:2]@B[:,:2],A[:,:2]@B[:,2]+A[:,2]]
def follow(F,r=11,lo=.2):
    P=grid(F[r]);I0=np.array([[1,0,0],[0,1,0.]]);A={r:I0};L={r:(1.,0.,"ref")}
    for d in(-1,1):
        i=r
        while 0<=i+d<len(F):
            j=i+d;p=ap2(A[i],P);M,n,v=both(F[i],F[j],p);how="step"
            G=C3(M,A[i]) if M is not None else A[i];D,nd,_=step(F[r],F[j],P,G)           # direct from the reference, near the chained place
            if D is not None and nd>=.35 and np.median(np.linalg.norm(ap2(D,P)-ap2(G,P),axis=1))<8:G=D;how="direct";n=max(n,nd)
            q=ap2(G,P)
            if M is None or n<lo:how="LOST";fb=np.nan;G=A[i]
            else:B,_,_=both(F[j],F[i],q);fb=np.median(np.linalg.norm(ap2(B,q)-p,axis=1)) if B is not None else np.nan
            A[j]=G;L[j]=(n,fb,how);i=j
    return P,A,L
def carry(fr,A):x=np.arange(-300,1100.,2);q=ap2(A,np.c_[x,topx(fr,np.clip(x,-300,786))+np.maximum(x-786,0)*np.polyfit(np.arange(727,787),topx(fr,np.arange(727,787)),1)[0]]);o=q[:,0].argsort();return np.interp(np.arange(787),q[o,0],q[o,1])
if __name__=="__main__":
    it=[int(a)-1 for a in sys.argv[1:]] or list(rt.FF);O={}
    for c in it:
        F=rt.FF[c];P,A,L=follow(F);T=[carry(F[11],A[i]) for i in range(len(F))];O[c]=(P,A,L,T);X=[100,390,700]
        if len(it)==1:
            for i in range(len(F)):print("%2d %-6s sure %.2f there-and-back %.1f px | skin line %s | line now %s"%(i+1,L[i][2],L[i][0],L[i][1],T[i][X].round().astype(int),S.K.TOP[F[i]][X].round().astype(int)))
        else:print("clip",c+1,"direct",sum(L[i][2]=="direct" for i in L),"step",sum(L[i][2]=="step" for i in L),"LOST",[i+1 for i in sorted(L) if L[i][2]=="LOST"],"there-and-back median %.1f worst %.1f px"%(np.nanmedian([L[i][1] for i in L]),np.nanmax([L[i][1] for i in L])),flush=True)
    pickle.dump(O,open(os.environ["LASH_DATA"]+"/tracker/skin_%s.pkl"%("all" if len(it)>1 else it[0]+1),"wb"))
    if len(it)==1:
        R=[]
        for i in (0,11,20,21,22,23,24,25,26,27,29,39):
            b=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(RD(F[i])),8);cv2.polylines(b,[np.c_[np.arange(787),S.K.TOP[F[i]][:787]].astype(int)],False,(0,140,255),2);cv2.polylines(b,[np.c_[np.arange(787),T[i]].astype(int)],False,(80,255,80),2)
            for p in ap2(A[i],P)[::3]:cv2.circle(b,tuple(int(v) for v in p),3,(255,220,0),-1)
            cv2.putText(b,"%d %s"%(i+1,L[i][2]),(10,70),0,2,(255,255,255),4);R.append(cv2.resize(b[:950],None,fx=.62,fy=.62,interpolation=cv2.INTER_AREA))
        cv2.imwrite(os.environ["LASH_DATA"]+"/tracker/skin.png",np.vstack([np.hstack(R[k:k+4]) for k in (0,4,8)]))
