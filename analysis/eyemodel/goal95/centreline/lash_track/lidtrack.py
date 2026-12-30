# track the lid skin itself (above the lashes), step by step 42943-42973, then check there-and-back and direct vs chained
from export2 import *
a0,b0=42946,42973
def im(f):
    g=full_raw(2,f).astype(np.float32);g=np.log(np.clip(g,5,170));return g-cv2.GaussianBlur(g,(0,0),12)
I={f:im(f) for f in range(a0,b0+1)}
# skin points at 42966: a band 15-150 px above the lash/skin boundary (rough line P), nasal limit 770
from scipy.interpolate import interp1d
Px=np.array([405,450,500,540,580,620,670,720,760]);Py=np.array([335,345,375,400,425,455,490,525,555]);pf=interp1d(Px,Py)
pts=np.array([(x,pf(x)-d) for x in range(410,745,22) for d in (25,45,65,85,105,130)],float)
def step(f,g,p,A0=None,half=26,rad=70):
    """match patches of frame f at p into g; robust affine; refine"""
    q=[];w=[]
    pred=p if A0 is None else p@A0[:,:2].T+A0[:,2]
    J=cv2.copyMakeBorder(I[g],120,120,120,120,cv2.BORDER_REPLICATE)
    for s,t in zip(p,pred):
        T=cv2.getRectSubPix(I[f],(2*half+1,)*2,(float(s[0]),float(s[1])));x,y=np.round(t).astype(int);r=rad if A0 is None else 10
        x0,y0=x-half-r+120,y-half-r+120
        if x0<0 or y0<0:q.append(t);w.append(0);continue
        W=J[y0:y0+2*(half+r)+1,x0:x0+2*(half+r)+1]
        if W.shape!=(2*(half+r)+1,)*2 or T.std()<.02:q.append(t);w.append(0);continue
        c=cv2.matchTemplate(W,T,cv2.TM_CCOEFF_NORMED);_,v,_,(mx,my)=cv2.minMaxLoc(c);dx=dy=0
        if 0<mx<c.shape[1]-1 and 0<my<c.shape[0]-1:
            u=c[my,mx-1:mx+2];z=c[my-1:my+2,mx];dx=(u[0]-u[2])/(2*(u[0]-2*u[1]+u[2])-1e-9);dy=(z[0]-z[2])/(2*(z[0]-2*z[1]+z[2])-1e-9)
        q.append((x+mx-r+dx,y+my-r+dy));w.append(v)
    q=np.array(q,float);w=np.array(w);k=w>.45
    if k.sum()<8:return None,0,0
    M,inl=cv2.estimateAffine2D(p[k].astype(np.float32),q[k].astype(np.float32),ransacReprojThreshold=2.5,maxIters=5000,confidence=.999)
    return M,(0 if inl is None else inl.sum()/len(p)),float(np.median(w[k]))
def both(f,g,p):
    M,n,v=step(f,g,p)
    if M is None:return None,0,0
    M2,n2,v2=step(f,g,p,M);return (M2,n2,v2) if n2>=n else (M,n,v)
ap=lambda M,p:p@M[:,:2].T+M[:,2]
C={42966:pts};ref=42966;log={}
for d in(-1,1):
    f=ref
    while a0<=f+d<=b0:
        g=f+d;p=C[f];M,n,v=both(f,g,p)
        if M is None or n<.25:print("lost at",f,"->",g,"inliers %.2f"%n);break
        q=ap(M,p);B,_,_=both(g,f,q);fb=np.median(np.linalg.norm(ap(B,q)-p,axis=1)) if B is not None else np.nan
        C[g]=q;log[g]=(round(float(n),2),round(v,2),round(float(fb),2),round(float(np.linalg.norm(np.median(q-p,0))),1));f=g
for g in sorted(log):print(g,"inliers %.2f match %.2f there-and-back %.2f px moved %.1f px"%log[g])
for g in (42952,42955,42958,42961,42972):
    if g in C:
        A=cv2.estimateAffine2D(pts.astype(np.float32),C[g].astype(np.float32))[0];M,n,v=step(ref,g,pts,A)
        print("direct",ref,"->",g,"inliers %.2f match %.2f"%(n,v),"differs from chain by %.1f px"%np.median(np.linalg.norm(ap(M,pts)-C[g],axis=1)) if M is not None else "no direct match")
pickle.dump(C,open("lidskin.pkl","wb"))
R=[]
for g in (42950,42954,42957,42958,42959,42961,42966,42972):
    u=np.clip(full_raw(2,g),0,195).astype(np.float32)/195*255;z=cv2.cvtColor(u.astype(np.uint8),cv2.COLOR_GRAY2BGR)
    if g in C:
        for i,p in enumerate(C[g]):
            if i%6 in(0,3):cv2.circle(z,tuple(int(v) for v in p),3,[(60,216,255),0,0,(94,224,94)][i%6],-1,16)
    cv2.putText(z,str(g),(320,290),0,.8,(255,255,255),2);R.append(z[260:760,310:790])
cv2.imwrite("lidskin.png",np.vstack([np.hstack(R[:4]),np.hstack(R[4:])]))
