"""lid-skin motion frame to frame in every passage (method of lash_track/lidtrack.py, own code: that module imports excluded files), band polygon per frame, start frame, tiles for the tracer -> pass_skin.pkl, stack_KP<frame>.npz"""
import numpy as np,cv2,pickle,sys
from gc_common import OUT
import gc_pframes as PF
from gc_high import mask
PG=PF.PG; Z=np.load(OUT+"pass_frames.npz"); F={PG[n][0]+i:a.astype(np.float32) for n in PG for i,a in enumerate(Z[n])}
UP={"1818":(1823,[(170,250),(250,245),(300,262),(390,300),(470,318),(560,290),(590,300)],[(590,465),(500,455),(420,428),(340,398),(260,360),(170,325)]),
"56291":(56295,[(110,250),(200,275),(290,258),(330,312),(430,308),(470,352),(550,350),(590,375)],[(590,440),(540,470),(440,478),(370,450),(300,425),(230,365),(110,335)]),
"62399":(62403,[(80,250),(170,268),(245,275),(290,320),(390,298),(420,342),(520,372),(560,398)],[(560,440),(470,500),(400,495),(330,465),(270,420),(200,375),(80,340)]),
"56624":(56629,[(60,250),(150,272),(225,275),(270,318),(380,300),(400,345),(500,375),(540,398)],[(540,440),(460,510),(380,495),(310,465),(250,420),(180,375),(60,340)]),
"43398":(43404,[(110,255),(200,280),(300,260),(330,320),(430,308),(480,360),(560,362),(590,385)],[(590,450),(540,480),(430,482),(340,455),(290,415),(210,360),(110,320)]),
"43599":(43600,[(60,272),(150,297),(230,297),(290,342),(380,332),(400,372),(510,392),(540,408)],[(540,450),(460,510),(390,505),(310,470),(250,425),(180,390),(60,360)])}
ap=lambda A,p:np.asarray(p,float)@A[:,:2].T+A[:,2]
def lg(a): g=np.log(np.clip(a,5,170)); return (g-cv2.GaussianBlur(g,(0,0),12)).astype(np.float32)
L={f:lg(a) for f,a in F.items()}
def step(f,g,p,A0=None,half=26,rad=45):
    q=[];w=[]; pr=p if A0 is None else ap(A0,p); m=100; J=cv2.copyMakeBorder(L[g],m,m,m,m,cv2.BORDER_REPLICATE)
    for s,t in zip(p,pr):
        T=cv2.getRectSubPix(L[f],(2*half+1,)*2,(float(s[0]),float(s[1]))); x,y=np.round(t).astype(int); r=rad if A0 is None else 8; x0,y0=x-half-r+m,y-half-r+m; W=J[max(y0,0):y0+2*(half+r)+1,max(x0,0):x0+2*(half+r)+1]
        if x0<0 or y0<0 or W.shape!=(2*(half+r)+1,)*2 or T.std()<.02: q.append(t); w.append(0); continue
        c=cv2.matchTemplate(W,T,cv2.TM_CCOEFF_NORMED); _,v,_,(mx,my)=cv2.minMaxLoc(c); dx=dy=0
        if 0<mx<c.shape[1]-1 and 0<my<c.shape[0]-1: u=c[my,mx-1:mx+2]; z=c[my-1:my+2,mx]; dx=(u[0]-u[2])/(2*(u[0]-2*u[1]+u[2])-1e-9); dy=(z[0]-z[2])/(2*(z[0]-2*z[1]+z[2])-1e-9)
        q.append((x+mx-r+dx,y+my-r+dy)); w.append(v)
    q=np.array(q,float); w=np.array(w); k=w>.45
    if k.sum()<8: return None,0
    M,i=cv2.estimateAffine2D(p[k].astype(np.float32),q[k].astype(np.float32),ransacReprojThreshold=2.,maxIters=5000,confidence=.999); return M,(0 if i is None else float(i.sum()/len(p)))
def both(f,g,p):
    M,n=step(f,g,p)
    if M is None: return None,0
    M2,n2=step(f,g,p,M); return (M2,n2) if n2>=n else (M,n)
if __name__=="__main__":
    RES={}
    for n,(a,b) in PG.items():
        r0,up,lo=UP[n]; e=np.array(up,float); xs=np.arange(e[0,0]+5,min(e[-1,0],575),22); ys=np.interp(xs,e[:,0],e[:,1]); pts={r0:np.array([(x,y-d) for x,y in zip(xs,ys) for d in (30,50,70,90,115)])}; pol={r0:np.array(up+lo,float)}; S={}
        for d in (-1,1):
            f=r0
            while a<=f+d<=b:
                g=f+d; M,nf=both(f,g,pts[f]); q=ap(M,pts[f]); B,_=both(g,f,q); S[f,g]=M; S[g,f]=B; pts[g]=q; pol[g]=ap(M,pol[f]); print(n,f"{f}->{g} moved {np.linalg.norm(np.median(q-pts[f],0)):.1f} inliers {nf:.2f} back {np.median(np.linalg.norm(ap(B,q)-pts[f],axis=1)):.2f}"); f=g
        mid=(a+b)//2; sh={}
        for f in range(a,b+1):
            w=np.zeros(F[f].shape,np.uint8); cv2.fillPoly(w,[np.round(pol[f]).astype(np.int32)],1); m=mask(F[f])&(cv2.erode(w,np.ones((9,9)))>0); sh[f]=float(cv2.Laplacian(cv2.GaussianBlur(F[f],(0,0),1.2),cv2.CV_32F)[m].std())
        ref=max((f for f in sh if f!=mid),key=sh.get); print("  sharpness",{f:round(v,2) for f,v in sh.items()},"start",ref,"middle",mid); M,nf=both(mid-1,mid+1,pts[mid-1]); B,_=both(mid+1,mid-1,pts[mid+1]); S[mid-1,mid+1]=M; S[mid+1,mid-1]=B
        for f in {a,b,mid,ref}:
            w=np.zeros(F[f].shape,np.uint8); cv2.fillPoly(w,[np.round(pol[f]).astype(np.int32)],1); np.savez_compressed(OUT+f"stack_KP{f}.npz",mean=F[f][140:580],mask=(mask(F[f])&(w>0))[140:580])
        RES[n]=dict(S=S,pol=pol,pts=pts,ref=ref,mid=mid,a=a,b=b,sharp=sh)
    pickle.dump(RES,open(OUT+"pass_skin.pkl","wb")); print("tiles",sorted({f for r in RES.values() for f in (r["a"],r["b"],r["mid"],r["ref"])}))
