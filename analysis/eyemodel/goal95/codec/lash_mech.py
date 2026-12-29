# what the recorder really did to the lashes: per lash point and frame, from the exact decoder output
import numpy as np,pickle,cv2,os,sys
from scipy.ndimage import map_coordinates as mc
B="../centreline/mark5/";L=[int(x) for x in open("t/list.txt")];pos={f+49380:i for i,f in enumerate(L)};N=os.path.getsize("t/f2.nz")//(480*272)
mm=lambda n,t,s:np.memmap("t/f2."+n,t,"r",shape=(N,)+s)
rec=mm("rec",np.uint8,(1088,1920));pre=mm("pre",np.uint8,(1088,1920));prd=mm("pred",np.uint8,(1088,1920));lev=mm("lev",np.int16,(272,480,16));mv=mm("mv",np.int16,(272,480,2));mbt=mm("mbt",np.uint8,(68,120));qp=mm("qp",np.uint8,(68,120));bits=mm("bits",np.uint16,(68,120));print("frames available",N,"of",len(L))
# frame numbering check against the pictures used so far
O=pickle.load(open(B+"detect/strand_all.pkl","rb"))["OUT"];good=[int(f) for f,o in O.items() if o["corr"]>=.7 and pos.get(int(f),N)<N];r=[]
for f in good[:4]+good[-3:]:
    I=[cv2.imread(B+p+f"{f}.png",0) for p in("f/","fresh/","fresh2/")];I=[a for a in I if a is not None]
    if I:
        a=I[0].astype(float)
        for d in(-1,0,1):
            if pos.get(f+d,N)<N:b=rec[pos[f+d]][:a.shape[0],900:900+a.shape[1]].astype(float);r.append((f,d,round(float(np.corrcoef(a.ravel(),b[:a.shape[0]].ravel())[0,1]),5),round(float(np.abs(a-b).mean()),2)))
print("numbering (frame, shift, r, mean difference):",r)
S=pickle.load(open(B+"detect/strand_em.pkl","rb"));X=[np.asarray(x,float) for x in S["clip"]["X"]];F=[int(f) for f in pickle.load(open(B+"detect/strand_all.pkl","rb"))["G0"]["F"]]
Q=np.arange(-6,6.01,.5);rng=np.random.default_rng(0)
def prof(A,x,n):P=x[:,None]+Q[None,:,None]*n[:,None];return mc(A,[P[...,1],P[...,0]+900],order=1)
dark=lambda p:p[:,(np.abs(Q)>=4)].mean(1)-p[:,np.abs(Q)<=1].mean(1)
R=[]
for li,x in enumerate(X):
    x=np.asarray(x,float)
    for t in range(1,len(F)):
        i=pos[F[t]];a=x[t][::3];b=x[t-1][::3];T=np.gradient(a,axis=0);T/=np.hypot(*T.T)[:,None]+1e-9;n=np.c_[-T[:,1],T[:,0]];v=((a-b)*n).sum(1)
        bx=np.clip(((a[:,0]+900)//4).astype(int),0,479);by=np.clip((a[:,1]//4).astype(int),0,271);m=mv[i][by,bx]/4.;ty=mbt[i][by//4,bx//4];cv=-(m*n).sum(1);cv0=-(mv[i][by,np.clip(bx+rng.integers(-60,60,len(bx)),225,420)]/4.*n).sum(1)
        res=pre[i].astype(np.float32)-prd[i].astype(np.float32);pr=prof(prd[i].astype(np.float32),a,n);pp=prof(pre[i].astype(np.float32),a,n);pc=prof(rec[i].astype(np.float32),a,n);rs=prof(res,a,n)
        nzb=(lev[i][by,bx]!=0).sum(1)
        for k in range(len(a)):R.append((li,t,k,v[k],cv[k],cv0[k],ty[k],nzb[k],dark(pr)[k] if 0 else pr[k,np.abs(Q)>=4].mean()-pr[k,np.abs(Q)<=1].mean(),pp[k,np.abs(Q)>=4].mean()-pp[k,np.abs(Q)<=1].mean(),pc[k,np.abs(Q)>=4].mean()-pc[k,np.abs(Q)<=1].mean(),rs[k,(Q>=1)&(Q<=3)].mean(),rs[k,(Q<=-1)&(Q>=-3)].mean(),qp[i][by[k]//4,bx[k]//4],m[k,0],m[k,1],F[t]))
R=np.array(R,float);np.save("t/lash_mech.npy",R);li,t,k,v,cv,cv0,ty,nzb,dp,dq,dr,ra,rb,q,mx,my,fr=R.T
print("points",len(R),"| step size (QP) median",np.median(q),"| block kinds: skipped whole %.2f, copied %.2f, from full-frame style %.2f"%((ty==20).mean(),((ty>=10)&(ty<20)).mean(),(ty<10).mean()))
inter=(ty>=10);print("block under the lash stores nothing new: %.2f | mean stored numbers %.1f of 16"%((nzb==0).mean(),nzb.mean()))
for lo,hi in((0,.25),(.25,.75),(.75,1.5),(1.5,3),(3,9)):
    s=inter&(np.abs(v)>=lo)&(np.abs(v)<hi);print("  lash moved %.2f-%.2f px: n %d, nothing stored %.2f, copy follows the lash within .5 px %.2f (copy of a block elsewhere %.2f), copy error median %.2f px, copy error if copied in place %.2f"%(lo,hi,s.sum(),(nzb[s]==0).mean(),(np.abs(cv-v)[s]<.5).mean(),(np.abs(cv0-v)[s]<.5).mean(),np.median(np.abs(cv-v)[s]),np.median(np.abs(v[s]))))
vis=dr>1
for lo,hi in((1,3),(3,6),(6,10),(10,40)):
    s=(dr>=lo)&(dr<hi)&inter;print("  lash %d-%d grey: n %d, darkness already in the copy %.2f, after stored numbers %.2f, after smoothing 1.00; nothing stored %.2f"%(lo,hi,s.sum(),dp[s].sum()/dr[s].sum(),dq[s].sum()/dr[s].sum(),(nzb[s]==0).mean()))
# one lash cut into blocks that move differently
j=[]
for a in np.unique(li):
    for b in np.unique(t):
        s=np.where((li==a)&(t==b)&inter)[0]
        if len(s)>3:j.append(np.hypot(np.diff(mx[s]),np.diff(my[s])))
j=np.concatenate(j);print("neighbouring points of one lash (~3-5 px apart): copied from places that differ by >= .5 px %.2f, >= 2 px %.2f"%((j>=.5).mean(),(j>=2).mean()))
# his clue: ahead gets darker, behind lighter
s=inter&(np.abs(v)>.3)&(nzb>0);d=np.where(v>0,rb-ra,ra-rb);print("stored change, behind minus ahead (grey): %.2f; right sign at %.2f of points (n %d)"%(d[s].mean(),(d[s]>0).mean(),s.sum()))
W=[];W0=[]
for a in np.unique(li):
    for b in np.unique(t):
        g=s&(li==a)&(t==b)
        if g.sum()>=6:W.append(d[g].mean());o=np.where((li==a)&(t==(b+5)%18+1)&inter)[0];sg=np.sign(v[g].mean());W0.append(np.mean((rb-ra)[o])*sg if len(o)>5 else np.nan)
W=np.array(W);W0=np.array(W0);print("whole lash in one frame: right sign %.2f (n %d); control, same movement sign with another frame's stored change %.2f"%((W>0).mean(),len(W),np.nanmean(W0[~np.isnan(W0)]>0)))
