"""idea 188 (Valentin): time slices THROUGH a blink. arcs at fixed distances from the followed lash line, measured square to the line; one row per frame. position along the arc = length along the lash line from its crossing with x=60.
score: does a row still look like the row 1 frame before / like the rows of the same clip across the fast part? correlation of fine detail at the best small sideways shift (+-12 px); control: same rows against rows of the other arcs' mirrored order (mirrored left-right).
usage: blink_slices.py clip"""
import sys,json,numpy as np,cv2;from move import M,TOP
c=int(sys.argv[1]);F=[f for k,f in json.load(open(M+"frames.json")) if k==c];OFF=(15,35,60,85);COL=((90,190,255),(120,225,120),(255,180,90),(210,150,255));N=720;R={d:[] for d in OFF};PTS={}
for f in F:
    y=cv2.GaussianBlur(TOP[f][:787][None],(0,0),8)[0];x=np.arange(787.);s=np.r_[0,np.cumsum(np.hypot(1,np.diff(y)))];s-=np.interp(60,x,s);q=np.arange(N)-40.;px=np.interp(q,s,x,right=np.nan);py=np.interp(q,s,y,right=np.nan);t=np.gradient(y);tx=np.interp(px,x,1/np.hypot(1,t));ty=np.interp(px,x,t/np.hypot(1,t));I=cv2.imread(f"{M}f/{f}.png",0);I=np.log(np.minimum(I,190).astype(np.float32)+12);I=cv2.GaussianBlur(I,(0,0),1.2)-cv2.GaussianBlur(I,(0,0),14);PTS[f]={}
    for d in OFF:
        a,b=px-ty*d,py+tx*d;ok=np.isfinite(a)&(a>0)&(a<786)&(b<1066);v=np.mean([cv2.remap(I,np.nan_to_num(px-ty*(d+e)).astype(np.float32)[None],np.nan_to_num(py+tx*(d+e)).astype(np.float32)[None],1)[0] for e in(-2,0,2)],0);v[~ok]=np.nan;R[d].append(v);PTS[f][d]=np.c_[a,b][ok]
def co(a,b):
    o=[]
    for s in range(-12,13):
        u,v=(a[max(0,s):N+min(0,s)],b[max(0,-s):N-max(0,s)]);m=np.isfinite(u)&np.isfinite(v)
        o.append(np.corrcoef(u[m],v[m])[0,1] if m.sum()>250 else np.nan)
    return np.nanmax(o) if np.isfinite(o).any() else np.nan
z=np.array([TOP[f][:787].mean() for f in F]);J=np.abs(np.diff(z))
for d in OFF:
    A=np.array(R[d]);n=np.array([co(A[i],A[i+1]) for i in range(len(F)-1)]);k=np.array([co(A[i],A[i+1][::-1]) for i in range(len(F)-1)]);print("arc %3d px below the lash line: next frame agrees, calm (<20 px) %.2f, fast (>=20 px) %.2f | mirrored control %.2f, %.2f | fast steps %d"%(d,np.nanmean(n[J<20]),np.nanmean(n[J>=20]),np.nanmean(k[J<20]),np.nanmean(k[J>=20]),(J>=20).sum()))
    # best earlier look-alike: a frame at least 5 frames away with nearly the same lid height
H=11;W=N*2;out=[]
i0=[int(np.argmin(np.abs(z-q))) for q in(z.min(),np.median(z),z.max())];top=[]
for i in i0:
    f=F[i];p=cv2.cvtColor(np.clip(cv2.imread(f"{M}f/{f}.png",0)[:,:787]*1.7,0,255).astype(np.uint8),8)
    for d,cc in zip(OFF,COL):cv2.polylines(p,[PTS[f][d].round().astype(np.int32)],False,cc,3,cv2.LINE_AA)
    a=int(np.clip(TOP[f][:787].min()-60,0,640));p=p[a:a+440];cv2.putText(p,f"frame {i}",(12,40),0,1.2,(255,255,255),3);top.append(cv2.resize(p,(W//3,268),interpolation=cv2.INTER_AREA))
out.append(np.hstack(top))
for d,cc in zip(OFF,COL):
    A=np.array(R[d]);g=np.where(np.isfinite(A),np.clip(128+A*330,0,255),40).astype(np.uint8);g=cv2.cvtColor(np.repeat(np.repeat(g,H,0),2,1),8)
    for i in np.where(J>=20)[0]:cv2.rectangle(g,(0,(i+1)*H-5),(14,(i+1)*H+5),(60,60,255),-1)
    for i in range(0,len(F),10):cv2.putText(g,str(i),(20,i*H+16),0,.5,(255,255,255),1,cv2.LINE_AA)
    out+=[np.full((6,W,3),cc,np.uint8),g]
cv2.imwrite(f"blink_slices_{c}.png",np.vstack(out));print("lid moves",J.round().astype(int).tolist())
