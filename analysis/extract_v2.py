"""extract_v2.py -- clean + glint-anchored radius(angle,t).
 Pass: per frame store center/glint/contour/lids. Post: QC outliers, choose glint-or-detector
 center, temporally smooth, measure radius(angle) from stable center, mask occlusion -> MISSING."""
import sys, cv2, numpy as np
from pupil_detectors import Detector2D
VID=sys.argv[1]; OUTNPZ=sys.argv[2]; STEP=int(sys.argv[3]) if len(sys.argv)>3 else 6
SCALE=0.25; GLINT=200; NANG=360
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})

def contour_and_lids(gray,cx,cy,ax,ang):
    Rr=max(ax)/2
    y0,y1=max(0,int(cy-Rr*0.3)),min(gray.shape[0],int(cy+Rr*0.3)); x0,x1=max(0,int(cx-Rr*0.3)),min(gray.shape[1],int(cx+Rr*0.3))
    inner=gray[y0:y1,x0:x1]; dark=int(np.median(inner)) if inner.size else 40
    pm=np.zeros(gray.shape,np.uint8); cv2.ellipse(pm,(int(cx),int(cy)),(int(ax[0]/2*1.05),int(ax[1]/2*1.05)),ang,0,360,255,-1)
    _,gl=cv2.threshold(gray,GLINT,255,cv2.THRESH_BINARY); gl=cv2.dilate(gl,np.ones((11,11),np.uint8))
    g2=gray.copy(); g2[cv2.bitwise_and(gl,pm)>0]=dark
    _,bw=cv2.threshold(g2,dark+25,255,cv2.THRESH_BINARY_INV)
    bw=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((7,7),np.uint8)); bw=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,np.ones((21,21),np.uint8))
    cnts,_=cv2.findContours(bw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    best=None;bd=1e9
    for c in cnts:
        if cv2.contourArea(c)<np.pi*(0.4*Rr)**2: continue
        M=cv2.moments(c)
        if M['m00']<=0: continue
        d=np.hypot(M['m10']/M['m00']-cx,M['m01']/M['m00']-cy)
        if d<bd: best=c;bd=d
    return best,dark

def valid_pupil(gray,c,dark):
    a=cv2.contourArea(c); p=cv2.arcLength(c,True)
    if p==0 or a<=0: return False
    circ=4*np.pi*a/(p*p); sol=a/(cv2.contourArea(cv2.convexHull(c))+1e-9)
    m=np.zeros(gray.shape,np.uint8); cv2.drawContours(m,[c],-1,255,-1); mi=cv2.mean(gray,mask=m)[0]
    (_,_),(w,h),_=cv2.minAreaRect(c); ar=max(w,h)/(min(w,h)+1e-9)
    return circ>0.55 and sol>0.85 and mi<dark+35 and ar<1.8

def ransac_parab(xs,ys,n=200,thr=10.):
    xs=np.asarray(xs,float);ys=np.asarray(ys,float);N=len(xs)
    if N<12: return None
    best=None;bc=0;rng=np.random.default_rng(0)
    for _ in range(n):
        idx=rng.choice(N,3,replace=False)
        try:co=np.polyfit(xs[idx],ys[idx],2)
        except Exception:continue
        inl=np.abs(np.polyval(co,xs)-ys)<thr
        if inl.sum()>bc:bc=inl.sum();best=inl
    if best is None or bc<max(12,0.25*N): return None
    return np.polyfit(xs[best],ys[best],2)

def lid(gray,cx,cy,Rr,up):
    H,W=gray.shape;xlo,xhi=int(max(0,cx-1.3*Rr)),int(min(W,cx+1.3*Rr))
    rlo,rhi=(0,int(cy-0.15*Rr)) if up else (int(cy+0.15*Rr),H)
    if rhi-rlo<10 or xhi-xlo<10: return None
    b=gray[rlo:rhi,xlo:xhi]
    if b.size==0: return None
    b=cv2.GaussianBlur(b,(5,5),0);s=cv2.Sobel(b,cv2.CV_32F,0,1,ksize=5);xs=[];ys=[]
    for j in range(b.shape[1]):
        col=s[:,j] if up else -s[:,j];k=int(np.argmax(col))
        if col[k]>40:xs.append(xlo+j);ys.append(rlo+k)
    return ransac_parab(xs,ys)

def find_glint(gray,cx,cy,Rr):
    _,bw=cv2.threshold(gray,GLINT,255,cv2.THRESH_BINARY)
    cnts,_=cv2.findContours(bw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    best=None;bd=0.7*Rr
    for c in cnts:
        a=cv2.contourArea(c)
        if not(1<a<800):continue
        M=cv2.moments(c)
        if M['m00']<=0:continue
        gx,gy=M['m10']/M['m00'],M['m01']/M['m00'];d=np.hypot(gx-cx,gy-cy)
        if d<bd:best=(gx,gy);bd=d
    return best

# ---- pass 1: collect ----
cap=cv2.VideoCapture(VID);fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
F=[];i=0
while True:
    if not cap.grab():break
    if i%STEP==0:
        ok,fr=cap.retrieve()
        if not ok:break
        gray=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
        small=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
        r=det.detect(small);el=r.get('ellipse',{});conf=r.get('confidence',0)
        rec=dict(i=i,t=i/fps,conf=conf,ok=False)
        if conf>=0.7:
            cx,cy=[c/SCALE for c in el['center']];ax=[a/SCALE for a in el['axes']];ang=el['angle'];Rr=max(ax)/2
            c,dark=contour_and_lids(gray,cx,cy,ax,ang)
            if c is not None and len(c)>=50 and valid_pupil(gray,c,dark):
                g=find_glint(gray,cx,cy,Rr)
                rec.update(ok=True,cx=cx,cy=cy,Rr=Rr,
                           up=lid(gray,cx,cy,Rr,True),lo=lid(gray,cx,cy,Rr,False),
                           glint=g, cpts=c.reshape(-1,2).astype(np.float32))
        F.append(rec)
    i+=1
cap.release()
ok=[r for r in F if r['ok']]
print(f"pass1: {len(F)} sampled, {len(ok)} valid pupils")

# ---- QC: reject detector-radius outliers (blow-ups / tiny) via rolling median ----
Rr=np.array([r['Rr'] for r in ok]); med=np.median(Rr)
for r in ok:
    if r['Rr']>1.8*med or r['Rr']<0.4*med: r['ok']=False
ok=[r for r in F if r['ok']]
print(f"after radius-QC: {len(ok)} frames (median R={med:.0f}px)")

# ---- center: prefer glint (eye-fixed); else detector center. Then temporally smooth ----
cxs=np.array([r['cx'] for r in ok]); cys=np.array([r['cy'] for r in ok])
gx=np.array([r['glint'][0] if r['glint'] else np.nan for r in ok])
gy=np.array([r['glint'][1] if r['glint'] else np.nan for r in ok])
glint_cov=np.mean(np.isfinite(gx))
# choose glint where available else detector center
basex=np.where(np.isfinite(gx),gx,cxs); basey=np.where(np.isfinite(gy),gy,cys)
# temporal median smooth (window 7)
def smooth(a,w=7):
    out=a.copy()
    for k in range(len(a)):
        lo=max(0,k-w//2);hi=min(len(a),k+w//2+1);out[k]=np.nanmedian(a[lo:hi])
    return out
scx=smooth(basex); scy=smooth(basey)
print(f"glint coverage {100*glint_cov:.0f}%  -> center = glint-where-available + temporal smooth")

# ---- measure radius(angle) from the stable center ----
nF=len(ok); R=np.full((nF,NANG),np.nan,np.float32); V=np.zeros((nF,NANG),bool); meta=[]
for k,r in enumerate(ok):
    cx,cy=scx[k],scy[k]; pts=r['cpts']
    dx=pts[:,0]-cx; dy=pts[:,1]-cy
    ap=(np.degrees(np.arctan2(dy,dx))%360); rp=np.hypot(dx,dy)
    occ=np.zeros(len(pts),bool)
    if r['up'] is not None: occ|=pts[:,1]<np.polyval(r['up'],pts[:,0])
    if r['lo'] is not None: occ|=pts[:,1]>np.polyval(r['lo'],pts[:,0])
    binid=np.floor(ap).astype(int)%NANG
    for b in range(NANG):
        sel=(binid==b)&(~occ)
        if sel.any(): R[k,b]=np.median(rp[sel]); V[k,b]=True
    meta.append((r['i'],r['t'],r['conf'],cx,cy,100*V[k].mean(), 1.0 if r['glint'] else 0.0))
meta=np.array(meta)
np.savez_compressed(OUTNPZ,radius=R,valid=V,meta=meta,
    cols="frame,t_s,conf,cx,cy,pct_valid,glint_used")
print(f"saved {nF} frames x {NANG}; overall valid angles {100*V.mean():.0f}%")
