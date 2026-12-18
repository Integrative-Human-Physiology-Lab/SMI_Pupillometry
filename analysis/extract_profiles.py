"""
extract_profiles.py -- the consolidated extractor. For each frame:
 Detector2D (downscaled) locate -> blink gate -> connected contour (glint-filled)
 -> eyelid parabolas -> resample to a fixed angular grid -> radius(angle) with MISSING
 marked (occluded/no-edge), NO interpolation. Writes radius[nframes x NANG] + validity + meta.
"""
import sys, cv2, numpy as np
from pupil_detectors import Detector2D
VID=sys.argv[1]; OUTNPZ=sys.argv[2]; STEP=int(sys.argv[3]) if len(sys.argv)>3 else 10
MAXF=int(sys.argv[4]) if len(sys.argv)>4 else 800
SCALE=0.25; GLINT=200; NANG=360
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})

def pupil_contour(gray,cx,cy,ax,ang):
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

def pupil_valid(gray,c,dark):
    area=cv2.contourArea(c); peri=cv2.arcLength(c,True)
    if peri==0 or area<=0: return False
    circ=4*np.pi*area/(peri*peri); hull=cv2.convexHull(c); sol=area/(cv2.contourArea(hull)+1e-9)
    m=np.zeros(gray.shape,np.uint8); cv2.drawContours(m,[c],-1,255,-1); meanin=cv2.mean(gray,mask=m)[0]
    (_,_),(w,h),_=cv2.minAreaRect(c); ar=max(w,h)/(min(w,h)+1e-9)
    return circ>0.55 and sol>0.85 and meanin<dark+35 and ar<1.8

def ransac_parabola(xs,ys,n_iter=250,thr=10.0):
    xs=np.asarray(xs,float); ys=np.asarray(ys,float); N=len(xs)
    if N<12: return None
    best=None;bc=0;rng=np.random.default_rng(0)
    for _ in range(n_iter):
        idx=rng.choice(N,3,replace=False)
        try: co=np.polyfit(xs[idx],ys[idx],2)
        except Exception: continue
        inl=np.abs(np.polyval(co,xs)-ys)<thr
        if inl.sum()>bc: bc=inl.sum();best=inl
    if best is None or bc<max(12,0.25*N): return None
    return np.polyfit(xs[best],ys[best],2)

def lid_edges(gray,cx,cy,Rr,upper):
    H,W=gray.shape; xlo,xhi=int(max(0,cx-1.3*Rr)),int(min(W,cx+1.3*Rr))
    if upper: rlo,rhi=0,int(cy-0.15*Rr)
    else: rlo,rhi=int(cy+0.15*Rr),H
    if rhi-rlo<10 or xhi-xlo<10: return None
    band=gray[rlo:rhi,xlo:xhi]
    if band.size==0: return None
    band=cv2.GaussianBlur(band,(5,5),0); sob=cv2.Sobel(band,cv2.CV_32F,0,1,ksize=5)
    xs=[];ys=[]
    for j in range(band.shape[1]):
        col= sob[:,j] if upper else -sob[:,j]
        k=int(np.argmax(col))
        if col[k]>40: xs.append(xlo+j);ys.append(rlo+k)
    return ransac_parabola(xs,ys)

cap=cv2.VideoCapture(VID); fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
R=np.full((MAXF,NANG),np.nan,np.float32); V=np.zeros((MAXF,NANG),bool)
meta=[]; i=0; done=0
anggrid=np.arange(NANG)
while done<MAXF:
    if not cap.grab(): break
    if i%STEP==0:
        ok,fr=cap.retrieve()
        if not ok: break
        gray=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
        small=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
        r=det.detect(small); el=r.get('ellipse',{}); conf=r.get('confidence',0)
        status="ok"
        if conf<0.7: status="lowconf"
        else:
            cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']; Rr=max(ax)/2
            c,dark=pupil_contour(gray,cx,cy,ax,ang)
            if c is None or len(c)<50: status="nocontour"
            elif not pupil_valid(gray,c,dark): status="blink"
            else:
                up=lid_edges(gray,cx,cy,Rr,True); lo=lid_edges(gray,cx,cy,Rr,False)
                pts=c.reshape(-1,2).astype(float)
                dx=pts[:,0]-cx; dy=pts[:,1]-cy
                ang_p=(np.degrees(np.arctan2(dy,dx))%360); rad_p=np.hypot(dx,dy)
                occ=np.zeros(len(pts),bool)
                if up is not None: occ|= pts[:,1] < np.polyval(up,pts[:,0])
                if lo is not None: occ|= pts[:,1] > np.polyval(lo,pts[:,0])
                binid=np.floor(ang_p).astype(int)%NANG
                for b in range(NANG):
                    sel=(binid==b)&(~occ)
                    if sel.any():
                        R[done,b]=np.median(rad_p[sel]); V[done,b]=True
                meta.append((i,i/fps,conf,cx,cy,100*V[done].mean()))
                done+=1
                i+=1
                continue
        # record skipped frame meta (not stored in R)
    i+=1
cap.release()
R=R[:done]; V=V[:done]; meta=np.array(meta)
np.savez_compressed(OUTNPZ, radius=R, valid=V, meta=meta,
                    cols="frame,t_s,conf,cx,cy,pct_valid_angles")
cov=100*V.mean(0)  # per-angle coverage across frames
print(f"frames with data: {done}")
print(f"overall valid angle-samples: {100*V.mean():.0f}%")
print(f"per-angle coverage: min {cov.min():.0f}% median {np.median(cov):.0f}% max {cov.max():.0f}%")
worst=np.argsort(cov)[:8]
print("worst-covered angles (deg):", sorted(worst.tolist()))
