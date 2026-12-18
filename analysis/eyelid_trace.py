"""
eyelid_trace.py -- trace upper & lower eyelids (RANSAC parabola on Sobel-y edges,
per the repo's eyelid_detection_test.py method) and mark the pupil-contour arc
that falls outside the palpebral fissure as MISSING (no interpolation).
"""
import sys, cv2, numpy as np
from pupil_detectors import Detector2D
VID=sys.argv[1]; OUT=sys.argv[2]; SCALE=0.25; GLINT=200
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})

# ---- pupil contour with in-pupil glint fill (from contour_deglint) ----
def pupil_contour(gray,cx,cy,ax,ang):
    Rr=max(ax)/2
    y0,y1=max(0,int(cy-Rr*0.3)),min(gray.shape[0],int(cy+Rr*0.3))
    x0,x1=max(0,int(cx-Rr*0.3)),min(gray.shape[1],int(cx+Rr*0.3))
    inner=gray[y0:y1,x0:x1]; dark=int(np.median(inner)) if inner.size else 40
    pm=np.zeros(gray.shape,np.uint8)
    cv2.ellipse(pm,(int(cx),int(cy)),(int(ax[0]/2*1.05),int(ax[1]/2*1.05)),ang,0,360,255,-1)
    _,gl=cv2.threshold(gray,GLINT,255,cv2.THRESH_BINARY); gl=cv2.dilate(gl,np.ones((11,11),np.uint8))
    g2=gray.copy(); g2[cv2.bitwise_and(gl,pm)>0]=dark
    _,bw=cv2.threshold(g2,dark+25,255,cv2.THRESH_BINARY_INV)
    bw=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
    bw=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,np.ones((21,21),np.uint8))
    cnts,_=cv2.findContours(bw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    best=None;bd=1e9
    for c in cnts:
        if cv2.contourArea(c)<np.pi*(0.4*Rr)**2: continue
        M=cv2.moments(c)
        if M['m00']<=0: continue
        d=np.hypot(M['m10']/M['m00']-cx,M['m01']/M['m00']-cy)
        if d<bd: best=c;bd=d
    return best

# ---- robust parabola y=a x^2+b x+c by RANSAC ----
def ransac_parabola(xs,ys,n_iter=300,thresh=10.0):
    xs=np.asarray(xs,float); ys=np.asarray(ys,float); N=len(xs)
    if N<12: return None,None
    best_inl=None; best_cnt=0; rng=np.random.default_rng(0)
    for _ in range(n_iter):
        idx=rng.choice(N,3,replace=False)
        try: coef=np.polyfit(xs[idx],ys[idx],2)
        except Exception: continue
        res=np.abs(np.polyval(coef,xs)-ys)
        inl=res<thresh
        if inl.sum()>best_cnt: best_cnt=inl.sum(); best_inl=inl
    if best_inl is None or best_cnt<max(12,0.25*N): return None,None
    coef=np.polyfit(xs[best_inl],ys[best_inl],2)
    return coef, best_cnt/N

def lid_edge_points(gray,cx,cy,Rr,upper=True):
    H,W=gray.shape
    xlo,xhi=int(max(0,cx-1.3*Rr)),int(min(W,cx+1.3*Rr))
    if upper: rlo,rhi=0,int(cy-0.15*Rr)             # above pupil top
    else:     rlo,rhi=int(cy+0.15*Rr),H
    if rhi-rlo<10 or xhi-xlo<10: return [],[]
    band=gray[rlo:rhi,xlo:xhi]
    if band.size==0: return [],[]
    band=cv2.GaussianBlur(band,(5,5),0)
    sob=cv2.Sobel(band,cv2.CV_32F,0,1,ksize=5)      # vertical gradient
    xs=[];ys=[]
    for j in range(band.shape[1]):
        col=sob[:,j]
        # upper lid: dark(lash)->bright(eye) going down = positive gradient (take lowest strong one)
        # lower lid: bright(eye)->dark(lid) going down = negative gradient
        v= col if upper else -col
        k=int(np.argmax(v))
        if v[k]>40:                                  # min edge strength
            xs.append(xlo+j); ys.append(rlo+k)
    return xs,ys

def main():
    import os
    picks=[435,645,840]; cap=cv2.VideoCapture(VID); i=0; want=set(picks); frames={}
    while want:
        if not cap.grab(): break
        if i in want:
            ok,fr=cap.retrieve()
            if ok: frames[i]=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY); want.discard(i)
        i+=1
    cap.release()
    for idx in picks:
        gray=frames[idx]
        small=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
        r=det.detect(small); el=r.get('ellipse',{})
        cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']; Rr=max(ax)/2
        c=pupil_contour(gray,cx,cy,ax,ang)
        ux,uy=lid_edge_points(gray,cx,cy,Rr,upper=True)
        lx,ly=lid_edge_points(gray,cx,cy,Rr,upper=False)
        up,uc=ransac_parabola(ux,uy); lo,lc=ransac_parabola(lx,ly)
        vis=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        xr=np.arange(int(cx-1.3*Rr),int(cx+1.3*Rr))
        if up is not None:
            yy=np.polyval(up,xr).astype(int)
            for x,y in zip(xr,yy):
                if 0<=y<gray.shape[0]: cv2.circle(vis,(x,y),1,(0,255,255),-1)   # upper lid yellow
        if lo is not None:
            yy=np.polyval(lo,xr).astype(int)
            for x,y in zip(xr,yy):
                if 0<=y<gray.shape[0]: cv2.circle(vis,(x,y),1,(0,255,255),-1)   # lower lid yellow
        nvalid=0; ntot=0
        if c is not None:
            for p in c.reshape(-1,2):
                x,y=int(p[0]),int(p[1]); ntot+=1
                occl=False
                if up is not None and y < np.polyval(up,x): occl=True   # above upper lid
                if lo is not None and y > np.polyval(lo,x): occl=True   # below lower lid
                col=(0,0,255) if occl else (0,255,0)                     # red=missing, green=valid
                if not occl: nvalid+=1
                cv2.circle(vis,(x,y),2,col,-1)
        cv2.putText(vis,f"frame {idx}  green=valid pupil edge  red=occluded(missing)  yellow=eyelid  "
                        f"valid {100*nvalid/max(ntot,1):.0f}%",
                    (25,42),cv2.FONT_HERSHEY_SIMPLEX,0.85,(255,255,255),2)
        cv2.imwrite(f"{OUT}/eyelid_{idx}.png",vis)
        print(f"frame {idx}: upper lid inliers={uc}, lower lid inliers={lc}, "
              f"valid edge {nvalid}/{ntot} ({100*nvalid/max(ntot,1):.0f}%)")
    print("done")
main()
