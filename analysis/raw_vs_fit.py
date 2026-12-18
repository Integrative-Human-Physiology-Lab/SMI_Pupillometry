import sys, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pupil_detectors import Detector2D

VID=sys.argv[1]; OUT=sys.argv[2]
SCALE=0.25
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})
GLINT=220

def deglint(gray):
    _,bw=cv2.threshold(gray,GLINT,255,cv2.THRESH_BINARY)
    bw=cv2.dilate(bw,np.ones((9,9),np.uint8))
    return cv2.inpaint(gray,bw,6,cv2.INPAINT_TELEA)

def sample(img,x,y):
    h,w=img.shape
    if x<0 or y<0 or x>=w-1 or y>=h-1: return np.nan
    x0,y0=int(x),int(y); dx,dy=x-x0,y-y0
    return (img[y0,x0]*(1-dx)*(1-dy)+img[y0,x0+1]*dx*(1-dy)
           +img[y0+1,x0]*(1-dx)*dy+img[y0+1,x0+1]*dx*dy)

def raycast(gray,cx,cy,Rrough,nang=360):
    g=deglint(gray).astype(float)
    angs=np.deg2rad(np.arange(nang))
    rr=np.arange(0.40*Rrough,1.60*Rrough,0.5)
    radius=np.full(nang,np.nan)
    for i,a in enumerate(angs):
        ca,sa=np.cos(a),np.sin(a)
        prof=np.array([sample(g,cx+r*ca,cy+r*sa) for r in rr])
        if np.isnan(prof).all(): continue
        grad=np.gradient(prof)                      # dark(pupil)->bright(iris): positive peak
        k=int(np.nanargmax(grad))
        if grad[k] < 2.0: continue                  # min contrast
        # parabolic sub-pixel around k
        if 0<k<len(grad)-1:
            d=(grad[k-1]-grad[k+1])/(2*(grad[k-1]-2*grad[k]+grad[k+1])+1e-9)
        else: d=0
        radius[i]=rr[k]+d*0.5
    return angs, radius

def main():
    cap=cv2.VideoCapture(VID)
    # pick frames with good detection
    picks=[]; i=0
    while len(picks)<3 and i<20000:
        if not cap.grab(): break
        if i%15==0:
            ok,fr=cap.retrieve()
            if ok:
                gray=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
                small=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
                r=det.detect(small); el=r.get('ellipse',{}); conf=r.get('confidence',0)
                major=max(el.get('axes',(0,0)))/SCALE
                if conf>0.80 and major>300 and i>400:
                    picks.append((i,gray.copy(),el,conf))
        i+=1
    cap.release()
    print("picked frames:", [p[0] for p in picks])
    for fidx,gray,el,conf in picks:
        cx,cy=[c/SCALE for c in el['center']]
        ax=[a/SCALE for a in el['axes']]; ang=el['angle']
        Rrough=max(ax)/2
        angs,rad=raycast(gray,cx,cy,Rrough)
        # overlay
        vis=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        cv2.ellipse(vis,(int(cx),int(cy)),(int(ax[0]/2),int(ax[1]/2)),ang,0,360,(0,255,0),2)  # fit=green
        for a,r in zip(angs,rad):
            if not np.isnan(r):
                x=int(cx+r*np.cos(a)); y=int(cy+r*np.sin(a))
                cv2.circle(vis,(x,y),2,(0,0,255),-1)                                           # raw=red
        cv2.circle(vis,(int(cx),int(cy)),5,(255,0,0),-1)
        cv2.putText(vis,f"frame {fidx} conf {conf:.2f}  green=ellipse fit  red=raw boundary",
                    (30,45),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,255,255),2)
        cv2.imwrite(f"{OUT}/rawfit_{fidx}.png",vis)
        # radius(angle): raw vs ellipse's own radius(angle)
        deg=np.rad2deg(angs)
        a2,b2=max(ax)/2,min(ax)/2; th=np.deg2rad(ang)
        # ellipse radius at each sampled angle (relative to its center)
        phi=angs-th
        er=(a2*b2)/np.sqrt((b2*np.cos(phi))**2+(a2*np.sin(phi))**2)
        plt.figure(figsize=(9,3.2))
        plt.plot(deg,rad,'r.',ms=3,label='raw ray-cast boundary')
        plt.plot(deg,er,'g-',lw=1.5,label='ellipse fit')
        plt.xlabel('angle (deg)'); plt.ylabel('radius (px)')
        plt.title(f'frame {fidx}: raw boundary vs ellipse fit'); plt.legend(loc='upper right',fontsize=8)
        plt.tight_layout(); plt.savefig(f"{OUT}/profile_{fidx}.png",dpi=110); plt.close()
        valid=~np.isnan(rad)
        resid=np.nanstd(rad[valid]-er[valid])
        print(f"frame {fidx}: {valid.sum()}/360 rays, RMS(raw-ellipse)={resid:.1f}px, mean R={np.nanmean(rad):.0f}px")

main()
