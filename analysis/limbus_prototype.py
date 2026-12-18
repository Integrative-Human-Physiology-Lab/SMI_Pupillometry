"""Prototype: fit the LIMBUS ellipse -> estimate gaze -> de-distort (un-foreshorten) the pupil.
Demonstrates modeling gaze and removing it rather than dropping frames."""
import sys, glob, cv2, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pupil_detectors import Detector2D
AN=sys.argv[1]; VID=sys.argv[2]; FRAME=int(sys.argv[3])
SCALE=0.25; det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})
cap=cv2.VideoCapture(VID); cap.set(cv2.CAP_PROP_POS_FRAMES,FRAME); ok,fr=cap.read(); cap.release()
g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
sm=cv2.resize(g,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
r=det.detect(sm); el=r['ellipse']; cx,cy=[c/SCALE for c in el['center']]; Rp=max(el['axes'])/SCALE/2
# limbus: cast rays from pupil center, find iris(dark)->sclera(bright) transition at r in [1.3,3.2]*Rp
gb=cv2.GaussianBlur(g,(7,7),0); H,W=g.shape; pts=[]
for deg in range(0,360,2):
    a=np.radians(deg); ca,sa=np.cos(a),np.sin(a)
    rr=np.arange(1.3*Rp,3.2*Rp,1.0); vals=[]
    for rv in rr:
        x=int(cx+rv*ca); y=int(cy+rv*sa)
        vals.append(gb[y,x] if 0<=x<W and 0<=y<H else np.nan)
    vals=np.array(vals,float)
    if np.isnan(vals).all(): continue
    grad=np.gradient(np.nan_to_num(vals,nan=np.nanmean(vals)))
    k=int(np.nanargmax(grad))                      # strongest dark->bright = limbus
    if grad[k]>1.5 and not np.isnan(vals[k]):
        pts.append((cx+rr[k]*ca, cy+rr[k]*sa))
pts=np.array(pts,np.float32)
# robust ellipse fit (drop outliers once)
E=cv2.fitEllipse(pts); (lx,ly),(LA,La),Lang=E
d=np.hypot(pts[:,0]-lx,pts[:,1]-ly); keep=np.abs(d-np.median(d))<1.5*np.std(d)
E=cv2.fitEllipse(pts[keep]); (lx,ly),(LA,La),Lang=E
major,minor=max(LA,La),min(LA,La)
gaze_deg=np.degrees(np.arccos(np.clip(minor/major,0,1)))
# de-distortion: stretch along MINOR axis dir by major/minor about limbus center
th=np.radians(Lang if La>=LA else Lang+90)  # minor-axis direction
s=major/minor
# build affine that stretches by s along th about (lx,ly)
c,sn=np.cos(th),np.sin(th)
Rot=np.array([[c,sn],[-sn,c]]); Scl=np.array([[1,0],[0,s]]); Un=Rot.T@Scl@Rot
def warp(P): return (Un@(P-[lx,ly]).T).T+[lx,ly]
# pupil boundary before/after de-distortion
thresh=int(np.median(g[int(cy-Rp*0.2):int(cy+Rp*0.2),int(cx-Rp*0.2):int(cx+Rp*0.2)]))+25
_,bw=cv2.threshold(cv2.inpaint(g,(g>200).astype(np.uint8)*255,5,cv2.INPAINT_TELEA),thresh,255,cv2.THRESH_BINARY_INV)
bw=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
cnts,_=cv2.findContours(bw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
pc=max(cnts,key=cv2.contourArea).reshape(-1,2).astype(float)
def noncirc(P):
    ctr=P.mean(0); rad=np.hypot(*(P-ctr).T); v=rad-rad.mean(); return 100*np.std(rad)/rad.mean()
nc_before=noncirc(pc); pc2=warp(pc); nc_after=noncirc(pc2)
# figure
vis=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
cv2.ellipse(vis,E,(0,255,255),2)                       # limbus yellow
cv2.circle(vis,(int(lx),int(ly)),5,(255,0,0),-1)       # limbus center
for p in pc.astype(int): cv2.circle(vis,tuple(p),1,(0,0,255),-1)      # pupil red
cv2.imwrite(AN+"/qc_raw_vs_fit/limbus_fit.png",vis)
print("limbus ellipse: major=%.0f minor=%.0f axis_ratio=%.3f -> gaze angle=%.1f deg, direction=%.0f deg"%(major,minor,minor/major,gaze_deg,Lang))
print("pupil non-circularity: before de-distortion %.2f%%  ->  after %.2f%%"%(nc_before,nc_after))
print("saved limbus_fit.png (yellow=limbus, red=pupil)")
