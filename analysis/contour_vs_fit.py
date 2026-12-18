import sys, cv2, numpy as np
from pupil_detectors import Detector2D
VID=sys.argv[1]; OUT=sys.argv[2]; SCALE=0.25; GLINT=220
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})

def deglint(gray):
    _,bw=cv2.threshold(gray,GLINT,255,cv2.THRESH_BINARY)
    bw=cv2.dilate(bw,np.ones((9,9),np.uint8))
    return cv2.inpaint(gray,bw,6,cv2.INPAINT_TELEA)

def pupil_contour(gray,cx,cy,Rrough):
    g=deglint(gray)
    # adaptive-ish: threshold just above the dark pupil interior level
    y0,y1=max(0,int(cy-Rrough*0.3)),min(g.shape[0],int(cy+Rrough*0.3))
    x0,x1=max(0,int(cx-Rrough*0.3)),min(g.shape[1],int(cx+Rrough*0.3))
    inner=g[y0:y1,x0:x1]
    thr=(int(np.median(inner))+25) if inner.size else 60
    _,bw=cv2.threshold(g,thr,255,cv2.THRESH_BINARY_INV)   # pupil(dark)->white
    bw=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
    bw=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    cnts,_=cv2.findContours(bw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    best=None;bd=1e9
    for c in cnts:
        a=cv2.contourArea(c)
        if a < np.pi*(0.4*Rrough)**2: continue
        M=cv2.moments(c)
        if M['m00']<=0: continue
        gx,gy=M['m10']/M['m00'],M['m01']/M['m00']
        d=np.hypot(gx-cx,gy-cy)
        if d<bd: best=c; bd=d
    return best

picks=[435,645,840]; cap=cv2.VideoCapture(VID); i=0; want=set(picks)
frames={}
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
    cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']
    Rrough=max(ax)/2
    c=pupil_contour(gray,cx,cy,Rrough)
    vis=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    cv2.ellipse(vis,(int(cx),int(cy)),(int(ax[0]/2),int(ax[1]/2)),ang,0,360,(0,255,0),2)   # fit green
    if c is not None:
        cv2.drawContours(vis,[c],-1,(255,255,0),2)                                          # contour cyan
    cv2.putText(vis,f"frame {idx}  green=ellipse fit  cyan=connected contour (your method)",
                (30,45),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,255,255),2)
    cv2.imwrite(f"{OUT}/contour_{idx}.png",vis)
    n=len(c) if c is not None else 0
    print(f"frame {idx}: contour points={n}")
print("done")
