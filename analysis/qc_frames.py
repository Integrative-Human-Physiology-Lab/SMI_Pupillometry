import sys, cv2, numpy as np
from pupil_detectors import Detector2D
cap=cv2.VideoCapture(sys.argv[1]); outdir=sys.argv[2]
SCALE=0.25; d=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})
want=[435,645,1995,5655]; saved=0; i=0
while saved<len(want):
    if not cap.grab(): break
    if i in want:
        ok,frame=cap.retrieve()
        if ok:
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            small=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
            r=d.detect(small); el=r.get('ellipse',{}); conf=r.get('confidence',0)
            ctr=tuple(int(c/SCALE) for c in el.get('center',(0,0)))
            ax=tuple(int(a/SCALE/2) for a in el.get('axes',(0,0))); ang=el.get('angle',0)
            vis=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
            if max(ax)>0: cv2.ellipse(vis,ctr,ax,ang,0,360,(0,255,0),3); cv2.circle(vis,ctr,6,(0,0,255),-1)
            cv2.putText(vis,f"frame {i} conf {conf:.2f}",(30,50),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,255),3)
            cv2.imwrite(f"{outdir}/qc_{i}.png",vis); saved+=1
    i+=1
cap.release(); print("saved",saved,"QC frames")
