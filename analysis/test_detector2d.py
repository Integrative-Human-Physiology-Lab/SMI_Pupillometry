import sys, cv2, numpy as np
from pupil_detectors import Detector2D

cap=cv2.VideoCapture(sys.argv[1])
SCALE=0.25                      # 1920x1080 -> 480x270, pupil ~120px fits Detector2D
props={"pupil_size_min":20,"pupil_size_max":250}
d=Detector2D(properties=props)
fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
step=15; cap_n=1500
i=0; done=0; found=0; rows=[]
while done<cap_n:
    if not cap.grab(): break
    if i%step==0:
        ok,frame=cap.retrieve()
        if not ok: break
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        small=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
        r=d.detect(small)
        conf=r.get('confidence',0); el=r.get('ellipse',{})
        ax=el.get('axes',(0,0)); ctr=el.get('center',(0,0)); ang=el.get('angle',0)
        major,minor=max(ax)/SCALE,min(ax)/SCALE           # back to full-res px
        ratio=(minor/major) if major>0 else 0
        if conf>0.6 and major>30:
            found+=1
            if found<=15: rows.append((i,i/fps,conf,major,minor,ratio,ang))
        done+=1
    i+=1
cap.release()
print(f"Detector2D @0.25x: found(conf>0.6) {found}/{done} = {100*found/done:.0f}%")
print("frame   t_s   conf  major  minor  ratio  angle")
for r in rows:
    print(f"{r[0]:<7}{r[1]:6.1f}{r[2]:6.2f}{r[3]:7.1f}{r[4]:7.1f}{r[5]:7.3f}{r[6]:7.1f}")
