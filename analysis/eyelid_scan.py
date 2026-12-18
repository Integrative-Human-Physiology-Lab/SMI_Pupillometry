# scan many frames, find ones where the lid actually occludes the pupil, save the most-occluded
import sys, cv2, numpy as np
sys.argv=[sys.argv[0],sys.argv[1],sys.argv[2]]
import importlib.util
spec=importlib.util.spec_from_file_location("et","C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/analysis/eyelid_trace.py")
# reuse functions by re-defining minimal here (avoid running its main)
from pupil_detectors import Detector2D
VID=sys.argv[1]; OUT=sys.argv[2]; SCALE=0.25; GLINT=200
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})
exec(open("C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/analysis/eyelid_trace.py").read().split("def main()")[0].split("det=Detector2D",1)[1].split("\n",1)[1])

def occl_frac(gray):
    small=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
    r=det.detect(small); el=r.get('ellipse',{}); conf=r.get('confidence',0)
    if conf<0.7: return None
    cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']; Rr=max(ax)/2
    c=pupil_contour(gray,cx,cy,ax,ang)
    if c is None or len(c)<50: return None
    ux,uy=lid_edge_points(gray,cx,cy,Rr,True); lx,ly=lid_edge_points(gray,cx,cy,Rr,False)
    up,uc=ransac_parabola(ux,uy); lo,lc=ransac_parabola(lx,ly)
    occ=0;tot=0
    for p in c.reshape(-1,2):
        x,y=int(p[0]),int(p[1]); tot+=1
        o=(up is not None and y<np.polyval(up,x)) or (lo is not None and y>np.polyval(lo,x))
        if o: occ+=1
    return (occ/tot, c, cx,cy,ax,ang,Rr,up,lo,conf)

cap=cv2.VideoCapture(VID); i=0; best=[]
while i<12000:
    if not cap.grab(): break
    if i%30==0:
        ok,fr=cap.retrieve()
        if ok:
            g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
            res=occl_frac(g)
            if res and res[0]>0.05:
                best.append((res[0],i,g,res))
    i+=1
cap.release()
best.sort(reverse=True)
print(f"frames with >5% occlusion: {len(best)}")
for occf,idx,g,res in best[:3]:
    _,c,cx,cy,ax,ang,Rr,up,lo,conf=res
    vis=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR); H,W=g.shape
    xr=np.arange(int(cx-1.3*Rr),int(cx+1.3*Rr))
    for coef in (up,lo):
        if coef is not None:
            for x,y in zip(xr,np.polyval(coef,xr).astype(int)):
                if 0<=y<H: cv2.circle(vis,(x,y),1,(0,255,255),-1)
    nv=0;nt=0
    for p in c.reshape(-1,2):
        x,y=int(p[0]),int(p[1]);nt+=1
        o=(up is not None and y<np.polyval(up,x)) or (lo is not None and y>np.polyval(lo,x))
        if not o:nv+=1
        cv2.circle(vis,(x,y),2,(0,0,255) if o else (0,255,0),-1)
    cv2.putText(vis,f"frame {idx}  valid {100*nv/nt:.0f}%  (occluded arc in red = marked MISSING)",
                (25,42),cv2.FONT_HERSHEY_SIMPLEX,0.85,(255,255,255),2)
    cv2.imwrite(f"{OUT}/occluded_{idx}.png",vis)
    print(f"  saved occluded_{idx}.png  valid {100*nv/nt:.0f}%  occ {occf*100:.0f}%")
print("done")
