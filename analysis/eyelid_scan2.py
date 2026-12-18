import sys, cv2, numpy as np
from pupil_detectors import Detector2D
VID=sys.argv[1]; OUT=sys.argv[2]; SCALE=0.25; GLINT=200
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})
exec(open("C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/analysis/eyelid_trace.py").read().split("def main()")[0].split("det=Detector2D",1)[1].split("\n",1)[1])

def pupil_valid(gray,c,darklevel):
    """reject blinks / lid-tissue false detections: a real pupil is dark, round, solid."""
    M=cv2.moments(c); 
    if M['m00']<=0: return False,{}
    area=cv2.contourArea(c); peri=cv2.arcLength(c,True)
    if peri==0: return False,{}
    circ=4*np.pi*area/(peri*peri)
    hull=cv2.convexHull(c); solidity=area/ (cv2.contourArea(hull)+1e-9)
    mask=np.zeros(gray.shape,np.uint8); cv2.drawContours(mask,[c],-1,255,-1)
    meanin=cv2.mean(gray,mask=mask)[0]
    (_,_),(w,h),_=cv2.minAreaRect(c); ar=max(w,h)/(min(w,h)+1e-9)
    ok = (circ>0.55) and (solidity>0.85) and (meanin < darklevel+35) and (ar<1.8)
    return ok, dict(circ=circ,sol=solidity,meanin=meanin,ar=ar)

cap=cv2.VideoCapture(VID); i=0
nblink=0; nvalid=0; nocc=0; occ_examples=[]
while i<12000:
    if not cap.grab(): break
    if i%30==0:
        ok,fr=cap.retrieve()
        if not ok: break
        g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
        small=cv2.resize(g,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
        r=det.detect(small); el=r.get('ellipse',{}); conf=r.get('confidence',0)
        if conf<0.7: continue
        cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']; Rr=max(ax)/2
        c=pupil_contour(g,cx,cy,ax,ang)
        if c is None or len(c)<50: continue
        y0,y1=max(0,int(cy-Rr*0.3)),min(g.shape[0],int(cy+Rr*0.3)); x0,x1=max(0,int(cx-Rr*0.3)),min(g.shape[1],int(cx+Rr*0.3))
        inner=g[y0:y1,x0:x1]; dark=int(np.median(inner)) if inner.size else 40
        valid,stats=pupil_valid(g,c,dark)
        if not valid:
            nblink+=1; continue
        nvalid+=1
        ux,uy=lid_edge_points(g,cx,cy,Rr,True); lx,ly=lid_edge_points(g,cx,cy,Rr,False)
        up,_=ransac_parabola(ux,uy); lo,_=ransac_parabola(lx,ly)
        occ=0;tot=0
        for p in c.reshape(-1,2):
            x,y=int(p[0]),int(p[1]);tot+=1
            if (up is not None and y<np.polyval(up,x)) or (lo is not None and y>np.polyval(lo,x)): occ+=1
        if occ/tot>0.05:
            nocc+=1
            if len(occ_examples)<1 and 0.08<occ/tot<0.5:
                occ_examples.append((i,g,c,cx,cy,ax,ang,Rr,up,lo,occ/tot))
    i+=1
cap.release()
tot=nblink+nvalid
print(f"scanned ~{tot} detections: {nblink} rejected as blink/lid ({100*nblink/max(tot,1):.0f}%), "
      f"{nvalid} valid open-eye pupils, of which {nocc} have real partial lid occlusion")
for idx,g,c,cx,cy,ax,ang,Rr,up,lo,of in occ_examples:
    vis=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR); H,W=g.shape; xr=np.arange(int(cx-1.3*Rr),int(cx+1.3*Rr))
    for coef in (up,lo):
        if coef is not None:
            for x,y in zip(xr,np.polyval(coef,xr).astype(int)):
                if 0<=y<H: cv2.circle(vis,(x,y),1,(0,255,255),-1)
    for p in c.reshape(-1,2):
        x,y=int(p[0]),int(p[1])
        o=(up is not None and y<np.polyval(up,x)) or (lo is not None and y>np.polyval(lo,x))
        cv2.circle(vis,(x,y),2,(0,0,255) if o else (0,255,0),-1)
    cv2.putText(vis,f"frame {idx}  VALID open-eye, partial occlusion {of*100:.0f}% (red=missing)",
                (25,42),cv2.FONT_HERSHEY_SIMPLEX,0.85,(255,255,255),2)
    cv2.imwrite(f"{OUT}/valid_occluded_{idx}.png",vis); print(f"  saved valid_occluded_{idx}.png")
print("done")
