import sys, cv2, numpy as np
from pupil_detectors import Detector2D
VID=sys.argv[1]; OUT=sys.argv[2]; SCALE=0.25
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})
# reuse ransac + lid edge from eyelid_trace
exec(open("C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/analysis/eyelid_trace.py").read()
     .split("def main()")[0].split("det=Detector2D",1)[1].split("\n",1)[1])

def rank_p_filter_band(band,length=13,rank=2):
    out=band.copy(); mid=(length-1)//2; h,w=band.shape
    for i in range(h):
        for j in range(mid,w-mid):
            u=np.unique(band[i,j-mid:j+mid+1])
            if u.size>=rank: out[i,j]=u[u.size-rank]
    return out

cap=cv2.VideoCapture(VID); i=0; g=None
while True:
    if not cap.grab(): break
    if i==435: ok,fr=cap.retrieve(); g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY); break
    i+=1
cap.release()
small=cv2.resize(g,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
r=det.detect(small); el=r.get('ellipse',{})
cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']; Rr=max(ax)/2
H,W=g.shape

# upper-lid search band
xlo,xhi=int(max(0,cx-1.3*Rr)),int(min(W,cx+1.3*Rr))
rlo,rhi=int(max(0,cy-1.6*Rr)),int(cy-0.15*Rr)

def fit_upper(gray):
    ux,uy=lid_edge_points(gray,cx,cy,Rr,upper=True)
    return ransac_parabola(ux,uy), (ux,uy)

# WITHOUT lash filter
(up0,uc0),(ux0,uy0)=fit_upper(g)
# WITH lash filter on the band
gf=g.copy()
gf[rlo:rhi,xlo:xhi]=rank_p_filter_band(g[rlo:rhi,xlo:xhi],13,2)
(up1,uc1),(ux1,uy1)=fit_upper(gf)

def render(gray,coef,pts,tag,fn):
    vis=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    for x,y in zip(*pts): cv2.circle(vis,(int(x),int(y)),1,(0,140,255),-1)  # edge candidates orange
    if coef is not None:
        xr=np.arange(xlo,xhi)
        for x,y in zip(xr,np.polyval(coef,xr).astype(int)):
            if 0<=y<H: cv2.circle(vis,(x,y),1,(0,255,255),-1)                # fit yellow
    inl = f"{uc0*100:.0f}%" if tag=='raw' and uc0 else (f"{uc1*100:.0f}%" if uc1 else "fail")
    cv2.putText(vis,f"upper-lid fit {tag}: inliers {inl}",(25,42),
                cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,255,255),2)
    cv2.imwrite(f"{OUT}/{fn}",vis[rlo-30 if rlo>30 else 0:int(cy+0.2*Rr), xlo:xhi])
render(g,up0,(ux0,uy0),'raw','lid_fit_raw_435.png')
render(gf,up1,(ux1,uy1),'lash-filtered','lid_fit_lashfilt_435.png')
print(f"upper-lid inliers  WITHOUT lash filter: {uc0}   WITH lash filter: {uc1}")
print(f"edge candidates     WITHOUT: {len(ux0)}   WITH: {len(ux1)}")
