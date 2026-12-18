import sys, cv2, numpy as np
from pupil_detectors import Detector2D
VID=sys.argv[1]; OUT=sys.argv[2]; SCALE=0.25; GLINT=200
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})

def pupil_mask(shape,cx,cy,ax,ang,grow=1.05):
    m=np.zeros(shape,np.uint8)
    cv2.ellipse(m,(int(cx),int(cy)),(int(ax[0]/2*grow),int(ax[1]/2*grow)),ang,0,360,255,-1)
    return m

def fill_interior_glints(gray,pmask,darklevel):
    # bright spots that fall inside the (grown) pupil -> set to pupil-dark so they don't bite the edge
    _,bw=cv2.threshold(gray,GLINT,255,cv2.THRESH_BINARY)
    bw=cv2.dilate(bw,np.ones((11,11),np.uint8))
    inside=cv2.bitwise_and(bw,pmask)
    out=gray.copy(); out[inside>0]=darklevel
    return out, bw                      # bw = all glints (for margin-sector flagging)

def extract(gray,cx,cy,ax,ang):
    Rrough=max(ax)/2
    y0,y1=max(0,int(cy-Rrough*0.3)),min(gray.shape[0],int(cy+Rrough*0.3))
    x0,x1=max(0,int(cx-Rrough*0.3)),min(gray.shape[1],int(cx+Rrough*0.3))
    inner=gray[y0:y1,x0:x1]; dark=int(np.median(inner)) if inner.size else 40
    pmask=pupil_mask(gray.shape,cx,cy,ax,ang,grow=1.05)
    g2,glints=fill_interior_glints(gray,pmask,dark)
    _,bw=cv2.threshold(g2,dark+25,255,cv2.THRESH_BINARY_INV)
    bw=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
    bw=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,np.ones((21,21),np.uint8))
    cnts,_=cv2.findContours(bw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    best=None;bd=1e9
    for c in cnts:
        if cv2.contourArea(c)<np.pi*(0.4*Rrough)**2: continue
        M=cv2.moments(c)
        if M['m00']<=0: continue
        d=np.hypot(M['m10']/M['m00']-cx,M['m01']/M['m00']-cy)
        if d<bd: best=c;bd=d
    return best,glints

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
    cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']
    c,glints=extract(gray,cx,cy,ax,ang)
    vis=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    vis[glints>0]=(0,0,120)                                                    # show glint mask faint red
    cv2.ellipse(vis,(int(cx),int(cy)),(int(ax[0]/2),int(ax[1]/2)),ang,0,360,(0,255,0),1)
    if c is not None: cv2.drawContours(vis,[c],-1,(255,0,255),2)               # new contour magenta
    cv2.putText(vis,f"frame {idx}  magenta=contour after glint-fill  green=ellipse  (red=glint mask)",
                (30,45),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,255),2)
    cv2.imwrite(f"{OUT}/deglint_{idx}.png",vis)
    print(f"frame {idx}: contour pts={len(c) if c is not None else 0}")
print("done")
