# Outline of the shadow on the white, from the eye-still averages, no hand-placed points: how much darker than the lit white around it, contours at several depths. -> detect/shadow_outline.npz
import numpy as np,cv2
from skimage.morphology import remove_small_objects
W=[];O={};BX={"low":(285,440,740,740),"high":(285,360,740,670)}
for n,(x0,y0,x1,y1) in BX.items():
    A=np.load(f"detect/stripe_{n}.npz")["A"].astype(np.float32);g=np.minimum(A,np.percentile(A[y0:y1,x0:x1],98));m=cv2.medianBlur(np.clip(g,0,255).astype(np.uint8),5).astype(np.float32);s=cv2.GaussianBlur(m,(0,0),1.5)
    lash=s<62;lash=remove_small_objects(lash,400);lash=cv2.morphologyEx(lash.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((25,25)));low=np.array([np.where(lash[y0:y1,x])[0].max()+y0 if lash[y0:y1,x].any() else y0 for x in range(960)]);low=cv2.GaussianBlur(low.astype(np.float32)[None],(0,0),4)[0]+6
    Y,X=np.mgrid[:1080,:960];ok=(Y>low[None])&(Y<y1)&(X>x0)&(X<x1)
    # lit white = bright envelope: high percentile in a wide window over the white only, smoothed
    v=np.where(ok,s,np.nan);yy=np.arange(y0,y1,8);xx=np.arange(x0,x1,8);E=np.full((len(yy),len(xx)),np.nan)
    for i,y in enumerate(yy):
        for j,x in enumerate(xx):
            w=v[max(y-35,0):y+36,max(x-45,0):x+46]
            if np.isfinite(w).sum()>500:E[i,j]=np.nanpercentile(w,85)
    e=np.where(np.isfinite(E),E,np.nanmedian(E)).astype(np.float32);e=cv2.GaussianBlur(e,(0,0),2.5);env=np.full(A.shape,np.nan,np.float32);env[y0:y1,x0:x1]=cv2.resize(e,(x1-x0,y1-y0),interpolation=3)
    d=np.where(ok,1-s/env,np.nan);O[n+"_dark"]=d.astype(np.float32);q=np.nan_to_num(d);print(n,"darkness pct 50/75/90/98:",np.nanpercentile(d[ok],[50,75,90,98]).round(3))
    z=2.05;c=cv2.createCLAHE(3,(8,8)).apply(np.clip(A*1.4,0,255).astype(np.uint8))[y0-60:y1,x0:x1];a=cv2.resize(cv2.cvtColor(c,8),None,fx=z,fy=z,interpolation=2);b=a.copy();h=cv2.applyColorMap((np.clip(q/.3,0,1)*255).astype(np.uint8),cv2.COLORMAP_INFERNO)[y0-60:y1,x0:x1];h=cv2.resize(h,None,fx=z,fy=z)
    for t,col in((.07,(255,200,80)),(.12,(80,200,255)),(.18,(80,80,255))):
        k=remove_small_objects(cv2.GaussianBlur(q,(0,0),1.5)>t,120).astype(np.uint8);O[f"{n}_{t}"]=k;big=cv2.resize(k[y0-60:y1,x0:x1].astype(np.float32),None,fx=z,fy=z,interpolation=1)>.5;cs,_=cv2.findContours(big.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE);cv2.drawContours(b,cs,-1,col,2,16)
    for i,(im,t) in enumerate(((a,"lid lower" if n=="low" else "lid higher"),(b,"outline: 7 / 12 / 18 % darker"),(h,"how dark (bright = darker shadow)"))):cv2.putText(im,t,(10,28),0,.75,(0,0,0),5,16);cv2.putText(im,t,(10,28),0,.75,(255,255,255),2,16)
    W.append(np.hstack([a,b,h]))
np.savez_compressed("detect/shadow_outline.npz",**O);w=max(x.shape[1] for x in W);cv2.imwrite("nets/shadow_outline.png",np.vstack([np.pad(x,((0,0),(0,w-x.shape[1]),(0,0))) for x in W]))
