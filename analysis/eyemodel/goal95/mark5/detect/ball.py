# ball centre and size from the eye-turn clips: spots on the white (vessels) are tracked while the eye turns; sideways step of a spot = scale x its depth in front of the turning centre x turn
import json,numpy as np,cv2
Z=np.load("detect/gaze_frames.npz");F=Z["f"].tolist();I=dict(zip(F,Z["I"]));PO=json.load(open("detect/gaze_pose.json"));print(Z["I"].shape)
for a,b in((10020,10140),(31060,31180)):
    x=np.array([(PO[str(f)].get("gaze") or [np.nan]*2)[0] for f in range(a,b)]);print(a,"turn min %.1f at %d, max %.1f at %d"%(np.nanmin(x),a+int(np.nanargmin(x)),np.nanmax(x),a+int(np.nanargmax(x))),np.round(x[::8],1).tolist())
lk=dict(winSize=(31,31),maxLevel=3,criteria=(3,40,.005));cl=cv2.createCLAHE(3,(8,8));pre=lambda f:cl.apply(np.minimum(I[f],190).astype(np.uint8))
T=[]
for a,b in((10020,10140),(31060,31180)):
    x=np.array([(PO[str(f)].get("gaze") or [np.nan]*2)[0] for f in range(a,b)]);i0,i1=sorted((int(np.nanargmin(x)),int(np.nanargmax(x))));f0,f1=a+i0,a+i1
    p=cv2.goodFeaturesToTrack(pre(f0),4000,.004,7,blockSize=9);q=p.copy();ok=np.ones(len(p),bool)
    for f in range(f0,f1):
        n,s,_=cv2.calcOpticalFlowPyrLK(pre(f),pre(f+1),q,None,**lk);r,s2,_=cv2.calcOpticalFlowPyrLK(pre(f+1),pre(f),n,None,**lk);ok&=(s[:,0]>0)&(s2[:,0]>0)&(np.hypot(*(r-q)[:,0].T)<.7);q=n
    P=p[ok][:,0];D=q[ok][:,0]-P;print("frames",f0,"->",f1,"turn %.1f"%(x[i1]-x[i0]),"tracked",ok.sum());np.savez(f"detect/ball_{a}.npz",P=P,D=D,f0=f0,f1=f1)
    im=cv2.cvtColor(pre(f0),8)
    for u,d in zip(P,D):cv2.arrowedLine(im,tuple(int(v) for v in u),tuple(int(v) for v in u+d),(80,255,255) if np.hypot(*d)>8 else (255,120,80),1,16,tipLength=.2)
    T.append(np.hstack([im,cv2.cvtColor(pre(f1),8)]))
cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(T),None,fx=.5,fy=.5,interpolation=3))
