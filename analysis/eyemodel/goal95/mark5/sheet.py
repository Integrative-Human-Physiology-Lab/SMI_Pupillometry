import views as V,cv2,numpy as np,time
K=["who","flow","rgb","bgmax","dark","dmin","deep","contour"]
for f in(49993,50006,42961):
    T=[]
    for k in["raw"]+K:
        t=time.time();a=V.make(k,f);a=np.zeros((1080,960,3),np.uint8) if a is None else a;a=a if a.ndim==3 else cv2.cvtColor(a,8);a=cv2.resize(a[270:830,230:830],(560,522));cv2.putText(a,f"{k} {f} {time.time()-t:.1f}s",(8,24),0,.7,(80,255,255),2);T.append(a)
    cv2.imwrite(f"sheet_{f}.png",np.vstack([np.hstack(T[i:i+3]) for i in(0,3,6)]))
