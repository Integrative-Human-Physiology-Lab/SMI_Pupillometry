import numpy as np,cv2,glob
cl=cv2.createCLAHE(3.0,(5,5));R=[]
for p in sorted(glob.glob("vid/w*.npy"),key=lambda s:int(s.split("w")[-1][:-4])):
    a=np.load(p,mmap_mode="r");ix=np.linspace(0,len(a)-1,9).astype(int);r=[]
    for i in ix:
        q=cl.apply(np.clip((np.minimum(np.array(a[i]).astype(float),190)-15)/175*255,0,255).astype(np.uint8));q=cv2.resize(q,(222,240));cv2.putText(q,str(int(p.split("w")[-1][:-4])+i),(4,16),0,.5,255,1);r.append(q)
    R.append(np.hstack(r))
cv2.imwrite("mont.png",np.vstack(R))
