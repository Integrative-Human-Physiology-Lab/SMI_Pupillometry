import numpy as np,cv2
z=np.load("../ev_1.npz")["56275"];np.save("_x56275.npy",z)
cl=cv2.createCLAHE(2,(8,8));R=[]
for f in range(56290,56298):
    u=np.clip(z[f-56275].astype(np.float32),0,195)/195*255;u=cl.apply(u.astype(np.uint8))[330:780,1250:1690]
    q=cv2.cvtColor(cv2.resize(u,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
    for t in range(1300,1690,50):cv2.putText(q,str(t),((t-1250)*2,16),0,.5,(0,255,255),1)
    for t in range(350,780,50):cv2.putText(q,str(t),(0,(t-330)*2),0,.5,(0,255,255),1)
    cv2.putText(q,str(f),(700,60),0,1,(0,255,0),2);R.append(q)
cv2.imwrite("x0.png",np.vstack([np.hstack(R[1:4]),np.hstack(R[4:7])]))
