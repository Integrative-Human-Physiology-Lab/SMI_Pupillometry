import numpy as np,cv2
Z=np.load("detect/parallax_frames.npz");I={int(f):i for f,i in zip(Z["f"],Z["I"])};c=cv2.createCLAHE(3,(8,8));e=lambda f:cv2.cvtColor(c.apply(np.minimum(cv2.medianBlur(I[f],3),200).astype(np.uint8)),8)
A,B=e(11797),e(15765);R=[]
for x0 in(300,740,1180):
    a=A[770:1000,x0:x0+460];b=B[770+110:770+110+200,x0+82:x0+82+460];b=cv2.copyMakeBorder(b,0,230-b.shape[0],0,460-b.shape[1],cv2.BORDER_CONSTANT)
    for im,t in((a,"before"),(b,"after")):
        im=cv2.resize(im,None,fx=2.1,fy=2.1,interpolation=2)
        for k in range(0,460,50):cv2.putText(im,str(x0+k),(int(k*2.1),12),0,.42,(80,255,255),1);cv2.line(im,(int(k*2.1),14),(int(k*2.1),20),(80,255,255),1)
        for k in range(30,230,40):cv2.putText(im,str(770+k),(0,int(k*2.1)),0,.42,(80,255,255),1)
        cv2.putText(im,t,(850,470),0,.6,(80,80,255),2);R.append(im)
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[i:i+2]) for i in(0,2,4)]))
