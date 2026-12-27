import numpy as np,cv2
Z=np.load("detect/gaze_frames.npz");I=dict(zip(Z["f"].tolist(),Z["I"]));F=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/frames.npz")["pupil_full"]
x=[int(round(float(F[f][0]))) if np.isfinite(F[f][0]) else -1 for f in range(10020,10140)];print("pupil x 10020..",x);print("pupil y",[int(round(float(F[f][1]))) if np.isfinite(F[f][1]) else -1 for f in range(10020,10140)])
A=[f for f in range(10020,10140) if abs(F[f][0]-749)<3];B=[f for f in range(10020,10140) if abs(F[f][0]-829)<3];print(len(A),"frames straight,",len(B),"turned",B[:1],B[-1:])
def lidshift(f,r):    # lash/lid motion between frames, measured on the upper lid strip
    a=[cv2.GaussianBlur(I[k][0:330,1000:1680].astype(np.float32),(0,0),1.5) for k in(r,f)];return cv2.phaseCorrelate(a[0],a[1],cv2.createHanningWindow((680,330),5))
r=A[len(A)//2];print("lid motion turned vs straight:",[tuple(np.round(lidshift(f,r)[0],1).tolist())+(round(lidshift(f,r)[1],2),) for f in B[::max(len(B)//5,1)]]);M=lambda L:np.mean([I[f].astype(np.float32) for f in L],0)
a=M(A[:60]);b=M(B);np.savez_compressed("detect/gaze10020.npz",a=a,b=b,A=A,B=B);c=cv2.createCLAHE(3,(6,6));y0,y1,x0,x1=20,560,1000,1690;R=[]
for g,t in((a,"looking straight, %d frames"%len(A[:60])),(b,"turned, %d frames"%len(B))):q=cv2.cvtColor(cv2.resize(c.apply(np.clip(g*1.1,0,255).astype(np.uint8)[y0:y1,x0:x1]),None,fx=1.4,fy=1.4,interpolation=2),8);cv2.putText(q,t,(8,26),0,.8,(0,0,0),5,16);cv2.putText(q,t,(8,26),0,.8,(80,255,80),2,16);R.append(q)
cv2.imwrite("nets/eye_turns.png",np.hstack(R))
