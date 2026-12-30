import lash_strip as S,pickle,numpy as np,cv2
RR=pickle.load(open(S.K.OUT+"strip.pkl","rb"));T={}
for c,t,nm,o in RR:
    if nm!="full" or c==3:continue
    F=[f for q,f in S.FR if q==c];print("clip",c)
    for dr in(-1,1):
        r=[]
        for i in range(1,9):
            j=t+dr*i
            if 0<=j<len(F):f=F[j];on=S.online(f,o[f][0]);r.append("%+d px: %.2f (%d lines)"%(S.H[f]-S.H[F[j-dr]],on.mean(),len(S.C[f])))
        print("  "+("back   " if dr<0 else "forward")," | ".join(r))
c=2;o=[q[3] for q in RR if q[0]==2 and q[2]=="full"][0];F=[f for q,f in S.FR if q==2];t=49;R=[]
for i in(0,-1,-2,-3,-4,-5):
    f=F[t+i];im=cv2.cvtColor(cv2.createCLAHE(3.,(8,8)).apply(cv2.imread(f"f/{f}.png",0)),8)[:,:787];b=im.copy()
    for k,q in enumerate(o[f][0]):cv2.polylines(b,[S.K.toxy(f,q).round().astype(int)],False,tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(k*47)%180,200,255]]]),cv2.COLOR_HSV2BGR)[0,0]),2,cv2.LINE_AA)
    y=int(np.clip(S.H[f]-130,0,1080-400));R.append(np.hstack([im[y:y+400],b[y:y+400]]));cv2.putText(R[-1],"%d frames from the low lid"%abs(i),(8,26),0,.8,(255,255,255),2)
cv2.imwrite(S.K.OUT+"where.png",np.vstack([np.hstack(R[k:k+2]) for k in(0,2,4)]))
