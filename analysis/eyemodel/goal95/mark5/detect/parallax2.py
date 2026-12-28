# lower lashes across the re-seat: global affine of the lower lid region, then block matching; what is left over = parallax + noise. Control pairs: same side of the re-seat
import numpy as np,cv2
Z=np.load("detect/parallax_frames.npz");I={int(f):cv2.medianBlur(np.minimum(i,200).astype(np.uint8),3) for f,i in zip(Z["f"],Z["I"])};f=sorted(I);print(f)
def pre(g):g=g.astype(np.float32);g=g-cv2.GaussianBlur(g,(0,0),20);return g/np.sqrt(cv2.GaussianBlur(g*g,(0,0),30)+9)
X0,X1,Y0,Y1=300,1640,760,1079;W=[]
def pair(a,b):
    A,B=pre(I[a]),pre(I[b]);s=cv2.SIFT_create(6000,contrastThreshold=.01);m=np.zeros_like(I[a]);m[Y0-120:Y1,X0:X1]=255;u=lambda x:np.clip(x*45+128,0,255).astype(np.uint8);k1,d1=s.detectAndCompute(u(A),m);k2,d2=s.detectAndCompute(u(B),m);g=[p for p,q in cv2.BFMatcher().knnMatch(d1,d2,2) if p.distance<.75*q.distance];P=np.float32([k1[x.queryIdx].pt for x in g]);Q=np.float32([k2[x.trainIdx].pt for x in g])
    M,i=cv2.estimateAffine2D(P,Q,ransacReprojThreshold=8);i=i.ravel()>0;r=Q-(P@M[:,:2].T+M[:,2]);sc=np.sqrt(abs(np.linalg.det(M[:,:2])));c=np.array([950,900]);print(a,b,"matches",len(g),"kept",i.sum(),"| shift at the middle",(M[:,:2]@c+M[:,2]-c).round(1),"scale %.3f turn %.1f deg | left over sd x %.1f y %.1f px"%(sc,np.degrees(np.arctan2(M[1,0],M[0,0])),*r[i].std(0)))
    return P[i],Q[i],r[i],M
for a,b in((10786,11797),(14810,15765),(15765,19796),(11797,15765),(11797,14810),(11797,19796),(10786,15765)):
    try:P,Q,r,M=pair(a,b)
    except Exception as e:print(a,b,"failed",str(e)[:60]);continue
    if (a,b) in((14810,15765),(11797,15765)):
        for f_,pp,rr in((a,P,r),(b,Q,None)):
            im=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(I[f_]),8)
            for n,(x,y) in enumerate(pp):
                cv2.circle(im,(int(x),int(y)),4,(80,255,255),1,16)
                if rr is not None:cv2.line(im,(int(x),int(y)),(int(x+4*rr[n,0]),int(y+4*rr[n,1])),(80,80,255),2,16)
            cv2.putText(im,str(f_),(320,790),0,1.2,(80,255,255),3);W.append(im[Y0-10:Y1,X0:X1])
h=min(len(W),4);cv2.imwrite("nets/chk.png",cv2.resize(np.vstack([np.hstack(W[i:i+2]) for i in range(0,h,2)]),None,fx=.7,fy=.7,interpolation=3)) if W else None
