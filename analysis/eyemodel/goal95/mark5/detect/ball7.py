# independent check of the ball centre: PUPIL shape against place (inner dark disc, not the iris rim). Facing the camera = rounder; width/height falls as the eye turns sideways
import json,numpy as np,cv2,sys
from scipy.optimize import least_squares
Z=np.load("detect/gaze_frames.npz");F=Z["f"].tolist();I=Z["I"];g=json.load(open("geom.json"));O=[]
for f,a in zip(F,I):
    b=cv2.medianBlur(np.minimum(a,190).astype(np.uint8),7);b[:,:240]=255;b[:,1680:]=255;m=cv2.morphologyEx((b<34).astype(np.uint8),cv2.MORPH_OPEN,np.ones((25,25)));k,L,S,_=cv2.connectedComponentsWithStats(m)
    if k<2:continue
    i=1+int(S[1:,4].argmax());c=max(cv2.findContours((L==i).astype(np.uint8),0,1)[0],key=len);h=cv2.convexHull(c)
    if S[i,2]<200 or cv2.contourArea(h)<.75*np.pi/4*S[i,2]*S[i,3]:continue
    (x,y),(w1,w2),t=cv2.fitEllipse(h);e=cv2.contourArea(h)/(np.pi/4*w1*w2);t=np.radians(t);A=np.diag([(w1/2)**2,(w2/2)**2]);Rm=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]);M=Rm@A@Rm.T
    if abs(e-1)<.02:O.append((f,x,y,np.sqrt(M[0,0]),np.sqrt(M[1,1])))
O=np.array(O);q=O[:,3]/O[:,4];b=np.round(O[:,1]/40)*40;print("pupils",len(O));B=[]
for v in np.unique(b):
    s=b==v
    if s.sum()>=4:B.append((np.median(O[s,1]),np.median(q[s]),s.sum()));print("pupil x %4.0f: n %3d width/height %.3f +- %.3f, width %.0f"%(B[-1][0],s.sum(),B[-1][1],q[s].std(),np.median(O[s,3])))
B=np.array(B);th=np.radians(np.linspace(-45,45,1801));F0,D=g["F"],83.
def cur(c,k,DL):
    l=[F0*(DL*np.sin(th)+s*2*np.cos(th))/(D-DL*np.cos(th)+s*2*np.sin(th)) for s in(-1,1)];hh=F0*2/(D-DL*np.cos(th));return c+(l[0]+l[1])/2,k*(l[1]-l[0])/2/hh
for DL in(9.9,12):
    f_=lambda p,B:np.interp(B[:,0],*cur(p[0],p[1],DL))-B[:,1];z=lambda B:min((least_squares(f_,[c,1],args=(B,),x_scale=[50,.02],loss="soft_l1",f_scale=.01) for c in(780,950)),key=lambda r:r.cost)
    r=z(B);print("pupil depth",DL,"| centre x %.0f, own roundness %.3f, rms %.4f"%(*r.x,np.sqrt(np.mean(f_(r.x,B)**2))),"| one place left out:",sorted(round(z(np.delete(B,i,0)).x[0]) for i in range(len(B))));print("   page's 790: rms %.4f"%min(np.sqrt(np.mean(f_([790,k],B)**2)) for k in np.arange(.9,1.15,.005)))
