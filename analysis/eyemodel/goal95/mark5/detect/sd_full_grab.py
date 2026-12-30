# full-resolution crops around the pupil: clip 2 frames 12-18 and up to 140 lit frames per target gaze, read in order from the raw video (read only)
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_iris2 import *
TG=[42620,42621,42622,42623,42624,42625,42626];need=set(TG);C={}
for f in TG:
    t=edge(np.asarray(Q[f]).astype(np.float32),P[f]/4);i=np.arange(N);c=np.where((np.hypot(P[:,0]/4-t[0],P[:,1]/4-t[1])<5)&(OP>OP[f]+.04)&(np.abs(i-f)>1500))[0];c=c[np.linspace(0,len(c)-1,min(140,len(c))).astype(int)];C[f]=c;need|=set(c.tolist());print(f,np.round(t,1),len(c),flush=True)
V="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622V0215_20780207_165810.mp4";v=cv2.VideoCapture(V);X0,Y0,W,H=380,110,800,800;I=[];K=[];m=max(need)
for f in range(m+1):
    if not v.grab():print("ended at",f);break
    if f in need:g=v.retrieve()[1];g=g[:,:,1] if g.ndim==3 else g;I.append(g[Y0:Y0+H,X0:X0+W].copy());K.append(f)
I=np.array(I);K=np.array(K);j=int(np.where(K==42624)[0][0]);q=cv2.resize(I[j],None,fx=.25,fy=.25,interpolation=3);a=np.asarray(Q[42624])[int(Y0/4):int(Y0/4)+200,X0//4:X0//4+200];print("frame index check, correlation with the quarter copy: %.4f"%np.corrcoef(q[:198,:].ravel(),a[:198,:].ravel())[0,1])
np.savez("detect/sd_full.npz",I=I,K=K,x0=X0,y0=Y0,**{f"c{f}":C[f] for f in TG});print(len(K),"frames saved")
