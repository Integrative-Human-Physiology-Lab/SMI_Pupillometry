# read the gaze candidates out of the raw video, in order (seeking is unreliable on these files); LOCAL only
import re,numpy as np,cv2
V="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622V0215_20780207_165810.mp4"
W=[(35650,35770),(720,840),(10020,10140),(1860,1980),(31060,31180)];need={f for a,b in W for f in range(a,b)};O={}
c=cv2.VideoCapture(V);f=0
while f<max(need)+1:
    if not c.grab():print("video ended at",f);break
    if f in need:g=c.retrieve()[1];O[f]=g[:,:,1] if g.ndim==3 else g
    f+=1
np.savez_compressed("detect/gaze_frames.npz",f=np.array(sorted(O)),I=np.array([O[k] for k in sorted(O)]));print(len(O),"frames")
P=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/frames.npz")["pupil_full"];R=[]
for a,b in W:
    r=[]
    for k in np.linspace(a,b-1,6).astype(int):
        if k not in O:continue
        g=cv2.resize(O[k][:,200:1700],None,fx=.32,fy=.32,interpolation=3);g=cv2.cvtColor(cv2.createCLAHE(2,(6,6)).apply(g),8);cv2.putText(g,"%d x%.0f"%(k,P[k][0]),(5,16),0,.5,(80,255,80),1,16);r.append(g)
    if len(r)==6:R.append(np.hstack(r))
cv2.imwrite("nets/chk.png",np.vstack(R))
