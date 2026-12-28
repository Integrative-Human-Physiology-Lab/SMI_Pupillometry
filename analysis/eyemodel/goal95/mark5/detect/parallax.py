# headset slip as a second viewpoint: size of the parallax, and matched open frames before / after the re-seat (~7.5 min)
import numpy as np,cv2
F,z=4764.,70.
for nm,T in(("slip clip 5 -> 1, 10 px",10/66),("re-seat 70,150 px",np.hypot(70,150)/66)):print(nm,"= %.2f mm sideways ->"%T,"tip against root for height difference 3 mm: %.1f px; 1 mm height = %.2f px"%(F*T*3/z**2,F*T/z**2))
Z=np.load("fullrec/frames.npz",allow_pickle=True);O,P,G=Z["openness"],Z["pupil_full"],Z["glint_mid_full"]
for a in range(10200,17400,300):
    s=slice(a,a+300);print("%.2f min"%(a/1800),"pupil",np.nanmedian(P[s],0).round(),"reflections %.0f%%"%(100*np.isfinite(G[s,0]).mean()),"lid %.2f"%np.nanmedian(O[s]))
c=cv2.VideoCapture("C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622V0215_20780207_165810.mp4");want=[]
for m in(6.0,6.6,7.1,8.2,8.8,9.6,11.0,20.0):
    a=int(m*1800);k=np.arange(a-200,a+200);g=k[(np.nan_to_num(O[k])>.85)];want.append(int(g[len(g)//2]) if len(g) else a)
I={};i=0
while i<=max(want):
    if not c.grab():break
    if i in want:I[i]=cv2.cvtColor(c.retrieve()[1],6)
    i+=1
W=[]
for f in want:q=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(np.minimum(I[f],200).astype(np.uint8)),8)[:,235:1690];cv2.putText(q,"%.2f min  f%d"%(f/1800,f),(20,60),0,1.6,(80,255,255),4);W.append(cv2.resize(q,None,fx=.33,fy=.33,interpolation=3))
np.savez("goal95/centreline/mark5/detect/parallax_frames.npz",f=want,I=np.stack([I[f] for f in want]));cv2.imwrite("goal95/centreline/mark5/nets/chk.png",np.vstack([np.hstack(W[:4]),np.hstack(W[4:])]))
