import sys,re,cv2,numpy as np
src=open("C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95_raters/rt_frames.py",encoding="utf8").read()
RAW=re.search(r'RAW\s*=\s*r?"([^"]+)"',src).group(1);v=RAW+"LEFT_BN_070622V0215_20780207_165810.mp4";print(v)
cap=cv2.VideoCapture(v);print(cap.get(5),cap.get(7),cap.get(3),cap.get(4));A,B=48095,49379;f=0;out=[]
while f<A: 
    if not cap.grab(): break
    f+=1
while f<=B:
    ok,im=cap.read()
    if not ok: break
    out.append(im[:,:,0] if im.ndim==3 else im);f+=1
out=np.array(out);print(out.shape,f);np.save("vid/clip.npy",out)
