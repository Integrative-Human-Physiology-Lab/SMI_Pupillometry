# How far the lashes move against the eye from frame to frame in clip 2 (where does averaging with the eye held still make sense?), and how much sharpness the average costs
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
import numpy as np,cv2
HR=json.load(open("detect/hairs.json"));Z=np.load("detect/eyeavg.npz",allow_pickle=True);print({k:Z[k].shape for k in Z.files})
f=sorted(HR,key=int);mid=lambda k:np.mean([np.array(HR[k][h][0])[-1] for h in "BCD"],0)
print("lash position (raw px) and step to the next frame:")
for a,b in zip(f[:-1],f[1:]):
    if int(b)-int(a)==1:d=mid(b)-mid(a);print(int(a)-42608,"->",int(b)-42608,"%.0f px"%np.hypot(*d),end=" | ")
print()
