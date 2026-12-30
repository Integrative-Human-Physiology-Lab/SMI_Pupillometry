import sys,json;sys.path[:0]=["D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/code",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,fr_pose as P,globe_edge as E
g=E.g;pj=lambda X:E.proj(np.atleast_2d(X))[0]+[900,0]
C2=json.load(open("detect/clip2_pose.json"));k=list(C2)[:3];print("clip2_pose",{q:str(C2[q])[:330] for q in k})
Z=np.load("fullrec/x.npz") if 0 else np.load("../../../fullrec/frames.npz",allow_pickle=True)
print("frame | pupil centre raw | limbus centre (fr_pose table) | middle reflection")
for f in(10040,10070,10095,31063,31102,42609,42613,42618,42640,42960,43000,50009,50040,63460,63490,63525):print(f,Z["pupil_full"][f].round(0),(round(float(P.LX[f]),0),round(float(P.LY[f]),0)),Z["glint_mid_full"][f].round(0))
import inspect;s=inspect.getsource(P);i=s.find("def pose");print(s[:1800]);print(s[i:i+3500])
