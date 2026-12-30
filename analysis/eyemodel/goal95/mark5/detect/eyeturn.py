# eye movement 28,29,41,42 vs 30/40 from the lower iris/pupil only (below the lashes): template matching of several patches
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
hp=lambda f:cv2.GaussianBlur(im(42608+f).astype(np.float32),(0,0),2)
ref=hp(30);B=[(230,780,190,90),(260,760,200,70),(180,820,200,90),(290,740,180,70)]
for f in(27,28,29,31,35,40,41,42):
    a=hp(f);o=[]
    for x,y,w,h in B:
        t=ref[y:y+h,x:x+w];m=110;X0=max(0,x-m);Y0=max(0,y-m);r=cv2.matchTemplate(a[Y0:y+h+m,X0:x+w+m],t,cv2.TM_CCOEFF_NORMED);_,s,_,p=cv2.minMaxLoc(r);o.append((p[0]+X0-x,p[1]+Y0-y,round(s,2)))
    print("frame",f,"patch moves from 30 (dx,dy,match):",o)
z=[]
for f in(28,30,41):
    u=cv2.cvtColor(np.clip((hp(f)[640:1010,60:700]-20)/130*255,0,255).astype(np.uint8),8)
    for x,y,w,h in B:cv2.rectangle(u,(x-60,y-640),(x-60+w,y-640+h),(80,255,255),1)
    cv2.putText(u,"frame %d"%f,(6,20),0,.6,(80,255,255),2);z.append(u)
cv2.imwrite("nets/chk.png",np.hstack(z))
