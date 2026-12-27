import sys;sys.path.insert(0,"detect")
from area_fit import *
W=[]
for f in FR:
    g=cv2.createCLAHE(3,(8,8)).apply(np.clip(cv2.imread(f"f/{f}.png",0).astype(float)*1.4,0,255).astype(np.uint8))[Y0:Y1,X0:X1];b=cv2.cvtColor(g,8);m=cv2.resize(OB[f]["ok"].astype(np.uint8),(X1-X0,Y1-Y0),interpolation=0)>0;b[~m]=(b[~m]*.35).astype(np.uint8)
    y=np.zeros(OB[f]["ok"].shape,np.float32);y[OB[f]["ok"]]=OB[f]["y"];y=cv2.resize(np.clip(128+y*900,0,255).astype(np.uint8),(X1-X0,Y1-Y0),interpolation=0);W.append(np.vstack([b,cv2.cvtColor(y,8)]))
cv2.imwrite("nets/chk.png",np.hstack(W))
