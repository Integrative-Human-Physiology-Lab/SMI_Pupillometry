import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
f=42610;X=(400,640,787,900);z=3.6;C=json.load(open("detect/chain2.json"))[str(f)];ID=[64,65,66,70,68,71,72]
a=cv2.cvtColor(cv2.createCLAHE(4,(8,8)).apply(np.minimum(im(f),170)),8);n=cv2.cvtColor(np.clip(255*(cv2.imread(f"v/lashnet/{f}.png",0)/255.)**.5,0,255).astype(np.uint8),8);R=[]
for j,p in enumerate((a,n)):
    u=cv2.resize(p[X[1]:X[3],X[0]:X[2]],None,fx=z,fy=z,interpolation=2)
    if j:
        for i,q in zip(ID,C):k=((np.array(q)-X[:2]+.5)*z).astype(np.int32);cv2.polylines(u,[k],0,(40,170,255),1,16);cv2.putText(u,str(i),tuple(int(v) for v in k[-1]),0,.5,(40,170,255),1,16)
    for g in range(420,787,40):cv2.putText(u,str(g),(int((g-X[0])*z),12),0,.42,(80,255,255),1,16);cv2.line(u,(int((g-X[0]+.5)*z),16),(int((g-X[0]+.5)*z),22),(80,255,255),1)
    for g in range(660,900,20):cv2.putText(u,str(g),(2,int((g-X[1])*z)+4),0,.42,(80,255,255),1,16)
    R.append(u)
cv2.imwrite("nets/chk.png",np.vstack(R))
