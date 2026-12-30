import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
f=42609;X=(500,790,787,990);z=4.4;T=[tuple(map(float,a.split(","))) for a in sys.argv[1:]]
a=cv2.cvtColor(cv2.createCLAHE(4,(8,8)).apply(np.minimum(im(f),170)),8);n=cv2.cvtColor(np.clip(255*(cv2.imread(f"v/lashnet/{f}.png",0)/255.)**.6,0,255).astype(np.uint8),8);R=[]
for p in(a,n):
    u=cv2.resize(p[X[1]:X[3],X[0]:X[2]],None,fx=z,fy=z,interpolation=2)
    for g in range(520,787,40):cv2.putText(u,str(g),(int((g-X[0])*z),12),0,.42,(80,255,255),1,16);cv2.line(u,(int((g-X[0]+.5)*z),16),(int((g-X[0]+.5)*z),22),(80,255,255),1)
    for g in range(800,990,20):cv2.putText(u,str(g),(2,int((g-X[1])*z)+4),0,.42,(80,255,255),1,16)
    R.append(u)
cv2.imwrite("nets/chk.png",np.vstack(R))
