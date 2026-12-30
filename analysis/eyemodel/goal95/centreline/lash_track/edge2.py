import numpy as np,cv2
m=np.load("_edge42966.npy");x0,y0,x1,y1=360,290,785,650;s=2.7
u=cv2.createCLAHE(2,(8,8)).apply((np.clip(m,0,190)/190*255).astype(np.uint8))[y0:y1,x0:x1];z=cv2.cvtColor(cv2.resize(u,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
q=z.copy()
P=np.array([(405,335),(450,345),(500,375),(540,400),(580,425),(620,455),(670,490),(720,525)],float);Q=np.array([(400,405),(440,418),(475,435),(505,460),(540,490),(585,507),(625,520),(660,560),(700,600),(745,640)],float)
from scipy.interpolate import make_interp_spline as sp
def dots(L,c,t):
    k=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))];f=sp(k,L,k=2)
    for d in np.arange(0,k[-1],9):cv2.circle(q,tuple(int(v) for v in (f(d)-[x0,y0])*s),4,c,-1,16)
    a=tuple(int(v) for v in (L[-1]-[x0,y0])*s+np.array([-6,-34] if t=="P" else [-60,0]));cv2.circle(q,a,27,(20,20,20),-1,16);cv2.circle(q,a,27,c,3,16);cv2.putText(q,t,(a[0]-12,a[1]+13),0,1.2,c,3,16)
dots(P,(60,216,255),"P");dots(Q,(255,230,120),"Q")
bar=lambda t:cv2.putText(np.full((64,z.shape[1],3),24,np.uint8),t,(16,43),0,.95,(255,255,255),2,16)
cv2.imwrite("ask_rootline.png",np.vstack([bar("Lid high, clean picture"),z,bar("Lashes grow from: P, Q or neither?"),q]))
