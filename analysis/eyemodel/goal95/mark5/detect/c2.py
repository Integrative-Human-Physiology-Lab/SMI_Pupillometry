# clip 2 near 42625: soft vertical shadow lines on the white, right of the bright patch
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
X=(400,470,640,700);R=[]
def flat(f):
    a=np.minimum(im(f),200).astype(np.float32);a=cv2.medianBlur(a.astype(np.uint8),5).astype(np.float32);l=np.log(a+10);return cv2.GaussianBlur(l,(0,0),2)-cv2.GaussianBlur(l,(0,0),18)
for f in(42617,42621,42623,42625,42627,42630,42635):
    g=flat(f)
    if f in(42621,42625,42630):
        v=g[X[1]:X[3],X[0]:X[2]];z=cv2.resize(np.uint8(np.clip((v+.06)/.12*255,0,255)),None,fx=3.6,fy=3.6,interpolation=2);r=cv2.createCLAHE(3,(4,4)).apply(cv2.resize(np.minimum(im(f),200)[X[1]:X[3],X[0]:X[2]],None,fx=3.6,fy=3.6,interpolation=2))
        for q in(z,r):
            for x in range(420,640,20):cv2.putText(q,str(x),(int((x-X[0])*3.6)-14,822),0,.4,255,1);cv2.line(q,(int((x-X[0])*3.6),800),(int((x-X[0])*3.6),806),255,1)
        cv2.putText(r,str(f),(8,26),0,.8,255,2);R.append(np.hstack([r,z]))
    o=[]
    for y0,y1 in((500,540),(540,580),(580,620),(620,660)):
        p=g[y0:y1,400:640].mean(0);from_=[int(400+i) for i in range(3,237) if p[i]==p[max(0,i-8):i+9].min() and p[i]<-.006];o.append([(x,round(float(-100*p[x-400]),1)) for x in from_])
    print(f,*["\n   y%d %s"%(y,k) for y,k in zip((520,560,600,640),o)])
cv2.imwrite("nets/chk.png",np.hstack(R[1:2]))
