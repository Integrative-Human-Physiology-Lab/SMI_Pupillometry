# number the bright holes in the shadow and letter the bright gaps in the clump, frame 42615
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
f=42615;a=cv2.medianBlur(np.minimum(im(f),200),5).astype(np.float32);l=np.log(a+10)
SH=np.array([(300,545),(300,470),(330,440),(345,500),(372,530),(420,520),(400,570),(372,625),(320,660),(295,620)],np.int32);CP=np.array([(355,425),(400,440),(470,455),(540,490),(600,560),(600,585),(540,580),(470,550),(425,515),(385,460)],np.int32)
def bl(poly,s,b,t,amin,amax):
    d=cv2.GaussianBlur(l,(0,0),s)-cv2.GaussianBlur(l,(0,0),b);m=np.zeros(l.shape,np.uint8);cv2.fillPoly(m,[poly],1);z=((d>t)&(m>0)&(cv2.dilate((im(f)>195).astype(np.uint8),np.ones((5,5)))==0)).astype(np.uint8);n,L,st,c=cv2.connectedComponentsWithStats(z,connectivity=4);o=[]
    for i in range(1,n):
        if amin<st[i,4]<amax:q=max(cv2.findContours((L==i).astype(np.uint8),0,1)[0],key=cv2.contourArea)[:,0];o.append((float(d[L==i].mean()),c[i],cv2.approxPolyDP(q,.8,True)[:,0] if len(q)>5 else q))
    return sorted(o,key=lambda t:t[1][0])
H=bl(SH,2.2,11,.012,60,3000);G=bl(CP,1.3,7,.02,35,1500);print(len(H),len(G))
X=(240,370,640,690);z=3.4;u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8)[X[1]:X[3],X[0]:X[2]],None,fx=z,fy=z,interpolation=2);e=u.copy();M=[]
for S,N,c in((H,"123456789",(240,140,255)),(G,"abcdefghijklmnop",(80,255,255))):
    for (s,cc,q),n in zip(S,N):k=((q-X[:2]+.5)*z).astype(np.int32);cv2.polylines(e,[k],1,c,2,16);cv2.putText(e,n,tuple(int(v) for v in (cc-X[:2])*z),0,.9,c,2,16);M.append(dict(frame=f,pts=(q.astype(float)+[900,0]).tolist(),closed=True,label=n));print(n,cc.round(),len(q),round(s,3))
json.dump(dict(marks=M),open("detect/gaps_ptr.json","w"));cv2.imwrite("nets/chk.png",np.hstack([u,e]))
