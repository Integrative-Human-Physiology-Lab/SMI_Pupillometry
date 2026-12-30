# settle the carried lashes in frames 3..11 on their own ridge (max 12 px sideways, smooth), then write lines
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from f2c import *
J=json.load(open("detect/f2c.json"));mv={}
for g in range(42611,42620):
    a=cv2.GaussianBlur(np.log(np.minimum(im(g),170).astype(np.float32)+8),(0,0),1.6);b=cv2.GaussianBlur(np.log(np.minimum(im(g),170).astype(np.float32)+8),(0,0),14);N=nt(g);cost=(a-b)-1.*N
    for n,q in J[str(g)].items():
        p=settle(q,cost,w=12);k=min(len(p),len(q)*3);mv.setdefault(n,[]).append(round(float(np.hypot(*(p[-1]-np.array(q[-1])))),1));J[str(g)][n]=p[::3].round(2).tolist()
print("tip moved px, frames 3..11:",mv);json.dump(J,open("detect/f2d.json","w"));R=[];z=1.9
for g,y0 in((42611,560),(42612,480),(42615,460),(42618,460)):
    u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(g),170)),8)[y0:y0+240,340:787],None,fx=z,fy=z,interpolation=2);e=u.copy()
    for i,(m,q) in enumerate(J[str(g)].items()):k=((np.array(q)-[340,y0]+.5)*z).astype(np.int32);c=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[i*25,220,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(e,[k],0,c,1,16);cv2.putText(e,m,tuple(int(v) for v in k[-1]),0,.5,c,1,16)
    cv2.putText(u,"frame %d"%(g-42608),(8,26),0,.8,(80,255,255),2);R.append(np.hstack([u,e]))
cv2.imwrite("nets/chk.png",np.vstack(R))
