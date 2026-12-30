import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
import json
A={k:np.array(v) for k,v in json.load(open("detect/f2c.json"))["42610"].items()};B={str(l["line"]):np.array(l["pts"])-[900,0] for l in json.load(open("lines.json"))["lines"] if l.get("view")=="clip2_f19"}
g,o,y,w=(120,230,120),(255,190,90),(80,220,255),(255,255,255);z=2.7;W,H=330,235
def panel(f,x0,y0,L,draw):
    u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),8)[y0:y0+H,x0:x0+W],None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC)
    if draw:
        for n,q,c in L:
            q=((q-[x0,y0]+.5)*z).astype(np.int32);cv2.polylines(u,[q],0,c,2,16);k=q[len(q)*2//3]+[10,0];cv2.putText(u,n,tuple(int(v) for v in k),0,.85,(0,0,0),5,16);cv2.putText(u,n,tuple(int(v) for v in k),0,.85,c,2,16)
    cv2.rectangle(u,(0,0),(150,38),(0,0,0),-1);cv2.putText(u,"frame %d"%f,(8,28),0,.9,w,2,16);return u
a=(2,int(A["64"][:,0].mean())-60,int(A["66"][:,1].mean())-125,[("64",A["64"],g),("65",A["65"],o),("66",A["66"],y)])
b=(19,int(B["35"][:,0].mean())-60,int(B["37"][:,1].mean())-125,[("35",B["35"],g),("36",B["36"],o),("37?",B["37"],y),("38?",B["38"],y)])
s=np.full((int(H*z),10,3),255,np.uint8);r=[np.hstack([panel(*a,d),s,panel(*b,d)]) for d in(0,1)];cv2.imwrite("nets/compare_2_19.png",np.vstack([r[0],np.full((10,r[0].shape[1],3),255,np.uint8),r[1]]))
