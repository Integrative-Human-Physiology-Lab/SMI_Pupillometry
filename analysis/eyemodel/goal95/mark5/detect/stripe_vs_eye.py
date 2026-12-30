# do the stripes S1-S4 move with the eye (iris patches) or not? all relative to frame 11
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
S=json.load(open("detect/stripes2.json"));hp=lambda f:cv2.GaussianBlur(im(42608+f).astype(np.float32),(0,0),2)
g3=lambda f:cv2.GaussianBlur(im(42608+f).astype(np.float32),(0,0),1.2)-cv2.GaussianBlur(im(42608+f).astype(np.float32),(0,0),7)
ref=hp(11);B=[(60,590,200,240),(100,570,170,230),(60,620,170,200)]
def near_(P,Q):
    d=np.linalg.norm(P[:,None]-Q[None],axis=2);return d
for f in(8,9,10,13,14,15,16,17):
    a=hp(f);E=[]
    for x,y,w,h in B:
        m=130;X0=max(0,x-m);Y0=max(0,y-m);r=cv2.matchTemplate(a[Y0:y+h+m,X0:x+w+m],ref[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED);_,s,_,p=cv2.minMaxLoc(r);E.append((p[0]+X0-x,p[1]+Y0-y,round(s,2)))
    e=np.median(np.array(E)[:,:2],0);o=[]
    for k,v in S.items():
        P=np.array(v["11"],float)+e;Q=np.array(v[str(f)],float)      # stripe carried with the eye; sideways miss from the extended line of the real stripe
        c=Q.mean(0);u=np.linalg.svd(Q-c)[2][0];n=np.array([-u[1],u[0]]);n*=np.sign(n[0]);o.append(round(float(np.mean((P-c)@n)),0))
    print("frame",f,"eye moved",e.tolist(),"patches",E,"| if stripes rode on the eye, sideways miss px",dict(zip(S,o)),"| stripe-centre move",[ (np.mean(v[str(f)],0)-np.mean(v["11"],0)).round().tolist() for v in S.values()])
