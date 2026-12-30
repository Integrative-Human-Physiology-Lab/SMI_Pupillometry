# how far does the eye move within clip 5, and how far does the lid? pupil track, picture match of the white (with / without the part fixed to the camera), lid border from the page's lid data or the bright-skin edge
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_v2 import *
FR=list(range(42701,42727));G={f:cv2.imread(f"f/{f}.png",0)[:,:787] for f in FR}
b=lambda g,s:cv2.GaussianBlur(cv2.medianBlur(g,5).astype(np.float32),(0,0),s)
U=up(np.load("detect/sd_lit5b.npz")["L"])
def tex(g):z=b(g,1.5);return (z-cv2.GaussianBlur(z,(0,0),12))
def sh(A,B,y0,y1,x0,x1,m=30):
    T=A[y0:y1,x0:x1];R=cv2.matchTemplate(B[y0-m:y1+m,x0-m:x1+m],T,cv2.TM_CCOEFF_NORMED);_,v,_,(x,y)=cv2.minMaxLoc(R);return x-m,y-m,v,R[m,m]
Tm={f:tex(G[f]) for f in FR};fix=np.median(np.stack([Tm[f] for f in FR]),0)
print("frame | pupil x,y raw | openness | white match x,y,r (r at 0) | iris/limbus side match | skin edge y at x 500,600,700")
for f in FR:
    a=sh(Tm[42716],Tm[f],690,790,120,540);c=sh(Tm[42716],Tm[f],700,860,40,240)
    s=[];z=b(G[f],5)
    for x in(500,600,700):
        p=z[200:720,x];d=p[:-24]-p[24:];s.append(212+int(np.argmax(d)))
    print(f-42699,P[f].round().tolist(),OP[f].round(2),"%d,%d %.2f (%.2f)"%a,"| %d,%d %.2f (%.2f)"%c,"|",s)
