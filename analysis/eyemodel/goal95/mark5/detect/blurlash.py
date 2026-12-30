# could the stripes be blurred lashes in front of the eye? a lash riding on the lid at height h>=0 must move by the lid motion at that height. Compare with measured moves (13->14..17, eye still)
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from open3d import *
from feat import im
import cv2
n=lambda f:(lambda a:a-cv2.GaussianBlur(a,(0,0),25))(cv2.GaussianBlur(np.minimum(im(42608+f),150).astype(np.float32),(0,0),2))
def tr(f,b,m=60):
    x,y,w,h=b;a=n(f);r=cv2.matchTemplate(a[y-m:y+h+m,x-m:x+w+m],n(13)[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED);_,s,_,p=cv2.minMaxLoc(r);v=r[p[1]-1:p[1]+2,p[0]];sub=(v[0]-v[2])/(2*(v[0]-2*v[1]+v[2])) if len(v)==3 else 0
    return p[1]+sub-m,s
box={"lashes above":(277,356,130,75),"stripes top half":(283,474,130,40),"stripes low half":(283,505,130,45),"lobe S3-S4":(372,473,80,90),"S4 side":(415,490,60,80)}
J2=json.load(open("detect/bothlid.json"))
def inv(p,m,h):   # point at 13 px p, height h -> moved to other frame
    X,_=lift(np.array([p],float),np.array([h]));m0=np.array(M["13"]);X0=(X-T-m0[3:]);R0=Ro.from_rotvec(m0[:3]);X11=R0.inv().apply(X0)+T;return proj(Ro.from_rotvec(m[:3]).apply(X11-T)+T+m[3:])[0]-p
for mm in("M1","M2"):
    M=J2[mm]
    for nm,b in box.items():
        c=np.array([b[0]+b[2]/2,b[1]+b[3]/2]);o=[]
        for f in(14,15,16,17):
            d,s=tr(f,b);e=[round(float(inv(c,np.array(M[str(f)]),h)[1]),0) for h in(0.,1.,3.)];o.append("13>%d: %.1f (%.2f) lid at 0/1/3 mm %s"%(f,d,s,e))
        print(mm,nm,"|",o)
