import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from shadow_poss import *
import cv2
g=cv2.imread("f/42644.png",0)[330:1000,60:787];a=cv2.createCLAHE(3,(8,8)).apply(np.minimum(g,170));W=[];P=json.load(open("detect/poss.json"))
def draw(sc,t):
    im=cv2.cvtColor(a,8);c0=P[1]["f"]["42644"]["c"]
    for i,(p,h) in enumerate(c0):
        p=np.array(p)-[900,0];h=np.array(h)*sc;col=(74,224,255) if i<len(c0)-3 else (217,122,255);cv2.polylines(im,[(p-[60,330]).astype(int)],False,col,2,cv2.LINE_AA)
        # point at height h over the eye on the same line of sight
        X=[]
        for q,hh in zip(p,h):
            zs=np.linspace(60,82,900);Y=lift(np.tile(q,(900,1)),zs);X.append(Y[np.abs(np.linalg.norm(Y-T,axis=1)-12-hh).argmin()])
        X=np.array(X)
        for n,co in(("near",(255,255,90)),("temporal",(90,255,120)),("effective",(90,140,255))):
            s=proj(cast(X,LI[n]));s=s[np.isfinite(s).all(1)]
            if len(s)>1:cv2.polylines(im,[(s-[60,330]).astype(int)],False,co,1,cv2.LINE_AA)
    cv2.putText(im,t,(8,24),0,.6,(80,255,255),2);return im
cv2.imwrite("nets/chk.png",np.hstack([draw(1,"heights from the fit (5-9 mm)"),draw(.3,"30 % of those heights")]))
