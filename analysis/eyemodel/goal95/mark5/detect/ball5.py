# ball centre from iris place + width, full perspective. Iris rim = circle radius a, DL in front of the ball centre; camera distance D, focal length F (page values unless freed)
import json,numpy as np
from scipy.optimize import least_squares
g=json.load(open("geom.json"));F0=g["F"];D0=83.0;O=np.load("detect/limbus_width.npy");x,w=O[:,1],O[:,3]
b=np.round(x/20)*20;V=np.unique(b);X=np.array([np.median(x[b==v]) for v in V]);W=np.array([np.median(w[b==v]) for v in V]);n=np.array([(b==v).sum() for v in V]);k=n>=4;X,W,V=X[k],W[k],V[k]
th=np.radians(np.linspace(-45,45,1801))
def curve(B,a,D,DL,F=F0):
    l=[F*(DL*np.sin(th)+s*a*np.cos(th))/(D-DL*np.cos(th)+s*a*np.sin(th)) for s in(-1,1)];return B+(l[0]+l[1])/2,(l[1]-l[0])/2
def pred(p,X,free):
    B,a=p[:2];D=p[2] if "D" in free else D0;DL=p[-1] if "L" in free else 10.48;c,h=curve(B,a,D,DL);return np.interp(X,c,h)
def fit(X,W,free):
    p=[900,5.9]+([83] if "D" in free else [])+([10.5] if "L" in free else []);lo=[600,5]+([50] if "D" in free else [])+([8] if "L" in free else []);hi=[1200,7]+([150] if "D" in free else [])+([13] if "L" in free else [])
    return min((least_squares(lambda q:pred(q,X,free)-W,[B]+p[1:],bounds=(lo,hi),x_scale=[50,.3]+[10]*("D" in free)+[1]*("L" in free),loss="soft_l1",f_scale=3) for B in(780,900,1000)),key=lambda r:r.cost)
print("bins",list(zip(X.round().astype(int).tolist(),W.round(1).tolist())))
for fr,nm in(("","page camera"),("L","rim depth free"),("D","camera distance free")):
    r=fit(X,W,fr);e=[pred(fit(np.delete(X,i),np.delete(W,i),fr).x,X[i:i+1],fr)[0]-W[i] for i in range(len(X))];J=[fit(np.delete(X,i),np.delete(W,i),fr).x[0] for i in range(len(X))]
    print(nm,"| centre x, rim radius mm, extra:",r.x.round(2),"| fit rms %.1f px, left-out %.1f px"%(np.sqrt(np.mean(r.fun**2)) if 0 else np.sqrt(np.mean((pred(r.x,X,fr)-W)**2)),np.sqrt(np.mean(np.square(e)))),"| centre when one place is left out %.0f to %.0f"%(min(J),max(J)))
# old centre, rim radius refitted
o=min((np.sqrt(np.mean((np.interp(X,*curve(790,a,D0,10.48))-W)**2)),a) for a in np.arange(5,7,.02));print("page's old centre 790: rms %.1f px (rim %.2f)"%o)
B=fit(X,W,"").x[0];e=F0*12/np.sqrt(D0**2-144);print("visible edge of the ball, crop x: old %.0f, new %.0f; white of the eye seen to about 750"%(790+e-900,B+e-900))
