import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from k5_blue import *
K=np.array([1.4,6.7,-1.4,-.6,-1.2]);f=42721;print("his",[round(dice(g,H,"near"),2) for g in FR],"new",[round(dice(g,K,"near"),2) for g in FR])
v=cv2.imread(f"v/clumpshadow/{f}.png");g=cv2.imread(f"f/{f}.png",0).astype(float);z=2;x0,y0,x1,y1=60,430,480,720;c=cv2.resize(cv2.cvtColor(np.clip((g-8)*1.7,0,255).astype(np.uint8),8)[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=2);T=[]
for n,k,i in(("detector: blue = shadow",None,cv2.resize(v[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=2)),("your setting",H,c),("fitted to the blue",K,c)):
    e=i.copy()
    if k is not None:
        for q in th(f,k,"near"):q=q[np.isfinite(q).all(1)];cv2.polylines(e,[np.round((q-[900+x0,y0])*z).astype(np.int32)],False,(255,220,60),2,16)
    for w,t in(((0,0,0),4),((80,255,255),2)):cv2.putText(e,"clip 5 frame 22, "+n,(8,24),0,.7,w,t,16)
    T.append(e)
cv2.imwrite("nets/k_shadow_fit_to_blue.png",np.vstack(T))
