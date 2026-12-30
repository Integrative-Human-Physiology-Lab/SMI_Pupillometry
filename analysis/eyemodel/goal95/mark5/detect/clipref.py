import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,lash_all as L,json
G=L.V.G;print({k:(np.shape(v) if hasattr(v,"__len__") else v) for k,v in G.items()})
for c in range(5):
    ids=[f for q,f in L.V.L if q==c];print("clip",c+1,"state",[int(G["state"][L.IX[f]]) for f in ids])
y,x=np.mgrid[0:1080,0:787].astype(np.float32);T=[]
for c in(1,4):
    ids=[f for q,f in L.V.L if q==c and G["state"][L.IX[f]]];segs={}
    for f in ids:segs.setdefault(int(G["state"][L.IX[f]]),[]).append(f)
    for s,I in segs.items():
        A=[]
        for f in I:u,v=L.V.field(2*L.IX[f],x+900,y);A.append(cv2.remap(L.rd(f"f/{f}.png"),(u-900).astype(np.float32),v.astype(np.float32),1,borderMode=1))
        A=np.array(A);m=A.mean(0);print("clip",c+1,"segment",s,len(I),"frames",I[0],I[-1],"correlation of each frame with the mean in the lash band",[round(float(np.corrcoef(a[380:760,150:760].ravel(),m[380:760,150:760].ravel())[0,1]),2) for a in A[::3]]);T.append(np.hstack([A[0],A[len(A)//2],m]))
cv2.imwrite("nets/chk.png",cv2.resize(np.clip((np.vstack(T)-8)*1.7,0,255).astype(np.uint8),None,fx=.6,fy=.6,interpolation=3))
