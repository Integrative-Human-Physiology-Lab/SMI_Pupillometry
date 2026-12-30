import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,clumps2 as D,lash_all as L
n={0:[],1:[]};ch=[]
for c,f in L.V.L:
    a,b=L.lidband(f);closed=int(np.median((b-a)[350:])<=110)
    if c!=2:
        if closed:ch.append((c+1,f))
        continue
    o,k,m=D.draw(f);cv2.imwrite(f"v/clumplines/{f}.png",o);n[closed].append((k,m))
print("clip 3: open frames",len(n[0]),"clumps, lashes",np.median(n[0],0),"| nearly closed",len(n[1]),np.median(n[1],0) if n[1] else "");print("nearly closed frames in other clips (still the old picture):",len(ch),ch[:6])
T=[cv2.imread(f"v/clumplines/{f}.png")[:,:787] for f in(42945,42955,42965,42975,42985,42995,43003,43008)];cv2.imwrite("nets/chk.png",cv2.resize(np.vstack([np.hstack(T[:4]),np.hstack(T[4:])]),None,fx=.6,fy=.6,interpolation=3))
