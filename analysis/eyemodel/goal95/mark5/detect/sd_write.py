# writes the page view shadowbelow for every clip with sd_final2
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import sd_final2 as S,sd_final as F,views as V,numpy as np,cv2
C={}
for c,f in V.L:C.setdefault(c,[]).append(f)
T=[]
for c,ids in C.items():
    g={f:np.ascontiguousarray(cv2.imread(f"f/{f}.png",0)[:,:787]) for f in ids};Q,O=S.run(ids,g)
    for f in ids:
        a,b=F.draw(g[f],Q[f],O[f]);o=np.zeros((1080,960,3),np.uint8);o[:,:787]=b;cv2.imwrite(f"v/shadowbelow/{f}.png",o);np.savez_compressed(f"detect/maps/sb_{f}.npz",shadow=O[f][0],lash=Q[f]["lash"],still=O[f][1],s=Q[f]["s"].astype(np.float16))
    print("clip",c+1,len(ids),flush=True)
    for f in [ids[len(ids)//6],ids[len(ids)//2]]:T.append(np.hstack([cv2.cvtColor(np.clip((g[f].astype(float)-8)*1.7,0,255).astype(np.uint8),8),cv2.imread(f"v/shadowbelow/{f}.png")[:,:787]])[330:830])
cv2.imwrite("nets/chk.png",cv2.resize(np.vstack([np.hstack(T[i:i+2]) for i in range(0,10,2)]),None,fx=.55,fy=.55,interpolation=3))
