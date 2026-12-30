import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
import json
P=[(496,452),(515,464),(540,471),(562,469),(580,462),(597,451),(615,439)];R=[]
for f in range(42620,42627):
    T=[]
    for p in(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),cv2.imread(f"v/ucs/{f}.png",0)):
        u=cv2.resize(cv2.cvtColor(p,8)[390:520,470:690],None,fx=3,fy=3,interpolation=2);T.append(u)
    e=T[0].copy()
    if f==42624:cv2.polylines(e,[((np.array(P)-[470,390]+.5)*3).astype(np.int32)],0,(80,220,255),2,16)
    cv2.putText(T[0],"frame %d"%(f-42608),(6,22),0,.7,(80,255,255),2);R.append(np.hstack([T[0],T[1],e]))
cv2.imwrite("nets/chk.png",np.vstack(R));json.dump({"marks":[{"frame":42624,"pts":[[a+900,b] for a,b in P],"label":"Group tip, curving up","closed":False}]},open("detect/tip16.json","w"))
