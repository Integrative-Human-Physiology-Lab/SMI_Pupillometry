import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from shadow_engine import *
ref=json.load(open("detect/k1_ablate.json"))["42615"]["o"]["as you set it"];o=lines("42615",0,None,HK,HT,lamp(9));a=np.array([z for z in ref[0] if z]);print("engine against the page, px:",round(float(np.abs(o[0][:len(a)]-a).max()),2) if len(o[0])>=len(a) else (len(o[0]),len(a)))
for n,F in(("5-11",A_),("13-17",B_),("29-41",C_)):print(n,"K his heights %.3f"%score(F,0,None,L=lamp(9)),"T his heights %.3f"%score(F,None,0,L=lamp(18)),"both %.3f"%score(F,0,0,L=lamp(9)))
W=[]
for f in("42615","42623","42644"):
    I=im(f);e=cv2.cvtColor(np.clip(128-I["h"]*900,0,255).astype(np.uint8),8);e[~I["ok"]]=(50,35,35);e=cv2.resize(e,None,fx=1.8,fy=1.8,interpolation=2);d=e.copy()
    for j,q in enumerate(lines(f,0,0,HK,HT,lamp(9))):cv2.polylines(d,[np.round((q-[1140,I["y0"]])*1.8*16).astype(np.int32)],False,(80,225,255) if j<len(kv(0,f)) else (217,122,255),1,16,4)
    W.append(np.hstack([e,d]))
h=max(w.shape[0] for w in W);cv2.imwrite("nets/chk.png",np.vstack(W))
