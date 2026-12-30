import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2
o=json.load(open("live.json"));f=o["frame"];print({k:o.get(k) for k in("clip","frame","shows","view","mouse","traced","strength")});v=o.get("view") or [0,0,960,1080]
x0,y0=max(0,int(v[0])),max(0,int(v[1]));x1,y1=min(787,int(v[0]+v[2])),min(1080,int(v[1]+v[3]));print("crop",x0,y0,x1,y1)
T5=json.load(open("detect/trident5.json")).get(str(f),{})
def en(g):return cv2.cvtColor(cv2.createCLAHE(4,(8,8)).apply(np.minimum(cv2.imread(f"f/{g}.png",0),170)),8)
a=en(f);b=a.copy()
for n,q in T5.items():cv2.polylines(b,[np.round((np.array(q)-[900,0])*16).astype(np.int32)],False,(217,122,255),1,16,4)
if o["clip"]==5:x0,y0,x1,y1=200,330,787,800
s=lambda i:cv2.resize(i[y0:y1,x0:x1],None,fx=1.7,fy=1.7,interpolation=2);A=np.hstack([s(a),s(b)]);cv2.putText(A,"frame %d"%f,(10,30),0,.9,(80,255,255),2);cv2.imwrite("nets/chk.png",A)
W=[]
for d in(-6,-3,-1,1,3,6):
    try:w=cv2.resize(en(f+d)[y0:y1,x0:x1],None,fx=1.1,fy=1.1);cv2.putText(w,"%+d"%d,(8,30),0,.9,(80,255,255),2);W.append(w)
    except Exception:pass
cv2.imwrite("nets/chk2.png",np.vstack([np.hstack(W[:3]),np.hstack(W[3:6])]))
