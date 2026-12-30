import json,sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from k5_fit import *
c=json.load(open("live.json"))["cast"];k=[c["top"],c["bottom"],c["bulge"],c["tilt"],c["up"]];f=42717;print(k,c["lamp"])
g=cv2.imread(f"f/{f}.png",0)[:,:787].astype(float);z=2;x0,y0,x1,y1=60,380,640,740;a=cv2.resize(cv2.cvtColor(np.clip((g-8)*1.7,0,255).astype(np.uint8),8)[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=2);b=a.copy()
for q in th(f,k,c["lamp"]):q=q[np.isfinite(q).all(1)];cv2.polylines(b,[np.round((q-[900+x0,y0])*z).astype(np.int32)],False,(255,220,60),2,16)
cv2.imwrite("nets/chk.png",np.vstack([a,b]))
