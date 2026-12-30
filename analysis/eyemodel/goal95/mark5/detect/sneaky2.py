import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2
o=json.load(open("live.json"));print(o["frame"]-42699,o["shows"],o["view"],o.get("mouse"));V=o["shows"][0] if o["shows"] else "lashnet";f=42707;I=[]
for g in(f-2,f-1,f,f+1,f+2,f+4,f+9,f+14):
    a=cv2.imread(f"v/{V}/{g}.png")[430:900,330:787];cv2.putText(a,"%d"%(g-42699),(8,30),0,1,(80,80,255) if g==f else (0,140,255),2);I.append(a)
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(I[:4]),np.hstack(I[4:])]))
a=cv2.imread(f"v/{V}/{f}.png");b=cv2.cvtColor(cv2.createCLAHE(4,(8,8)).apply(np.minimum(cv2.imread(f"f/{f}.png",0),170)),8);s=lambda i:cv2.resize(i[430:800,480:787],None,fx=2.9,fy=2.9,interpolation=2);z=[s(a),s(b)]
for w in z:
    for x in range(500,787,50):cv2.putText(w,str(x),(int((x-480)*2.9),14),0,.45,(0,160,255),1);cv2.line(w,(int((x-480)*2.9),16),(int((x-480)*2.9),24),(0,160,255),1)
    for y in range(450,800,50):cv2.putText(w,str(y),(0,int((y-430)*2.9)),0,.45,(0,160,255),1)
cv2.imwrite("nets/chk2.png",np.hstack(z))
