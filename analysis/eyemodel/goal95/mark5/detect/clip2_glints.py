# clip 2: compact bright spots per frame (raw px), linked by looks; strip picture to check by eye
import numpy as np,cv2,json
I=np.load("../phone_map/full.npz")["42609"];z=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/frames.npz")
out={};T=[]
for n in(5,8,11,12,13,14,15,16,17,18,28,30,31,34,36,40):
    g=I[n-1].astype(np.float32);x0,x1,y0,y1=560,1300,330,900;c=g[y0:y1,x0:x1]
    th=cv2.morphologyEx(cv2.GaussianBlur(c,(0,0),1),cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31)))
    k,lab,st,ce=cv2.connectedComponentsWithStats((th>45).astype(np.uint8));s=[]
    for i in range(1,k):
        if 12<=st[i,4]<=900:s.append([round(float(ce[i,0]+x0),1),round(float(ce[i,1]+y0),1),int(st[i,4]),int(c[lab==i].max())])
    s.sort(key=lambda q:-q[3]*min(q[2],150));out[n]=s[:6];print(n,out[n])
    v=cv2.cvtColor(np.clip(c*1.3,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
    for j,q in enumerate(s[:6]):p=(int(q[0]-x0),int(q[1]-y0));cv2.circle(v,p,16,(0,255,255),2);cv2.putText(v,str(j),(p[0]+17,p[1]),0,.8,(0,255,255),2)
    cv2.putText(v,"frame %d"%n,(8,28),0,.9,(255,255,255),2);T.append(cv2.resize(v,None,fx=.62,fy=.62,interpolation=cv2.INTER_AREA))
json.dump(out,open("detect/clip2_glints.json","w"));cv2.imwrite("nets/chk.png",np.vstack([np.hstack(T[i:i+4]) for i in range(0,16,4)]))
