import json,numpy as np,cv2
T=[]
for n in range(16,31):
    g=cv2.imread(f"f/{42608+n}.png",0)
    if g is None:print("missing",n);continue
    c=cv2.resize(g[150:950,:787],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA);cv2.putText(c,str(n),(6,28),0,.9,255,2);T.append(c)
while len(T)%5:T.append(T[0]*0)
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(T[i:i+5]) for i in range(0,len(T),5)]))
