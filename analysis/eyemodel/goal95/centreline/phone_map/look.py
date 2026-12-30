import numpy as np,cv2,json
Z=np.load("full.npz");T=json.load(open("tracks.json"));V=Z["49993"].astype(np.float32);f=49997
im=V[f-49993-1:f-49993+2].mean(0);x0,y0,w,h,s=1120,520,520,330,3
g=np.minimum(im[y0:y0+h,x0:x0+w],170);g=np.clip((g-20)/(150)*255,0,255).astype(np.uint8);g=cv2.createCLAHE(4.,(4,4)).apply(g);a=cv2.cvtColor(cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy()
q=lambda P:[((np.array(P)-[x0,y0]+.5)*s).astype(int)]
for k,c in zip(["K1","K2","K3","N4","N5"],[(94,224,94),(94,107,255),(255,184,92),(60,216,255),(240,124,255)]):cv2.polylines(b,q(T["b"][str(f)][k]),False,c,2,16);cv2.putText(b,k,tuple(q([T["b"][str(f)][k][0]])[0][0]),0,.8,c,2)
cv2.polylines(b,q([[1297.3,712.4],[1225,802.8]]),False,(255,255,255),3,16)
for o in(a,b):
    for x in range(x0,x0+w,50):cv2.putText(o,str(x),((x-x0)*s,12),0,.4,(0,255,255),1)
    for y in range(y0,y0+h,50):cv2.putText(o,str(y),(0,(y-y0)*s+12),0,.4,(0,255,255),1)
cv2.imwrite("look.png",np.vstack([a,b]))
