import json,numpy as np,cv2
HR=json.load(open("detect/hairs.json"));NM="ABCDEF";PRT=("a","b","c","18","?","19");COL=((80,255,255),(80,200,255),(80,140,255),(255,220,80),(120,255,120),(255,120,255));T=[]
for n in(11,13,17,29):
    f=str(42608+n);g=cv2.imread(f"f/{f}.png",0)[:,:787];L=[np.array(HR[f][h][0],float)-[900,0] for h in NM];a=np.vstack(L);x0,y0=np.maximum(a.min(0)-45,0).astype(int);x1,y1=(a.max(0)+45).astype(int);x1=min(x1,787);y1=min(y1,1080)
    s=min(940/(x1-x0),620/(y1-y0));c=np.clip((g[y0:y1,x0:x1].astype(float)-8)*1.7,0,255).astype(np.uint8);c=cv2.resize(cv2.cvtColor(c,8),None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC);d=c.copy()
    for p,m,k in zip(L,PRT,COL):
        q=(p-[x0,y0])*s;cv2.polylines(d,[np.round(q*16).astype(np.int32)],False,k,1,cv2.LINE_AA,4);e=q[0]+[-12,-8];o=(int(np.clip(e[0],2,d.shape[1]-34)),int(np.clip(e[1],18,d.shape[0]-6)));cv2.putText(d,m,o,0,.75,(0,0,0),4,cv2.LINE_AA);cv2.putText(d,m,o,0,.75,k,2,cv2.LINE_AA)
    r=np.zeros((660,1900,3),np.uint8);r[36:36+c.shape[0],:c.shape[1]]=c;r[36:36+d.shape[0],955:955+d.shape[1]]=d;cv2.putText(r,"Clip 2, frame %d"%n,(6,26),0,.8,(255,255,255),2,cv2.LINE_AA);T.append(r)
cv2.imwrite("nets/lash_names_11_13_17_29.png",np.vstack(T))
