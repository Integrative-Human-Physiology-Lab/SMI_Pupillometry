import json,numpy as np,cv2
HR=json.load(open("detect/hairs.json"));NM="ABCDEF";PRT=("a","b","c","18","?","19");COL=((80,255,255),(80,200,255),(80,140,255),(255,220,80),(120,255,120),(255,120,255))
W=cv2.VideoWriter("nets/blink_names_11_to_32.mp4",cv2.VideoWriter_fourcc(*"mp4v"),10,(1580,1080));assert W.isOpened()
for n in range(11,33):
    f=str(42608+n);g=cv2.imread(f"f/{f}.png",0)[:1080,:787].astype(float);c=cv2.cvtColor(np.clip((g-8)*1.7,0,255).astype(np.uint8),8);d=c.copy()
    if f in HR and n not in(18,28):
        for h,m,k in zip(NM,PRT,COL):
            q=np.array(HR[f][h][0],float)-[900,0];cv2.polylines(d,[np.round(q*16).astype(np.int32)],False,k,1,cv2.LINE_AA,4);o=(int(q[0,0])-8,int(q[0,1])-8);cv2.putText(d,m,o,0,.6,(0,0,0),4,cv2.LINE_AA);cv2.putText(d,m,o,0,.6,k,2,cv2.LINE_AA)
    r=np.zeros((1080,1580,3),np.uint8);r[:,:787]=c;r[:,793:]=d
    for x,t in((8,"frame %d"%n),(801,"with my names" if f in HR and n not in(18,28) else "no names (lid moving)")):cv2.putText(r,t,(x,1065),0,.9,(0,0,0),5,cv2.LINE_AA);cv2.putText(r,t,(x,1065),0,.9,(255,255,255),2,cv2.LINE_AA)
    for _ in range(8):W.write(r)
    if n in(17,29):cv2.imwrite("nets/chk_%d.png"%n,r)
W.release();v=cv2.VideoCapture("nets/blink_names_11_to_32.mp4");print("frames",int(v.get(7)));a=[]
for i in range(int(v.get(7))):
    ok,im=v.read()
    if i in(6*8+3,7*8+3,8*8+3,11*8+3,16*8+3,18*8+3):a.append(cv2.resize(im,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(a[i:i+2]) for i in(0,2,4)]))
