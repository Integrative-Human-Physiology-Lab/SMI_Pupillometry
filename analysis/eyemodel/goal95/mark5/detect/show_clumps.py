import json,base64,numpy as np,cv2
D=json.load(open("nets/play2.json"));H=D["H"][2];dec=lambda s,t:np.frombuffer(base64.b64decode(s),t)
p=dec(H["p"],np.float32).reshape(-1,2);w=dec(H["w"],np.float32);g=dec(H["g"],np.uint8);im=cv2.imdecode(np.frombuffer(base64.b64decode(H["img"]),np.uint8),1)
C=[tuple(int(c[i:i+2],16) for i in(5,3,1)) for c in["#e6b800","#56b4e9","#2fbf8f","#ff7f50","#cc79a7","#b5e655","#8f9bff","#ffb3c6","#00d5d5","#d08b45","#c9a0ff","#ffe08a","#7fd07f","#ff6b8a"]]
x0,x1,y0,y1,S=190,787,430,735,3;a=cv2.resize(im[y0:y1,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC);b=a.copy();N=[]
for q in range(D["G"]):
    k=(g==q)&(w>.06);m=np.zeros(im.shape[:2],np.uint8)
    for x,y in p[k].astype(int):m[y:y+2,x:x+2]=255
    m=cv2.resize(m[y0:y1,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_NEAREST);m=((cv2.GaussianBlur(m,(0,0),3)>127)*255).astype(np.uint8);b[m>0]=(.62*b[m>0]+.38*np.array(C[q])).astype(np.uint8);c,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE);cv2.drawContours(b,c,-1,C[q],2,cv2.LINE_AA)
    if k.sum():
        d=p[k];c0=np.median(d,0);t=d[np.argmin(np.hypot(*(d-c0).T))];N.append((q,((t-[x0,y0])*S).astype(int)));print(q+1,"pixels",int(k.sum()),"x %d-%d"%(d[:,0].min(),d[:,0].max()))
for q,(x,y) in N:cv2.circle(b,(int(x),int(y)),17,(0,0,0),-1,cv2.LINE_AA);s=str(q+1);cv2.putText(b,s,(int(x)-7*len(s),int(y)+7),0,.65,C[q],2,cv2.LINE_AA)
cv2.imwrite("nets/my_clumps.png",np.vstack([a,b]))
