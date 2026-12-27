import json,cv2,numpy as np
d=json.load(open("detect/hairs3.json"));A=lambda n:np.vstack([np.array(d[str(42608+n)][k])-[900,0] for k in("C","D","E")])
def warp(img,n):
    P,Q=A(30),A(n);cp,cq=P.mean(0),Q.mean(0);H=(P-cp).T@(Q-cq);U,_,V=np.linalg.svd(H);R=V.T@np.diag([1,np.sign(np.linalg.det(V.T@U.T))])@U.T;M=np.c_[R,cq-R@cp];return cv2.warpAffine(img,M.astype(np.float32),(960,1080),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
S={"ucs":[],"raw":[],"lashnet":[]};T=[]
for n in range(30,41):
    for k in S:S[k].append(warp(cv2.imread(("f/%d.png" if k=="raw" else "v/"+k+"/%d.png")%(42608+n),0).astype(np.float32),n))
b=lambda a,t:cv2.putText(cv2.cvtColor(cv2.resize(np.clip(a,0,255).astype(np.uint8)[540:860,480:787],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC),8),t,(6,20),0,.6,(80,255,255),2)
for i in range(11):T.append(b(255*(S["ucs"][i]/255)**.5,"curve net %d"%(30+i)))
T.append(b(255*(np.mean(S["ucs"],0)/255)**.5,"MEAN 30-40"))
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(T[i:i+4]) for i in(0,4,8)]))
B=lambda a,t:cv2.putText(cv2.cvtColor(cv2.resize(np.clip(a,0,255).astype(np.uint8)[540:860,480:787],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC),8),t,(8,28),0,.8,(80,255,255),2)
r=np.median(S["raw"],0);r=cv2.createCLAHE(3,(5,5)).apply(np.minimum(r,190).astype(np.uint8))
cv2.imwrite("nets/chk2.png",np.hstack([B(r,"raw, median of 30-40"),B(255*(np.mean(S["ucs"],0)/255)**.5,"curve network, mean 30-40")]));np.savez_compressed("detect/stack3040.npz",raw=np.median(S["raw"],0),ucs=np.mean(S["ucs"],0),lashnet=np.mean(S["lashnet"],0))
