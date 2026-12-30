# 71 and 72 to their real tips before the blink, traced on the lined-up frames 7-11, then carried into each frame by the lash motion. 68 up to where it can be separated.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from lineup import *
B=json.load(open("toolbox/test_before.json"));REF="42616";u,_,left=lineup(B,"ucs",REF);w,_,_=lineup(B,"raw",REF)
b=cv2.GaussianBlur(np.log(np.maximum(w,15)-13).astype(np.float32),(0,0),2);r=np.clip(cv2.GaussianBlur(b,(0,0),9)-b,0,.5)*2;Mu=2*cv2.GaussianBlur(u.astype(np.float32)/255,(0,0),3)+2*r     # wide blur: the network line is flat-topped, its middle must be the peak
def snap(M,q,w=9,pen=.05):
    q=rs(q,80);t=np.gradient(q,axis=0);t/=np.hypot(*t.T)[:,None];nn=np.c_[-t[:,1],t[:,0]];O=np.arange(-w,w+.1,.5);P=q[:,None]+O[None,:,None]*nn[:,None];V=cv2.remap(M.astype(np.float32),P[...,0].astype(np.float32),P[...,1].astype(np.float32),1);C=-V.copy();Bk=np.zeros(C.shape,int)
    for i in range(1,80):
        for j in range(len(O)):k=np.arange(max(0,j-1),min(len(O),j+2));c=C[i-1,k]+pen*abs(k-j);m=c.argmin();Bk[i,j]=k[m];C[i,j]+=c[m]
    j=[int(C[-1].argmin())]
    for i in range(79,0,-1):j.append(Bk[i,j[-1]])
    j=np.array(j[::-1]);x=P[np.arange(80),j];return np.c_[[np.convolve(np.pad(x[:,i],5,"edge"),np.ones(11)/11,"valid") for i in(0,1)]].T
G={"71":[(575,520),(591,559),(610,593),(630,620),(644,649),(676,684),(701,713),(725,740)],"72":[(612,547),(637,581),(666,624),(694,659),(726,691),(751,724)]}

T={k:snap(Mu,v) for k,v in G.items()};O={};print("moved off my guide, max px:",{k:round(float(np.hypot(*(rs(G[k],80)-T[k]).T).max()),1) for k in G})
for f,e in left.items():
    if e>3:continue
    P=np.vstack([rs(B[REF][n]) for n in B[f]])-[900,0];Q=np.vstack([rs(B[f][n]) for n in B[f]])-[900,0];M,_=motion(P,Q)
    v=load("ucs",f).astype(np.float32)/255;O[f]={}
    for k,q in T.items():
        c=q@M[:,:2].T+M[:,2];s=snap(2*cv2.GaussianBlur(v,(0,0),3),c,5);g=cv2.remap(cv2.GaussianBlur(v,(0,0),1),s[:,0][None].astype(np.float32),s[:,1][None].astype(np.float32),1)[0];d=np.hypot(*(s-c).T);O[f][k]=(s+[900,0]).round(1).tolist();print(int(f)-42608,k,"network on it: %.2f of its length, off the carried line %.1f px (max %.1f)"%((g>.2).mean(),d.mean(),d.max()))
json.dump(O,open("detect/before_ext.json","w"));W=[]
for a,isnet in((w,0),(u,1)):
    a=a[470:780,430:787];a=(255*(a/255)**.5).astype(np.uint8) if isnet else cv2.createCLAHE(3,(4,4)).apply(np.minimum(a,190).astype(np.uint8));a=cv2.cvtColor(cv2.resize(a,None,fx=2.8,fy=2.8,interpolation=cv2.INTER_CUBIC),8)
    for k,q in T.items():cv2.polylines(a,[((q-[430,470])*2.8).astype(int)],False,(217,122,255) if k=="71" else (120,255,120),1,cv2.LINE_AA)
    W.append(a)
cv2.imwrite("nets/chk.png",np.hstack(W))
