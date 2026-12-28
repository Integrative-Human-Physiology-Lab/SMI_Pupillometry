# skin stabiliser test (no eyeball): shift of the inner eye corner and of the lower-lid skin against a reference, open-eye frames of min 22-29; compared with each other and with the pupil / reflections
import numpy as np,cv2,glob,sys
Z=np.load("fullrec/frames.npz",allow_pickle=True);O,P,G=Z["openness"],Z["pupil_full"],Z["glint_mid_full"];D="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/";v=[x for x in sorted(glob.glob(D+"LEFT*.mp4"))];print(v)
A=[x for x in v if not x.endswith("_1.mp4")][0];B=[x for x in v if x.endswith("_1.mp4")][0]
want=[]
for a in range(40200,52200,120):
    s=np.arange(a,min(a+120,len(O)));k=s[np.nan_to_num(O[s])>.88]
    if len(k):want.append(int(k[len(k)//2]))
S=set(want);I={}
for path,off in((A,0),(B,49380)):
    c=cv2.VideoCapture(path);i=off
    while i<=max(S):
        if not c.grab():break
        if i in S:I[i]=cv2.cvtColor(c.retrieve()[1],cv2.COLOR_BGR2GRAY)
        i+=1
        if off==0 and i>=49380:break
fr=sorted(I);np.savez("goal95/centreline/mark5/detect/skin_frames.npz",f=fr,I=np.stack([I[f] for f in fr]))
R={"corner":(1480,380,190,260),"lower skin left":(420,900,420,170),"lower skin right":(1000,880,520,190),"upper skin":(700,10,800,130)}
def pre(g):
    g=cv2.medianBlur(np.minimum(g,200).astype(np.uint8),5).astype(np.float32);g=g-cv2.GaussianBlur(g,(0,0),18);return g/np.sqrt(cv2.GaussianBlur(g*g,(0,0),25)+4)
X={f:pre(I[f]) for f in fr};ref=min(fr,key=lambda f:abs(f-45400));print("open frames",len(fr),"ref",ref);T=[]
def reg(a,b,r,m=70):
    x,y,w,h=r;t=a[y:y+h,x:x+w];y0,y1,x0,x1=max(0,y-m),min(1080,y+h+m),max(236,x-m),min(1686,x+w+m);s=b[y0:y1,x0:x1];M=cv2.matchTemplate(s,t,5);_,v,_,(i,j)=cv2.minMaxLoc(M);q=[0,0]
    if 0<i<M.shape[1]-1:p=M[j,i-1:i+2];q[0]=(p[0]-p[2])/(2*(p[0]-2*p[1]+p[2]))
    if 0<j<M.shape[0]-1:p=M[j-1:j+2,i];q[1]=(p[0]-p[2])/(2*(p[0]-2*p[1]+p[2]))
    return x0+i+q[0]-x,y0+j+q[1]-y,v
for f in fr:T.append([reg(X[ref],X[f],R[k]) for k in R])
T=np.array(T);np.savez("goal95/centreline/mark5/detect/skinstab.npz",f=fr,T=T,names=list(R));fr=np.array(fr)
print("block (min) | "+" | ".join(R)+" : shift x,y (match) | pupil x,y")
for a in np.arange(40200,52200,800):
    k=(fr>=a)&(fr<a+800)
    if k.sum()>=2:print("%.1f n%d"%(a/1800,k.sum()),"|"," | ".join("%+5.1f %+5.1f (%.2f)"%tuple(np.median(T[k,j],0)) for j in range(len(R))),"| pupil %.0f %.0f"%tuple(np.nanmedian(P[fr[k]],0)))
g=T[:,:,2]>.6
for i,j in((0,1),(0,2),(1,2),(2,3)):
    k=g[:,i]&g[:,j];d=T[k,i,:2]-T[k,j,:2];print(list(R)[i],"vs",list(R)[j],"n",k.sum(),"difference sd x %.1f y %.1f px, corr x %.2f y %.2f"%(*d.std(0),np.corrcoef(T[k,i,0],T[k,j,0])[0,1],np.corrcoef(T[k,i,1],T[k,j,1])[0,1]) if k.sum()>5 else "")
a=fr[np.argmin(abs(fr-42000))];b=fr[np.argmin(abs(fr-49600))];w=[]
for f in(a,b):
    q=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(np.minimum(I[f],200).astype(np.uint8)),8);j=list(fr).index(f)
    for n,(k,(x,y,ww,h)) in enumerate(R.items()):cv2.rectangle(q,(int(x+T[j,n,0]),int(y+T[j,n,1])),(int(x+T[j,n,0]+ww),int(y+T[j,n,1]+h)),(80,255,255),3)
    cv2.putText(q,"%.1f min"%(f/1800),(260,50),0,1.4,(80,255,255),3);w.append(q[:,235:1690])
cv2.imwrite("goal95/centreline/mark5/nets/chk.png",cv2.resize(np.hstack(w),None,fx=.6,fy=.6,interpolation=3))
