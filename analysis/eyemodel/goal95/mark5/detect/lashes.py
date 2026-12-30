# trace lashes in one frame: thin dark lines followed step by step through the direction-split filter bank, so crossing lines stay separate
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from track import *;import views as V
K2={(s,t):ker(s,t,9) for s in(1.6,2.4,3.4) for t in TH}
def trace(f,lo=.02,hi=.045):
    l,g=logim(im(f));R=np.stack([np.stack([cv2.filter2D(l,cv2.CV_32F,K2[s,t],borderType=1) for t in TH]) for s in(1.6,2.4,3.4)]).max(0);R[:,cv2.dilate(g.astype(np.uint8),np.ones((5,5)))>0]*=.3
    p=np.load(D+f"nets/irisp/{f}.npy");la=cv2.GaussianBlur(cv2.resize(p[3],(960,1080)).astype(np.float32)/255,(0,0),3);R=R*(la>.25);R[:,:,W-8:]=0;n=len(TH)
    def val(x,y,a):
        k=(a%180)/10;i=int(k)%n;w=k-int(k);xi,yi=int(round(x)),int(round(y))
        if not(1<=xi<W-1 and 1<=yi<1078):return 0
        return float(R[i,yi,xi]*(1-w)+R[(i+1)%n,yi,xi]*w)
    m=R.max(0);am=R.argmax(0)*10;pk=(m==cv2.dilate(m,np.ones((5,5))))&(m>hi);ys,xs=np.nonzero(pk);o=np.argsort(-m[ys,xs]);used=np.zeros((n,1080,960),bool);out=[]
    for q in o:
        x0,y0=xs[q],ys[q];a0=float(am[y0,x0])
        if used[int(a0/10)%n,y0,x0]:continue
        half=[]
        for sgn in(0,180):
            x,y,a=float(x0),float(y0),a0+sgn;P=[];miss=0
            for _ in range(120):
                best=max(((val(x+3*np.cos(np.deg2rad(a+d))-np.sin(np.deg2rad(a+d))*e,y+3*np.sin(np.deg2rad(a+d))+np.cos(np.deg2rad(a+d))*e,a+d)-abs(d)*.0006-abs(e)*.001,d,e) for d in(-14,-7,0,7,14) for e in(-1,0,1)))
                b=np.deg2rad(a+best[1]);x+=3*np.cos(b)-np.sin(b)*best[2];y+=3*np.sin(b)+np.cos(b)*best[2];a+=best[1]*.7
                miss=miss+1 if best[0]<lo else 0
                if miss>3:P=P[:-3];break
                P.append((x,y,a))
            half.append(P)
        P=half[1][::-1]+[(x0,y0,a0)]+half[0];
        for x,y,a in P:
            for d in(-2,-1,0,1,2):
                i=(int((a%180)/10)+d)%n;xi,yi=int(x),int(y);used[i,max(yi-5,0):yi+6,max(xi-5,0):xi+6]=1
        Q=np.array(P);L_=3*len(Q)
        if L_<54:continue
        c=np.array([cv2.GaussianBlur(Q[:,i].astype(np.float32).reshape(-1,1),(1,0) if 0 else (1,7),0,sigmaY=2,borderType=1).ravel() for i in(0,1)]).T
        if c[0,1]>c[-1,1]:c=c[::-1]
        out.append(dict(pts=rs(c,max(8,L_//6)),s=float(np.mean([m[int(y),int(x)] for x,y in c])),len=L_))
    keep=[]   # drop near-duplicates: most of a line within 5 px of a stronger/longer one
    for t in sorted(out,key=lambda t:-t["s"]*t["len"]):
        if all((np.hypot(*(t["pts"][:,None]-rs(k["pts"],80)[None]).transpose(2,0,1)).min(1)<5).mean()<.5 for k in keep):keep.append(t)
    return keep
def draw(f,T,box=(0,420,790,800),z=2.4,num=True):
    x0,y0,x1,y1=box;a=cv2.cvtColor(cv2.createCLAHE(3.,(8,8)).apply(np.minimum(im(f),190)),8);z0=cv2.resize(a[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=2);b=z0.copy()
    for i,t in enumerate(T):
        c=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[i*47%180,220,255]]]),40)[0,0]);P=((np.array(t["pts"])-[x0,y0]+.5)*z);cv2.polylines(b,[P.astype(np.int32)],0,c,2,16)
        if num:cv2.putText(b,str(i+1),tuple(P[-1 if i%2 else len(P)//2].astype(int)),0,.6,(0,0,0),4,16);cv2.putText(b,str(i+1),tuple(P[-1 if i%2 else len(P)//2].astype(int)),0,.6,c,1,16)
    return np.vstack([z0,b])
if __name__=="__main__":
    f=int(sys.argv[1]);L0=json.load(open("lines.json"))["lines"];import collections;print(collections.Counter((q["view"],q["frame"]) for q in L0));T=trace(f);print(len(T),[t["len"] for t in T]);cv2.imwrite("nets/chk.png",draw(f,T))
    json.dump([dict(pts=t["pts"].round(1).tolist(),s=t["s"],len=t["len"]) for t in T],open(D+f"detect/lash_{f}.json","w"))
