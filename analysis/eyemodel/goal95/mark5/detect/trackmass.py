# follow the shadow CLUMP (whole soft dark patch around the two confirmed bands) as one shape: shift, turn, stretch. Lash and glint pixels are left out.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from track import *
f0=42716;m=np.load(D+f"detect/maps/{f0}.npz")["shadow"]>0;z=np.zeros((1080,960),np.uint8);cv2.fillPoly(z,[np.int32([[225,625],[290,540],[345,545],[425,560],[425,620],[350,670],[230,665]])],1)
s=(m&(z>0)).astype(np.uint8);reg=cv2.dilate(s,np.ones((25,25)))>0;yy,xx=np.nonzero(reg);k=slice(None,None,5);P0=np.c_[xx,yy][k].astype(float);cs,_=cv2.findContours(s,0,1);cs=[c[:,0].astype(float) for c in cs if cv2.contourArea(c)>150]
_o={}
def ok(f):
    if f not in _o:c=np.load(D+f"detect/maps/{f}.npz")["clump"]>0;_o[f]=(~(cv2.dilate(c.astype(np.uint8),np.ones((9,9)))>0)&~cv2.dilate(soft(f)[2].astype(np.uint8),np.ones((9,9))).astype(bool)).astype(np.float32)
    return _o[f]
def app(q,P,c):a=np.deg2rad(q[2]);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])*(1+q[3]/100);return (P-c)@R.T+c+q[:2]
def reg2(P,f,h):
    c=P.mean(0);A=smp(soft(f)[0],P);wa=smp(ok(f),P);best=None
    def r(q):M=app(q,P,c);return np.r_[(smp(soft(h)[0],M)-A)*wa*smp(ok(h),M)*40,q[2]/4,q[3]/5]
    for x in(-10,0,10):
        for y in(-16,-6,0,6,16):
            t=least_squares(r,[x,y,0,0],diff_step=1e-2,max_nfev=20,loss="soft_l1")
            w=wa*smp(ok(h),app(t.x,P,c));cost=t.cost/max(w.mean(),.2)
            if best is None or cost<best[0]:best=(cost,t.x,w>.5)
    q,w=best[1:];M=app(q,P,c);B=smp(soft(h)[0],M);return q,c,M,float(np.corrcoef(A[w],B[w])[0,1]) if w.sum()>50 else 0.,float(w.mean())
out={f0:dict(cs=cs,r=1,back=0,vis=1,c=P0.mean(0))}
for d in(1,-1):
    f=f0;P=P0;C=cs
    while f+d in C5:
        q,c,M,r,v=reg2(P,f,f+d);_,_,b,_,_=reg2(M,f+d,f);e=float(np.hypot(*(b-P).T).mean());C=[app(q,k_,c) for k_ in C];f+=d;P=M;out[f]=dict(cs=C,r=r,back=e,vis=v,c=P.mean(0))
        if r<.5 or e>5 or v<.3:out[f]["lost"]=1;break
for f in sorted(out):o=out[f];print(f,"match %.2f back %.1f visible %.2f centre"%(o["r"],o["back"],o["vis"]),o["c"].round().tolist(),"LOST" if "lost" in o else "")
json.dump({f:dict(cs=[c.round(1).tolist() for c in o["cs"]],r=o["r"],back=o["back"],vis=o["vis"],lost="lost" in o) for f,o in out.items()},open(D+"detect/mass5.json","w"))
g=sorted(f for f in out if "lost" not in out[f]);F=[g[int(i)] for i in np.linspace(0,len(g)-1,6)];R=[]
for f in F:
    a=cv2.cvtColor(cv2.createCLAHE(3.,(8,8)).apply(np.minimum(im(f),190)),8);z=cv2.resize(a[420:760,150:560],None,fx=1.6,fy=1.6)
    cv2.polylines(z,[((c-[150,420]+.5)*1.6).astype(np.int32) for c in out[f]["cs"]],1,(255,170,40),2,16);cv2.putText(z,str(f),(8,26),0,.8,(80,255,255),2);R.append(z)
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[:3]),np.hstack(R[3:])]))
