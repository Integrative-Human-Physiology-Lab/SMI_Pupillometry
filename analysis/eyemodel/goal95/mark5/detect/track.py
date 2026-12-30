# follow a shadow's centre line through a clip: each step, the line may shift and turn and bend a little to sit on the darkest soft band; checked by going back
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *;from scipy.optimize import least_squares
L=json.load(open(D+"frames.json"));C5=[f for c,f in L if c==4];B={"band 1":[[324,547],[302,580],[277,619]],"band 2":[[416,576],[410,600],[397,619],[374,640],[347,655]]}
def rs(P,n=9):P=np.array(P,float);s=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))];t=np.linspace(0,s[-1],n);return np.c_[np.interp(t,s,P[:,0]),np.interp(t,s,P[:,1])]
_c={}
def soft(f):
    if f not in _c:
        l,g=logim(im(f));b=lambda s:cv2.GaussianBlur(l,(0,0),s);_c[f]=((b(3.5)-b(14)).astype(np.float32),b(2).astype(np.float32),g)
    return _c[f]
smp=lambda a,p:cv2.remap(a,p[:,0].astype(np.float32),p[:,1].astype(np.float32),1).ravel()
def prof(a,P,o):   # brightness across the line at offsets o
    t=np.gradient(P,axis=0);n=np.c_[-t[:,1],t[:,0]]/np.hypot(*t.T)[:,None];return np.stack([smp(a,P+k*n) for k in o])
O=np.arange(-14,15,2)
def step(P,f,h):
    """register the across-line profiles of frame f in frame h: shift, turn, stretch"""
    A=prof(soft(f)[0],P,O);c=P.mean(0);best=None
    def mv(q):a=np.deg2rad(q[2]);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])*(1+q[3]/100);return (P-c)@R.T+c+q[:2]
    r=lambda q:np.r_[((prof(soft(h)[0],mv(q),O)-A)*40).ravel(),q[2]/8,q[3]/10]
    for x in(-12,-4,4,12):
        for y in(-15,-5,5,15):
            s=least_squares(r,[x,y,0,0],diff_step=1e-2,max_nfev=25,loss="soft_l1")
            if best is None or s.cost<best.cost:best=s
    M=mv(best.x);return M,float(np.corrcoef(prof(soft(h)[0],M,O).ravel(),A.ravel())[0,1])
def depth(P,f):v=prof(soft(f)[1],P,[-14,-12,0,12,14]);return float((v[[0,1,3,4]].mean(0)-v[2]).mean())   # how much darker than its sides (log)
if __name__=="__main__":
    out={}
    for n,P0 in B.items():
        P0=rs(P0);T={42716:(P0,1.,0.)}
        for d in(1,-1):
            f=42716;P=P0
            while f+d in C5:
                Q,r=step(P,f,f+d);b,_=step(Q,f+d,f);e=float(np.hypot(*(b-P).T).mean());f+=d;P=Q;T[f]=(P,r,e);
                if r<.5 or e>5 or depth(P,f)<.015:break
        out[n]={f:dict(pts=T[f][0].round(1).tolist(),r=round(T[f][1],2),back=round(T[f][2],1),depth=round(depth(T[f][0],f),3)) for f in sorted(T)};print(n,min(T),max(T),[(f,v["r"],v["back"],v["depth"],[round(float(q)) for q in np.mean(v["pts"],0)]) for f,v in out[n].items()][::3])
    json.dump(out,open(D+"detect/track5.json","w"))
    F=[42704,42708,42712,42716,42720,42724];R=[]
    for f in F:
        a=cv2.cvtColor(cv2.createCLAHE(3.,(8,8)).apply(np.minimum(im(f),190)),8);z=cv2.resize(a[420:760,150:560],None,fx=1.6,fy=1.6)
        for n,c in(("band 1",(255,170,40)),("band 2",(60,220,255))):
            v=out[n].get(f)
            if v:cv2.polylines(z,[((np.array(v["pts"])-[150,420]+.5)*1.6).astype(np.int32)],0,c,2,16)
        cv2.putText(z,str(f),(8,26),0,.8,(80,255,255),2);R.append(z)
    cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[:3]),np.hstack(R[3:])]))
