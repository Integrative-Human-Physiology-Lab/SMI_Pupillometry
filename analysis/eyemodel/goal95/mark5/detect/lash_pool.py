# Meta 9.2 in our terms: line points of every single frame -> common lash coordinates; within an opening one vote; strong points pull weak ones in ACROSS the hair (mean shift, similar direction only); then votes and the jump tracer. compared with the plain votes on the SAME yardsticks. bandwidths tried: 0 (plain), .7, 1, 1.5 px
import pickle,time
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_jump.py").read();s=s[:s.index("TA=trace(VA)")];exec(s)
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
def pts(eps,shift=None):   # points: x,y,angle of the line (not of its normal), weight = share of the opening's frames
    o=[]
    for e in eps:
        fr=[x for x,k in zip(R,ep) if k==e]
        for _,r,b in fr:
            yx=np.argwhere(r);x=yx[:,::-1].astype(float)
            if shift is not None:x=x+np.array(shift[e][::-1])
            o.append(np.c_[x,(b[yx[:,0],yx[:,1]]+.5)*np.pi/NB+np.pi/2,np.full(len(x),1/len(fr)),np.full(len(x),e)])
    o=np.concatenate(o);m=(o[:,0]>2)&(o[:,0]<W-3)&(o[:,1]>2)&(o[:,1]<H-3);o=o[m];return o[dkA[o[:,1].round().astype(int),o[:,0].round().astype(int)]<32]
def shift_(P,s,sd=.3,it=4):
    x=P[:,:2].copy();th=P[:,2];n=np.stack([-np.sin(th),np.cos(th)],1);d=np.stack([np.cos(th),np.sin(th)],1);t=cKDTree(P[:,:2])
    for _ in range(it):
        nb=t.query_ball_point(x,2.5*s+1,workers=-1);le=np.array([len(q) for q in nb]);i=np.repeat(np.arange(len(x)),le);j=np.concatenate([np.asarray(q,int) for q in nb if len(q)]);D=P[j,:2]-x[i];ac=(D*n[i]).sum(1);al=(D*d[i]).sum(1);da=(th[j]-th[i]+np.pi/2)%np.pi-np.pi/2;w=P[j,3]*np.exp(-ac**2/2/s**2-al**2/2/2.**2-da**2/2/sd**2);x=x+(np.bincount(i,w*ac,len(x))/np.maximum(np.bincount(i,w,len(x)),1e-9))[:,None]*n
    return x
def vol(P,x,eps):   # one vote per opening per place and direction; dilation as before
    V=np.zeros((NB,H,W),np.float32);xi=x.round().astype(int);b=(((P[:,2]-np.pi/2)%np.pi)/np.pi*NB).astype(int)%NB
    for e in eps:
        m=P[:,4]==e;v=np.zeros((NB,H,W),np.float32)
        for q in range(NB):
            k=m&((b==q)|(b==(q+1)%NB)|(b==(q-1)%NB));c=np.zeros((H,W),np.float32);np.maximum.at(c,(xi[k,1].clip(0,H-1),xi[k,0].clip(0,W-1)),0);np.add.at(c,(xi[k,1].clip(0,H-1),xi[k,0].clip(0,W-1)),P[k,3].astype(np.float32));v[q]=cv2.filter2D(c,-1,np.ones((3,3),np.float32))
        V+=(v>=.5)
    return V/len(eps)
al=[np.asarray(c,float) for c in C+CN]
def yard(VA_,VB_,VN,nm):
    global HI,LO
    top=np.quantile(VN.max(0)[(dkA<28)&bd],.999);HI=float(top);LO=float(top*.8);TA=trace(VA_);TN=trace(VN);ok=[x+lo for x,_ in TA if conf(x,VB_)>=.6];nk=sum(conf(x,VB_)>=.6 for x,_ in TN);cv=np.array([cover(c,ok) if ok else 0 for c in al]);tot=sum(np.hypot(*np.diff(x,axis=0).T).sum() for x in ok)
    print("%s: threshold %.2f | traces %d, confirmed %d, length %d px | scrambled %d, confirmed %d | confirmed lashes followed by one trace: mean %.2f, >= .8: %d of 42"%(nm,top,len(TA),len(ok),tot,len(TN),nk,cv.mean(),(cv>=.8).sum()),flush=True);return ok
from scipy.spatial import cKDTree
def cover(c,T,r=2.5):return max((cKDTree(x).query(c)[0]<r).mean() for x in T)
if __name__=="__main__":
    PA,PB,PN=pts(a),pts(b),pts(a,sh);print("points",len(PA),len(PB),flush=True);res={}
    for s_ in(0,.7,1.,1.5):
        t0=time.time();X=[P[:,:2] if s_==0 else shift_(P,s_) for P in(PA,PB,PN)];v=[vol(P,x,e) for P,x,e in zip((PA,PB,PN),X,(a,b,a))];res[s_]=(yard(v[0],v[1],v[2],"half 1, pull %.1f px"%s_),yard(v[1],v[0],v[2],"half 2, pull %.1f px"%s_));print("   %.0f s"%(time.time()-t0))
    pickle.dump(res,open("detect/lash_pool.pkl","wb"))
