# page view v/faintshadow, version 2: 7 frames, local noise, Z 3, stripe 44 px, darkness > .4 %; iris margin 425 px, eye corner cut at x 715
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from faint4 import *
Zo=B.zone;yy,xx=np.mgrid[0:1080,0:787]
def zone2(f):
    z=Zo(f)&(xx<715);p=np.nanmedian(A.P_[max(f-1,0):f+2],0)-np.array([900,0])
    if np.isfinite(p).all():z&=np.hypot(xx-p[0],yy-p[1])>425
    return z&(yy>L.lidband(f)[0][None]+25)
B.zone=zone2
if __name__=="__main__":
    import mc2_gpu;mc2_gpu.acquire("faint view mark5")
    try:
        t=time.time();A.OFF=(-3,-2,-1,0,1,2,3);N=[]
        for c,f in L.V.L:
            G=geo(f);r=prep(f);v,d=score4(r,G[2],44);on=marks(v,d,G,3. if r["n"]>=4 else 4.,.004);dd=cv2.resize(d.astype(np.float32),(787,1080));im=np.zeros((1080,960,3),np.uint8);im[:,:787]=B.paint(f,on,dd,G[1],G[0]);cv2.imwrite(f"v/faintshadow/{f}.png",im);np.savez_compressed(f"detect/maps/faint_{f}.npz",faint=on,dark=dd.astype(np.float16),strong=G[1],lash=G[0]);N.append((c+1,(on&~G[1]).sum()))
        print("frames",len(N),"%.0f s"%(time.time()-t),"faint px per clip (median)",{c:int(np.median([n for k,n in N if k==c])) for c in range(1,6)})
    finally:mc2_gpu.release()
    T=[np.hstack([cv2.imread(f"nets/old/faint_v1_{f}.png" if f in(42721,50010) else f"v/shadowboost/{f}.png")[:,:787],cv2.imread(f"v/faintshadow/{f}.png")[:,:787]])[400:860] for f in(50010,42721,42613,42623,42985,42716)];cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(T),None,fx=.75,fy=.75,interpolation=3))
