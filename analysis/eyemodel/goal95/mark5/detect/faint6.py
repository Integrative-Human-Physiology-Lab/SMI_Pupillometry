# stripe detector on the cleaner picture (boost2). Seeds need score > ZH, grown down to ZL. Planted-stripe test on clips 1 2 3 5, then the view for all frames
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import faint5
from faint4 import *
import boost2 as Q
from skimage.filters import apply_hysteresis_threshold as hyst
def marks6(v,d,G,ZL,ZH,MIN):
    l,o,z,reach=G;h=hyst(np.where(d>MIN,v,-9),ZL,ZH);on=(cv2.resize(h.astype(np.float32),(787,1080))>.5)&~l;k,Lb,St,_=cv2.connectedComponentsWithStats(on.astype(np.uint8));ok=np.zeros(k,bool)
    for i in range(1,k):
        x0,y0,w,h_,ar=St[i]
        if ar<150 or h_<26 or w>1.3*h_ or ar<.12*w*h_:continue
        t=Lb[y0:y0+max(12,h_//4),x0:x0+w]==i;ok[i]=(reach[y0:y0+t.shape[0],x0:x0+w]&t).any()
    return ok[Lb]
def sc(r,z):
    if r["n"]>=4:return score4(r,z,44,floor=.0016)
    q={k:v for k,v in r.items() if k not in("d","db")};return score4(q,z,44)
SET=[(2.5,4,.004),(3,4,.004),(3,5,.004),(3,5,.006),(3.5,6,.006),(4,8,.006)]
if __name__=="__main__":
    import mc2_gpu;mc2_gpu.acquire("faint view mark5")
    try:
        t=time.time();rng=np.random.default_rng(0);y,x=np.mgrid[0:1080,0:787].astype(np.float32);O={}
        for f in [f for c,f in L.V.L if c in(0,1,2,4)][::4]:
            G=geo(f);r=Q.make(f);v,d=sc(r,G[2]);g=("several" if r["n"]>=4 else "few");base={s:marks6(v,d,G,*s) for s in SET}
            for s in SET:O.setdefault((g,s,"a"),[]).append((base[s]&~G[1]).sum())
            for cx,y0 in spots(f,G,rng,r["b"],2):
                for p in(.01,.02,.03,.05):
                    m=np.exp(-.5*((x-cx-.15*(y-y0))/5.)**2)*np.clip((y-y0+20)/10,0,1)*np.clip((y0+100-y)/20,0,1);core=(m>.6)&(y>y0+10)&(y<y0+75);q=dict(r);h=r["g"]*(1-p*m).astype(np.float32);q["g"]=(h/np.maximum(Q.fill(h,r["b"],30)/np.maximum(Q.fill(r["g"],r["b"],30),.2),.2)).astype(np.float32);v,d=sc(q,G[2])
                    for s in SET:
                        if base[s][core].mean()<.15:O.setdefault((g,s,p),[]).append(marks6(v,d,G,*s)[core].mean()>=.5)
        print("neighbours | low, high score, least darkness | found at 1 2 3 5 % | places | faint px per frame")
        for g in("several","few"):
            for s in SET:print(g,s,"|",*["%3.0f"%(100*np.mean(O.get((g,s,p),[np.nan]))) for p in(.01,.02,.03,.05)],"|",len(O.get((g,s,.05),[])),"| %.0f"%np.median(O[g,s,"a"]))
        print("test %.0f s"%(time.time()-t));S=(3,5,.004);N=[]
        for c,f in L.V.L:
            G=geo(f);r=Q.make(f);v,d=sc(r,G[2]);on=marks6(v,d,G,*S);dd=cv2.resize(d.astype(np.float32),(787,1080));im=np.zeros((1080,960,3),np.uint8);im[:,:787]=B.paint(f,on,dd,G[1],G[0]);cv2.imwrite(f"v/faintshadow/{f}.png",im);np.savez_compressed(f"detect/maps/faint_{f}.npz",faint=on,dark=dd.astype(np.float16),strong=G[1],lash=G[0])
        print("all %.0f s"%(time.time()-t))
    finally:mc2_gpu.release()
    h=lambda v,f:cv2.imread(f"v/{v}/{f}.png")[380:860,:787];T=[np.hstack([h("shadowboost2",f),h("faintshadow",f)]) for f in(50010,42613,42620,42985,42709,42716,42721)];cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(T),None,fx=.75,fy=.75,interpolation=3))
