import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from faint3 import *
import mc2_gpu;mc2_gpu.acquire("faint diag")
try:
    rng=np.random.default_rng(0);y,x=np.mgrid[0:1080,0:787].astype(np.float32);R=[]
    for f in [f for c,f in L.V.L if c in(0,1,2,4)][::7]:
        G=geo(f);r=prep(f)
        if r["n"]<6:continue
        v0,d0=score(r,G[2],44);up=lambda a:cv2.resize(a.astype(np.float32),(787,1080))
        for cx,y0 in spots(f,G,rng,r["b"],2):
            for p in(.02,.03,.05):
                m=np.exp(-.5*((x-cx-.15*(y-y0))/5.)**2)*np.clip((y-y0+20)/10,0,1)*np.clip((y0+100-y)/20,0,1);core=(m>.6)&(y>y0+10)&(y<y0+75);rp=prep(f,(1-p*m).astype(np.float32));v,d=score(rp,G[2],44);on=(up((v>3.5)&(d>.005))>.5)&~G[0];n,Lb,S,_=cv2.connectedComponentsWithStats(on.astype(np.uint8));i=np.bincount(Lb[core&on]).argmax() if (core&on).any() else 0;gain=(1-rp["g"]/np.maximum(r["g"],.1))[core].mean()
                R.append((p,on[core].mean()>=.5,marks(v,d,G,3.5,.005)[core].mean()>=.5,(up((v0>3.5)&(d0>.005))>.5)[core].mean(),S[i,2]/S[i,3] if i else np.nan,np.median(up(v)[core]),np.median(up(d)[core]),np.median(up(d0)[core]),gain,(~r["b"])[core].mean()))
    R=np.array(R,float)
    for p in(.02,.03,.05):q=R[R[:,0]==p];print("planted %.0f %%: over limit before rules %.0f %%, after rules %.0f %% | already marked before planting %.0f %% | width/height of its piece median %.1f, > 1.8 in %.0f %% | score %.1f, darkness read %.1f %% (before planting %.1f %%), darkness really added in the average %.1f %%, usable %.0f %%"%(100*p,100*q[:,1].mean(),100*q[:,2].mean(),100*q[:,3].mean(),np.nanmedian(q[:,4]),100*np.nanmean(q[:,4]>1.8),np.median(q[:,5]),100*np.median(q[:,6]),100*np.median(q[:,7]),100*np.median(q[:,8]),100*q[:,9].mean()))
finally:mc2_gpu.release()
