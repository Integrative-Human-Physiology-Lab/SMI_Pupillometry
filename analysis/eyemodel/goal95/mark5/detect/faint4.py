# faint3 with noise measured locally (odd minus even frames, smoothed over ~25 px) and more neighbour frames; test skips places already marked
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import faint3 as T3
from faint3 import *
def blur(t,s=12):
    n=int(3*s)|1;k=torch.exp(-.5*((torch.arange(n,device=dev)-n//2)/s)**2);k=(k/k.sum())[None,None];o=torch.isfinite(t).float();t=torch.nan_to_num(t)[:,None];o=o[:,None];c=lambda a:TF.conv2d(TF.conv2d(a,k[...,None],padding=(n//2,0)),k[:,:,None],padding=(0,n//2));return (c(t)/c(o).clamp(min=1e-3))[:,0]
def score4(r,z,l,noise=False,floor=.0012):
    zt=torch.tensor(z,device=dev);R=filt(1+r["d"] if noise else r["g"],r["db"] if noise else r["b"],l);R=torch.where(zt,R,torch.nan)
    if "d" in r:D=filt(1+r["d"],r["db"],l);D=torch.where(zt,D,torch.nan);sd=(blur(D**2)).sqrt().clamp(min=floor);sd=torch.where(sd<=floor*1.0001,torch.full_like(sd,floor),sd)
    else:sd=torch.full_like(R,.006)
    s=torch.nan_to_num(R/sd,nan=-9);v,i=s.max(0);return v.cpu().numpy(),torch.nan_to_num(R).gather(0,i[None])[0].cpu().numpy()
if __name__=="__main__":
    import mc2_gpu;mc2_gpu.acquire("faint shadows mark5")
    try:
        t=time.time();y,x=np.mgrid[0:1080,0:787].astype(np.float32);FS=[f for c,f in L.V.L if c in(0,1,2,4)][::5];LV=(.01,.02,.03,.05)
        print("frames averaged | noise | Z | found at 1 2 3 5 % (places not marked before) | noise-only marks px | real marks px")
        for half in(3,5):
            A.OFF=tuple(range(-half,half+1));O={};n=0;rng=np.random.default_rng(0)
            for f in FS:
                G=geo(f);r=prep(f)
                if r["n"]<6:continue
                P=spots(f,G,rng,r["b"],3);base={}
                for nm,sc in(("one",score),("local",score4)):
                    v,d=sc(r,G[2],44);vn,dn=sc(r,G[2],44,True)
                    for Z in(3,3.5,4,5):base[nm,Z]=marks(v,d,G,Z,.004);O.setdefault((nm,Z,"n"),[]).append(marks(vn,dn,G,Z,.004).sum());O.setdefault((nm,Z,"a"),[]).append(base[nm,Z].sum())
                for cx,y0 in P:
                    n+=1
                    for p in LV:
                        m=np.exp(-.5*((x-cx-.15*(y-y0))/5.)**2)*np.clip((y-y0+20)/10,0,1)*np.clip((y0+100-y)/20,0,1);core=(m>.6)&(y>y0+10)&(y<y0+75);rp=prep(f,(1-p*m).astype(np.float32))
                        for nm,sc in(("one",score),("local",score4)):
                            v,d=sc(rp,G[2],44)
                            for Z in(3,3.5,4,5):
                                if base[nm,Z][core].mean()<.15:O.setdefault((nm,Z,p),[]).append(marks(v,d,G,Z,.004)[core].mean()>=.5)
            for nm in("one","local"):
                for Z in(3,3.5,4,5):print(2*half+1,nm,Z,"|",*["%3.0f"%(100*np.mean(O[nm,Z,p])) for p in LV],"(%d places) |"%len(O[nm,Z,.05]),"%5.0f | %6.0f"%(np.mean(O[nm,Z,"n"]),np.mean(O[nm,Z,"a"])),flush=True)
        print("%.0f s"%(time.time()-t))
    finally:mc2_gpu.release()
