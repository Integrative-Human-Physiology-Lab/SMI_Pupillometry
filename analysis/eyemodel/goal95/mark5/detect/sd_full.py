# iris shadows at FULL resolution: light left as angle x distance from the pupil edge; planted sector shadows, share of bad edge points caught; real shadows: how far they reach
import numpy as np,cv2,warnings;warnings.filterwarnings("ignore")
from scipy.ndimage import map_coordinates as mc
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_iris import P,OP
z=np.load("detect/sd_full.npz");I=z["I"];IX={int(k):i for i,k in enumerate(z["K"])};x0,y0=int(z["x0"]),int(z["y0"]);im=lambda f:I[IX[f]].astype(np.float32);RL=392.
A=np.radians(np.arange(5,176,2));YY,XX=np.mgrid[:800,:800].astype(np.float32)
def edge(g,c):
    g=cv2.GaussianBlur(cv2.medianBlur(g.astype(np.uint8),3).astype(np.float32),(0,0),1.5);c=np.array(c,float);n=np.arange(140,330,.5);R=None
    for _ in range(4):
        v=mc(g,[c[1]+np.sin(A)[:,None]*n,c[0]+np.cos(A)[:,None]*n],order=1,mode="nearest");s=cv2.GaussianBlur(v,(0,0),6,sigmaY=.01);k=np.gradient(s,axis=1)[:,:-50].argmax(1);r=n[k];ok=np.abs(r-np.median(r))<20
        if ok.sum()<45:return None
        M=np.c_[np.cos(A),np.sin(A),np.ones(len(A))];q=np.linalg.lstsq(M[ok],r[ok],rcond=None)[0];ok&=np.abs(r-M@q)<5
        if ok.sum()<45:return None
        q=np.linalg.lstsq(M[ok],r[ok],rcond=None)[0];c=c+q[:2];R=q[2]
    return c[0],c[1],R,float(np.std((r-M@q)[ok]))
TH=np.radians(np.arange(0,360,1.));DD=np.arange(-20,100,1.)
def polar(g,e,Rt):          # angle x distance from the pupil edge, rings stretched so that the iris border fits the target pupil radius Rt
    q=np.where(DD<0,e[2]+DD,e[2]+DD*(RL-e[2])/(RL-Rt));return mc(cv2.GaussianBlur(cv2.medianBlur(g.astype(np.uint8),3).astype(np.float32),(0,0),1.),[e[1]+np.sin(TH)[:,None]*q,e[0]+np.cos(TH)[:,None]*q],order=1,mode="nearest")
E_={}
def lit(f,e):
    S=[]
    for k in z[f"c{f}"]:
        k=int(k)
        if k not in IX:continue
        if k not in E_:E_[k]=edge(im(k),(P[k,0]-x0,P[k,1]-y0))
        if E_[k] and E_[k][3]<2.2 and abs(E_[k][2]-e[2])<25:S.append(polar(im(k),E_[k],e[2]))
    return (np.percentile(np.stack(S),60,axis=0),len(S)) if len(S)>=15 else (None,len(S))
def light(g,e,L):
    p=polar(g,e,e[2]);k=((L<120)&(p<120)).astype(np.float32);B=lambda a:cv2.GaussianBlur(np.vstack([a[-20:],a,a[:20]]),(0,0),1.2,sigmaY=1.5)[20:-20];d=B(p*k)/np.maximum(B(L*k),.5);d[B(k)<.4]=np.nan;lo=slice(40,140);return d/np.nanmedian(d[lo][:,50:90]),p
if __name__=="__main__":
    an=np.arange(35,146,3);T=[];F_=[];BASE={}
    for f in(42620,42622,42624,42626):
        g=im(f);e=edge(g,(P[f,0]-x0,P[f,1]-y0))
        if not e:print(f,"no edge");continue
        L,n=lit(f,e);
        if L is None:print(f,"lit frames",n);continue
        d,p=light(g,e,L);c=d[40:141];print("clip 2 frame %d: radius %.1f px, fit %.2f, %d lit frames | clean lower iris, spread at 3 / 6 / 10 / 20 px from the edge: %s %%"%(f-42608,e[2],e[3],n,[round(100*float(np.nanstd(c[:,20+k])),1) for k in(3,6,10,20)]),flush=True)
        v=np.roll(d,90,0)[:, :];s=np.clip(np.nan_to_num(v[:,20:])*170,0,255).astype(np.uint8);T.append(cv2.resize(s.T[::-1],(1440,320),interpolation=0));cv2.putText(T[-1],"clip 2 frame %d: left to right = right side, bottom, left side, top; bottom row = pupil edge, top = 100 px out"%(f-42608) if 0 else "clip 2 frame %d, light left around the pupil"%(f-42608),(8,24),0,.7,255,2)
        r=np.hypot(XX-e[0],YY-e[1]);t=np.arctan2(YY-e[1],XX-e[0]);nn=np.arange(-30,40,.25)
        def met(h):
            h=cv2.GaussianBlur(h,(0,0),1.5);v=mc(h,[e[1]+np.sin(np.radians(an))[:,None]*(e[2]+nn),e[0]+np.cos(np.radians(an))[:,None]*(e[2]+nn)],order=1);o=[]
            for q in v:
                s=cv2.GaussianBlur(q[None],(0,0),8)[0];g_=np.gradient(s);m=(nn>-15)&(nn<22);k=nn[m][g_[m].argmax()];lo=np.median(q[nn<-18]);hi=np.median(q[(nn>k+8)&(nn<k+18)]);w=np.where((s[:-1]<(lo+hi)/2)&(s[1:]>=(lo+hi)/2))[0];o.append((k,nn[w[np.abs(nn[w]-k).argmin()]] if len(w) else np.nan))
            return np.array(o)
        b=met(g)
        for a in(0.,.1,.2,.4):
            for off in((0,8,16) if a else(0,)):
                for mid in(60,90,120):
                    w=1/(1+np.exp((np.abs(t-np.radians(mid))-np.radians(25))/np.radians(2)));h=np.round(g*(1-a*w/(1+np.exp((r-e[2]-off)/3.2))));e2=edge(h,e[:2])
                    if not e2:continue
                    L2,_=lit(f,e2)
                    if L2 is None:continue
                    d2,_=light(h,e2,L2);fl=np.nanmin(d2[an][:,24:46],1);m=np.abs(met(h)-b)
                    for x_,y_ in zip(fl,m):F_.append((a,off,x_,y_[0],y_[1]))
    F_=np.array(F_)
    for lim in(.92,.88,.84):
        fl=F_[:,2]<lim;k=F_[:,0]==0;print("limit %.2f: flagged on clean frames %.0f %%"%(lim,100*fl[k].mean())," | ".join("%d%% reach %d: %d bad, caught %.0f %%"%(100*a,o,(j:=(F_[:,0]==a)&(F_[:,1]==o)&(F_[:,4]>1)).sum(),100*fl[j].mean() if j.any() else np.nan) for a in(.2,.4) for o in(0,8,16)),"| all planted: mean error %.2f -> %.2f"%(np.nanmean(F_[~k,4]),np.nanmean(F_[~k&~fl,4])))
    cv2.imwrite("nets/chk.png",np.vstack(T))
