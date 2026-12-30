# the misses of all lashes drift alike with the lid height: which ONE shared number removes it? candidates per 100 px of lid lowering: eyeball moves sideways / up-down / in depth, lashes gain height, lashes scale in height. fitted on the other lashes, tested on the lash left out AND lid heights left out for its own height
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import gpu_means as GM
from gpu_means import *
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/shadow_px.py").read().split("R=[]")[0].split("from gpu_means import *")[1])
KS=["50006:14","50006:15","50006:12","50006:18","50006:102"];HT=T(np.arange(1.6,7.01,.1));PF=1.36+(HT-1.36)[:,None]*u[None];lidy=np.array([l[500] for l in L.lid]);z=(lidy-lidy[:8].mean())/100;C0=GM.C.clone();use=range(8)
def tab(k,mode,a):   # mean |distance| per height and lid height, coverage
    e=torch.full((len(HT),8),float("nan"),device=dv);g=torch.zeros((len(HT),8),device=dv)
    for i in use:
        p=L.P[k][i]
        if p is None:continue
        d=torch.zeros(3,device=dv);h=PF
        if mode in("x","y","depth"):d["x y depth".split().index(mode)]=a*z[i]
        elif mode=="height":h=PF+a*z[i]*u[None]
        elif mode=="scale":h=1.36+(PF-1.36)*(1+a*z[i])
        elif mode=="root":h=PF+a*z[i]
        GM.C=C0+d;s=cast(lift(T(p)[None].expand(len(HT),24,2),h),LP["near"]);GM.C=C0;o,m,v=dist(s,i);w=(v&(m>.3)).float();c=v.float().sum(1);ee=((o.abs()*w)+7.*(v.float()-w)).sum(1)/c.clamp(min=1);e[:,i]=torch.where(c>=5,ee,e[:,i]);g[:,i]=c
    return e.cpu().numpy()
def held(E_):   # own height chosen on the other lid heights
    r=[];hh=[]
    for i in use:
        j=[q for q in use if q!=i];n_=np.isfinite(E_[:,j]).sum(1);m=np.where(n_>=4,np.nanmean(np.where(np.isfinite(E_[:,j]),E_[:,j],np.nan),1),np.nan)
        if not np.isfinite(m).any():continue
        b=np.nanargmin(m)
        if np.isfinite(E_[b,i]):r.append(E_[b,i]);hh.append(float(HT[b]))
    return np.mean(r) if r else np.nan,np.median(hh) if hh else np.nan
G={"x":np.arange(-1.5,1.51,.1),"y":np.arange(-1.5,1.51,.1),"depth":np.arange(-3,3.01,.2),"height":np.arange(-2,2.01,.1),"scale":np.arange(-1,1.01,.1),"root":np.arange(-1.5,1.51,.1)}
base={k:held(tab(k,"none",0)) for k in KS};print("now: "," ".join("%s %.2f px (%.1f mm)"%(k[6:],*base[k]) for k in KS),"| mean %.2f"%np.mean([v[0] for v in base.values()]))
for mode,gr in G.items():
    H=np.array([[held(tab(k,mode,a)) for a in gr] for k in KS]);V=H[...,0];o=[];pk=[]
    for q in range(len(KS)):t=np.nanmean(np.delete(V,q,0),0);b=np.nanargmin(t);o.append(V[q,b]);pk.append(gr[b])
    print("%-6s left-out lashes: mean %.2f px |"%(mode,np.mean(o))," ".join("%s %.2f"%(k[6:],x) for k,x in zip(KS,o)),"| number chosen per 100 px",np.round(pk,2),"| own best",np.round(gr[np.nanargmin(V,1)],2),"heights",np.round(H[range(len(KS)),[int(np.argmin(abs(gr-b))) for b in pk],1],1),flush=True)
