# K3: do lashes move together in stable groups? the 42 at their own place per opening; sideways offset per frame (+-4 px) on the finder map, after the flat move of the whole fan. groups must be the same in two openings and in the other two. compared with "near = alike" alone. planted groups first
import numpy as np,pickle
from scipy.ndimage import map_coordinates as mc
from scipy.stats import spearmanr
Z=np.load("detect/_dir_tmp.npz");PR=Z["PR"];HG=Z["HG"];ep=Z["ep"];lo=Z["lo"];K=pickle.load(open("detect/inside_known.pkl","rb"));NB=12;OF=np.arange(-4,4.01,.25);rng=np.random.default_rng(2)
def offs(e):
    F=np.nonzero(np.isin(HG,pickle.load(open("detect/lash_inside.pkl","rb"))[e]["F"]))[0];D=np.full((len(F),42),np.nan);n_=[]
    for i,y in enumerate(K[e]["place"]):
        t=np.gradient(y,axis=0);t/=np.hypot(*t.T)[:,None];n=np.c_[-t[:,1],t[:,0]];n_.append(n.mean(0));b=(np.arctan2(t[:,1],t[:,0])%np.pi)/np.pi*NB;b0=np.floor(b).astype(int)%NB
        if not K[e]["sure"][i]:continue
        for k,f in enumerate(F):
            P=(y-lo)[:,None]+OF[None,:,None]*n[:,None];v=np.maximum(*[mc(PR[f].astype(np.float32).transpose(1,2,0),[P[...,1],P[...,0],np.repeat(((b0+q)%NB)[:,None],len(OF),1)],order=1) for q in(0,1)]).mean(0)
            if v.max()>60:D[k,i]=OF[v.argmax()]
    return D,np.array(n_),np.array([y.mean(0) for y in K[e]["place"]])
E_=[55625,62020,62192,62231];Q={e:offs(e) for e in E_}
def pc(D):   # pair agreement over frames: correlation of offsets, opening middle removed
    D=D-np.nanmedian(D,0);C=np.full((42,42),np.nan)
    for i in range(42):
        for j in range(i+1,42):
            k=np.isfinite(D[:,i])&np.isfinite(D[:,j])
            if k.sum()>=8 and D[k,i].std()>.1 and D[k,j].std()>.1:C[i,j]=np.corrcoef(D[k,i],D[k,j])[0,1]
    return C
def report(nm,Ds):
    C=[pc(D) for D in Ds];a=np.nanmean([C[0],C[2]],0);b=np.nanmean([C[1],C[3]],0);P=np.mean([Q[e][2] for e in E_],0);d=np.hypot(*(P[:,None]-P[None]).transpose(2,0,1));k=np.isfinite(a)&np.isfinite(b);n=np.exp(-d/40);res=lambda v:v-np.polyval(np.polyfit(n[k],v,1),n[k]);r=spearmanr(res(a[k]),res(b[k]))
    print("%-34s pairs %d | same pairs alike in both halves r %.2f | after taking distance out r %.2f (p %.3f) | near (<25 px) pairs %.2f, far %.2f"%(nm,k.sum(),spearmanr(a[k],b[k])[0],r[0],r[1],np.nanmean(((a+b)/2)[k&(d<25)]),np.nanmean(((a+b)/2)[k&(d>60)])));return (a+b)/2,d
mask=[np.isfinite(Q[e][0]) for e in E_];sd=np.nanstd(np.concatenate([Q[e][0]-np.nanmedian(Q[e][0],0) for e in E_]));print("own sideways movement: sd %.2f px"%sd)
g=rng.integers(0,8,42)
for amp in(1.,.6,.3):report("planted 8 groups, share %.1f"%amp,[np.where(m,sd*(np.sqrt(amp)*rng.normal(size=(len(m),8))[:,g]+np.sqrt(1-amp)*rng.normal(size=m.shape)),np.nan) for m in mask])
report("planted, no groups",[np.where(m,sd*rng.normal(size=m.shape),np.nan) for m in mask])
C,d=report("REAL",[Q[e][0] for e in E_]);S=[(C[i,j],i,j,d[i,j]) for i in range(42) for j in range(i+1,42) if np.isfinite(C[i,j])];S.sort(reverse=True);nm=lambda i:str(i) if i<22 else "N%d"%(i-22);print("most alike:",[(nm(i),nm(j),round(c,2),"%d px"%x) for c,i,j,x in S[:14]]);pickle.dump(dict(C=C,d=d,Q=Q),open("detect/move_groups.pkl","wb"))
