"""write the lash line corrected from the pictures: blend/top_patch.npz (old line kept where the match is not sure, eased in over the neighbours)"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lidpatch import *
B=os.environ["LASH_DATA"]+"/blend/";z=np.load(B+"top.npz");T=z["top"].astype(float).copy();ix={int(f):i for i,f in enumerate(z["f"])};n=T.shape[1]
for c,F in (rt.FF.items() if isinstance(rt.FF,dict) else enumerate(rt.FF)):
    D=np.full((len(F),787),np.nan)
    for i,f in enumerate(F):
        q=line(F[11],f)[0]
        if q is not None:D[i]=q-T[ix[f]][:787]
    ok=~np.isnan(D[:,0]);w=np.array([np.where(ok)[0][np.abs(np.where(ok)[0]-i).argmin()] for i in range(len(F))]);g=np.abs(w-np.arange(len(F)))
    for i,f in enumerate(F):d=D[w[i]]*np.exp(-(g[i]/3.)**2);T[ix[f],:787]+=d;T[ix[f],787:]+=d[-1]
    st=np.abs(np.diff(np.array([T[ix[f],:787] for f in F]),axis=0)).max(1);print("clip %d: corrected from pictures %d of %d frames, other frames %s, biggest one-frame step among corrected %.0f px"%(c+1,ok.sum(),len(F),np.where(~ok)[0]+1,st[ok[1:]&ok[:-1]].max()))
np.savez(B+"top_patch.npz",**{k:(T.astype(z["top"].dtype) if k=="top" else z[k]) for k in z.files})
