"""Repeatability with FIXED identity but INDEPENDENT starts: each stack's refit starts from T's curves + its own random offset (sd 1.2 px), so the shared start
cannot make two stacks agree. Also: the part that is a smooth misregistration between the stacks (removed with a 5-parameter affine-like normal-offset fit)."""
import gc_local as L; from gc_local import *
O={}
fs={k:refit(*load(k),[perturb(P,np.random.default_rng(1000+17*i+j)) for j,P in enumerate(TT)],bend=100.,KB=28) for i,k in enumerate(("T","H1","H2"))}; sp=[spacing(TT,i) for i in range(len(TT))]
for a,b in (("H1","T"),("H2","T"),("H2","H1")):
    O[f"{a}-{b}"]=rep(f"INDEP START {a} vs {b}",fs[a],fs[b]["P"],sp); X,Y,W=[],[],[]
    for P,Q,c in zip(fs[a]["P"],fs[b]["P"],fs[a]["con"]):
        D=np.linalg.norm(P[:,None]-Q[None],axis=2); k=D.argmin(1); t=tang(Q)[k]; n=np.stack([-t[:,1],t[:,0]],1); s=((P-Q[k])*n).sum(1); x=P/500-1; m=c>=4; f=np.stack([np.ones(len(P)),x[:,0],x[:,1],x[:,0]**2,x[:,0]*x[:,1]],1); X.append(np.concatenate([f*n[:,:1],f*n[:,1:]],1)[m]); Y.append(s[m])
    X,Y=np.concatenate(X),np.concatenate(Y); w=np.ones(len(Y))
    for _ in range(20): q=np.linalg.lstsq(X*w[:,None],Y*w,rcond=None)[0]; r=Y-X@q; w=1/np.sqrt(1+(r/.3)**2)
    O[f"{a}-{b}"].update(after_lowdof_registration=dict(mean=round(float(abs(r).mean()),3),med=round(float(np.median(abs(r))),3),before=round(float(abs(Y).mean()),3),robust_sd=round(float(1.4826*np.median(abs(r))),3))); print("   low-dof registration removed:",O[f"{a}-{b}"]["after_lowdof_registration"],flush=True)
json.dump(O,open(OUT+"indep.json","w"),indent=1)
