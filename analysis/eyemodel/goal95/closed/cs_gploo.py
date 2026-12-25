"""choose the train-only latent predictor by leave-one-out on TRAIN latents (gap >= 4 frames to mimic held-out spacing). CPU."""
import sys, numpy as np, itertools
O="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"; z=np.load(O+sys.argv[1]); cp=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/pose/C1_closedM.npz"); ci={int(g):i for i,g in enumerate(cp["frames"])}
t=z["TR"].astype(float); Z=z["z"]; P=np.array([cp["pose"][ci[int(g)]] for g in t]); pr=z["p"][:,[0,2,3,4]]-P; Y=np.c_[Z/Z.std(0),pr/pr.std(0)]; nz_=Z.shape[1]
d2=((P[:,None]-P[None])/np.array([.8,.5,.3,.3]))**2; d2=d2.sum(-1); dt=(t[:,None]-t[None])**2
def loo(tl,ps,nz,wt):
    K=wt*np.exp(-.5*dt/tl**2)+(1-wt)*np.exp(-.5*d2/ps**2); e=[]
    for i in range(len(t)):
        k=np.abs(t-t[i])>=4; mu=Y[k].mean(0); e.append(Y[i]-mu-K[i,k]@np.linalg.solve(K[np.ix_(k,k)]+nz*np.eye(k.sum()),Y[k]-mu))
    e=np.array(e); return np.sqrt((e[:,:nz_]**2).mean()),np.sqrt((e[:,nz_:]**2).mean())
R=[(loo(*a),a) for a in itertools.product((6,10,20,40,80),(.5,1,2,4),(.01,.03,.1,.3),(.3,.5,.8))]
for r in sorted(R,key=lambda r:r[0][0])[:5]: print("z",np.round(r[0],3),r[1])
for r in sorted(R,key=lambda r:r[0][1])[:3]: print("p-refinement",np.round(r[0],3),r[1])
print("current",loo(20,1,.1,.5))
i_=[np.interp(t[i],np.delete(t,i),np.delete(Y[:,0],i)) for i in range(len(t))]; print("linear interp z0", np.sqrt(np.mean((np.array(i_)-Y[:,0])**2)), "zero-refinement baseline 1.0")
