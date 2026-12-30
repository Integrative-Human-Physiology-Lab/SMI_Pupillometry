"""which mix of our tools rebuilds the lashes best? clip left out, same tracer, same training for all. usage: exam.py [set names ...]
covered = traced lash points with a found line on it (4 px, 20 deg); right = found points, inside the area of the traced lashes, that lie on a traced lash (lower limit: not every lash was traced); whole = traced lashes with 70 % under ONE found line; outside = found length outside the area, per frame."""
from blend import *;from scipy.spatial import cKDTree;import pickle,time
from tracer import on,an,judge,one;from concurrent.futures import ProcessPoolExecutor
OFF=(-.5,.5,1.5,2.5,3.5,4.5)
if __name__=="__main__":
    mc2_gpu.acquire("lash blend exam");T_=traced();rng=np.random.default_rng(0);S={f:samples(T_[f],rng) for f in FULL};names=sys.argv[1:] or list(SETS);ks=sorted({k for n in names for k in SETS[n]});XS={}
    t0=time.time()
    for f in FULL:
        s=torch.tensor(S[f][:,:3]).round().long().to(dev)
        for k in ks:
            try:fe=feats(f,k)
            except Exception as e:raise SystemExit(f"no view {k} {f} {e!r}")
            XS[f,k]=fe[s[:,2],:,s[:,1],s[:,0]].float();del fe
        print(f,"features %.0f s"%(time.time()-t0),flush=True)
    R=pickle.load(open('exam.pkl','rb')) if len(sys.argv)>1 and os.path.exists('exam.pkl') else {};EX=ProcessPoolExecutor(8)
    for nm in names:
        K=SETS[nm];r={};J=[]
        for c in sorted(set(CLIP.values())):
            tr=[f for f in FULL if CLIP[f]!=c];X=torch.cat([torch.cat([XS[f,k] for k in K],1) for f in tr]);y=torch.tensor(np.concatenate([S[f][:,3] for f in tr]),device=dev).float();w=torch.tensor(np.concatenate([S[f][:,4] for f in tr]),device=dev).float();nets=train(X,y,w)
            for f in [f for f in FULL if CLIP[f]==c]:
                L=run(nets,f,K).astype(np.float32);J+=[((f,o),EX.submit(one,(L,o,T_[f]))) for o in OFF]
        for k_,q in J:r[k_]=q.result()
        R[nm]=r;t=lambda o:np.mean([r[f,o][0] for f in FULL],0);best=max(OFF,key=lambda o:2*t(o)[0]*t(o)[1]/max(t(o)[0]+t(o)[1],1e-9));a=t(best);print("%-30s at %+.1f: covered %.2f right %.2f both %.2f | whole %.2f | outside %.0f px | lines %.0f | per clip both %s | %.0f s"%(nm,best,a[0],a[1],2*a[0]*a[1]/(a[0]+a[1]+1e-9),*a[2:],np.round([np.mean([2*x[0]*x[1]/(x[0]+x[1]+1e-9) for x in [r[f,best][0] for f in FULL if CLIP[f]==c]]) for c in sorted(set(CLIP.values()))],2),time.time()-t0),flush=True);pickle.dump(R,open("exam.pkl","wb"))
    EX.shutdown();mc2_gpu.release();print("EXAMDONE")
