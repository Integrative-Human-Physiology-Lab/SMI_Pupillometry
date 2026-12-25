"""Whole-recording inventory: contiguous still runs (lid AND lash band still) at every lid opening. Stillness from the quarter-res cache: mean |band difference| between
consecutive frames, lash band rotated with the lid (rows from the pupil-side border are not needed: the whole upper half is used). -> runs.json"""
from gc_common import *
Q=np.load(DA.LM+"fullrec/q4_gray.npy",mmap_mode="r"); phi=np.load(DA.LM+"closure/lid_phi.npy"); z=np.load(DA.LM+"fullrec/frames.npz"); pu=z["pupil_full"]; n=len(phi)
mf=OUT+"q4_motion.npy"
if not os.path.exists(mf):
    d=np.full(n,np.nan,np.float32); prev=None
    for a in range(0,n,2000):
        B=np.asarray(Q[a:a+2000,:150,59:420]).astype(np.int16)
        if prev is not None: B=np.concatenate([prev,B]); o=a-1
        else: o=0
        d[o+1:o+len(B)]=np.abs(np.diff(B,axis=0)).mean((1,2)); prev=B[-1:]
    np.save(mf,d)
d=np.load(mf); print("motion pct",np.nanpercentile(d,[5,25,50,75,95]).round(2))
ok=np.isfinite(phi)&(d<np.nanpercentile(d,60)); reasons=dict(total=n,no_lid_angle=int((~np.isfinite(phi)).sum()),moving=int((np.isfinite(phi)&~ok).sum()))
runs=[]; i=0
while i<n:
    if not ok[i]: i+=1; continue
    j=i
    while j+1<n and ok[j+1] and abs(phi[j+1]-phi[i])<.6 and j-i<44 and (j+1)//60*0==0 and j+1!=49380: j+=1
    if j-i+1>=10: runs.append(dict(g0=int(i),g1=int(j),phi=float(np.median(phi[i:j+1])),pupil=np.nanmedian(pu[i:j+1],0).round(1).tolist()))
    i=j+1
u=sum(r["g1"]-r["g0"]+1 for r in runs); reasons.update(still_but_run_shorter_than_10=int(ok.sum()-u),in_runs=u,n_runs=len(runs)); ph=np.array([r["phi"] for r in runs]); print(reasons); print("runs per 3 deg",[(int(a),int(((ph>=a)&(ph<a+3)).sum())) for a in range(-24,33,3)]); json.dump(dict(accounting=reasons,runs=runs),open(OUT+"runs.json","w"))
