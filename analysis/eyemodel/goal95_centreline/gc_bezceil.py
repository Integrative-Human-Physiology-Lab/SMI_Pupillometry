"""CEILING of the stiff joint fit on DEVELOPMENT layouts: start from the TRUE visible lashes (oracle, never a result) and from the current traces; image energy and error of both. usage: gc_bezceil.py S0 ..."""
from gc_metric import *
import mc2_gpu; (None if mc2_gpu._held else mc2_gpu.acquire("goal95 bezier ceiling"))
import torch, gc_bez as BZ
from gc_floor_runs import visruns
from gc_gain import dress
def save(f,tag,I,mask): f=dict(f); f["bg"]=f["bg"].cpu().numpy(); f.update(I=I,mask=mask,resid=np.where(mask,I-f["model"],0),steger=[]); pickle.dump(f,open(OUT+f"trace_{tag}.pkl","wb"))
def report(nm,tag,vis):
    C=traces(tag)[0]; a=summary(score(C,[v for v in vis])); b=summary(score(dress(vis),[c["P"] for c in C])); print(f"  {nm:34s} curves {len(C):3d} px {a['arc_px']:6d} | trace->truth mean {a['ERR_all_mean']:.2f} median {a['err_all_median']:.2f} cov {100*a['COV3']:.0f} %, resolvable {a['ERR_resolvable']} / {a['med_resolvable']} | truth->trace mean {b['ERR_all_mean']:.2f} median {b['err_all_median']:.2f} cov {100*b['COV3']:.0f} %",flush=True); return a,b
if __name__=="__main__":
    V0=np.load(OUT+"synth_vis.npz")
    for tag in sys.argv[1:]:
        z=np.load(OUT+f"synth_{tag}.npz"); old=pickle.load(open(OUT+f"trace_{tag}.pkl","rb")); I,mask=old["I"],old["mask"]; V=z["vis"] if "vis" in z else V0[tag]; vis=[r for q,v in zip(z["px"],V) for r in visruns(q,v,z["mask"])]; It=torch.as_tensor(I,device="cuda",dtype=torch.float32); M=torch.as_tensor(mask,device="cuda",dtype=torch.float32)
        Cv=[BZ.bez_of(v) for v in vis if len(v)>=5]; dev=[np.abs(seg_dist(resample(np.asarray(v,float)),np.stack([(1-u)**3*c[0]+3*u*(1-u)**2*c[1]+3*u*u*(1-u)*c[2]+u**3*c[3] for u in np.linspace(0,1,80)]))[0]).mean() for v,c in zip([v for v in vis if len(v)>=5],Cv)]; r0=(np.sqrt(1+(((old["model"]-I)/1.5)**2))-1)*mask/6; print(f"{tag}: true visible lashes {len(Cv)}, cubic fits them to {np.mean(dev):.3f} px (max {np.max(dev):.2f}); image energy of the current tracer {r0.sum():.0f}",flush=True); report("current tracer",tag,vis)
        for nm,C,mv in (("ORACLE start, positions held",Cv,False),("ORACLE start, everything free",Cv,True),("current traces, one cubic each",[BZ.bez_of(p) for p in old["P"] if len(p)>=12],True)):
            t=time.time(); f=BZ.fitb(It,M,C,its=500,move=mv); print(f"  energy {f['E'].sum():.0f} + prior {f['prior'].sum():.0f}, lashes {len(C)}, value < 3 nats: {(f['val']<3).sum()}, < 10: {(f['val']<10).sum()}, {time.time()-t:.0f}s"); save(f,"Sx",I,mask); report(nm,"Sx",vis)
