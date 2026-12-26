"""Background stiffness and darkness knots: oracle start AND trace start on development layouts. usage: gc_bezbg.py S1 S2"""
from gc_bezceil import *
V0=np.load(OUT+"synth_vis.npz")
for tag in sys.argv[1:]:
    z=np.load(OUT+f"synth_{tag}.npz"); old=pickle.load(open(OUT+f"trace_{tag}.pkl","rb")); I,mask=old["I"],old["mask"]; V=z["vis"] if "vis" in z else V0[tag]; vis=[r for q,v in zip(z["px"],V) for r in visruns(q,v,z["mask"])]; It=torch.as_tensor(I,device="cuda",dtype=torch.float32); M=torch.as_tensor(mask,device="cuda",dtype=torch.float32); C=[BZ.bez_of(v) for v in vis]; print(tag,flush=True)
    for KB,bgw,KD,st in ((28,2,4,1),(20,2,4,1),(14,2,4,1),(14,20,4,1),(14,100,4,1),(10,100,4,1),(14,20,7,1),(14,20,4,10)):
        BZ.KD=KD; f=BZ.fitb(It,M,C,its=500,KB=KB,bgw=bgw,stiff=st); d=np.concatenate([np.linalg.norm(p-q,axis=1) if len(p)==len(q) else seg_dist(p,q)[0] for p,q in zip(f["P"],vis)]); save(f,"Sy",I,mask); print(f"  knots {KB} bg weight {bgw} dark knots {KD} stiff {st}: energy {f['E'].sum():.0f}, own-lash drift median {np.median([np.median(seg_dist(p,resample(np.asarray(q,float)))[0]) for p,q in zip(f['P'],vis)]):.2f}, background error {(f['B']-z['B'][:I.shape[0]])[mask].std():.1f}"); report("oracle start",'Sy',vis)
