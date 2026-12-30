"""lash maps of the mix for every frame of the marking page clips; each clip by nets that never saw that clip (clip 3: nets without clip 0)"""
from blend import *;import time
FR=json.load(open(M+"frames.json"));K=SETS["page: everything"];mc2_gpu.acquire("lash maps");t0=time.time()
for c in(1,2,0,4,3):
    n0=8*len(K);nets=[]
    for q in torch.load(f"mix_without_clip{c if c!=3 else 0}.pt",map_location=dev,weights_only=True):n=Mix(n0,q["mu"],q["sd"]).to(dev);n.load_state_dict(q);nets.append(n.eval())
    for k,f in FR:
        if k!=c or os.path.exists(f"maps/{f}.npy"):continue
        try:np.save(f"maps/{f}.npy",np.clip(run(nets,f,K),-8,8).astype(np.float16))
        except Exception as e:print("failed",f,repr(e)[:120],flush=True)
    print("clip",c,"%.0f s"%(time.time()-t0),flush=True)
mc2_gpu.release();print("MAPSDONE")
