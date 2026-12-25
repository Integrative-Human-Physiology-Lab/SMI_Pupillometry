"""Repeated synthetic stacks: the SAME known lashes (layouts S1, S2 of gc_synth.py) with K independent draws of the real stack noise (T-H1 residual, rolled / flipped).
-> synth_S<k>n<jj>.npz (I, mask). CPU only. The background and the lashes do not change between draws, so averaging these is the BEST CASE: no warp error, no lash movement."""
from gc_common import *
K=17; T,H=[np.load(OUT+f"stack_{k}.npz")["mean"][:575] for k in("T","H1")]; ns=(T-H)/np.sqrt(2); ns=np.clip(ns-cv2.GaussianBlur(ns,(0,0),20),-3,3)
for k in (1,2):
    z=np.load(OUT+f"synth_S{k}.npz"); clean=z["I"]-np.roll(ns,(0,137),(0,1)); rs=np.random.default_rng(500+k)
    for j in range(K):
        n=ns[::(-1 if j%2 else 1),::(-1 if (j//2)%2 else 1)]; n=np.roll(n,(int(rs.integers(0,575)),int(rs.integers(0,DA.W))),(0,1)); np.savez_compressed(OUT+f"synth_S{k}n{j:02d}.npz",I=(clean+n).astype(np.float32),mask=z["mask"])
    print(k,"clean residual texture sd",float((clean-cv2.GaussianBlur(clean,(0,0),.8))[z["mask"]].std()))
