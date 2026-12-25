"""Step 1d: synthetic f531 with KNOWN lash centrelines at the real density: the 302 fitted 3D strands (their own depth, width, taper, darkness) rendered
by the full mc2 renderer (occlusion, defocus, PSF) on a smooth lash-free background, plus noise with the real stack's spatial statistics.
S0: strands as fitted; S1, S2: every strand jittered (3D shift 0.5 mm sd, depth +-2 mm, darkness redrawn) so that the layout is new."""
from gc_common import *
import mc2_gpu; mc2_gpu.acquire("goal95 synth")
import torch, mc2_scene as SC, mc2_render as RD
RD.FOCUS,RD.APER,RD.SIG0=81.7,.5,1.06; dev=RD.dev; z=np.load(DA.OUT+"step4/ens2_s2_perlash/closed.npz"); scene=SC.Scene(); Rf=RD.Renderer(scene)
src=open(os.path.join(HERE,"..","montecarlo_v2","mc2_perlash.py")).read(); import math, torch.nn.functional as Fn
a=src.index("def lash_pv("); exec(src[a:src.index("# ----",a)])
B0=np.nan_to_num(z["f531_B"]); bz=np.load(DA.OUT+"bg/bg_motion.npz")["B_stack"][:575]; m=np.isfinite(bz)&(bz>0)
B=cv2.morphologyEx(bz.astype(np.float32),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); B=cv2.GaussianBlur(B,(0,0),7)      # smooth: holds no lash-scale line
T1,H1_=[np.load(OUT+f"stack_{k}.npz")["mean"][:575] for k in ("T","H1")]; ns=(T1-H1_)/np.sqrt(2); ns=ns-cv2.GaussianBlur(ns,(0,0),20); ns=np.clip(ns,-3,3); l=float(RD.dec(8.0)); mask=DA.band_mask()[:575]; view=[RD.View(scene.cam,x0,y0,w,h,ss=3) for _,x0,y0,w,h,_ in DA.tiles()]
fw=np.asarray(scene.cam.fwd,float)
for k in range(3):
    rng=np.random.default_rng(100+k); P=z["P3"].astype(np.float64).copy(); rho=z["rho_pv"].copy()
    if k: P+=rng.normal(0,.5,(len(P),1,3)); P+=(rng.uniform(-2,2,(len(P),1))*fw[None])[:,None]; rho=np.clip(rho*np.exp(rng.normal(0,.3,(len(P),1))),0,.95)
    Pt=torch.tensor(P,dtype=torch.float32,device=dev); Ts=np.ones((575,DA.W),np.float32)
    with torch.no_grad():
        for v,(nm,x0,y0,w,h,(c0,c1)) in zip(view,DA.tiles()): t=lash_pv(Rf,v,Pt,torch.tensor(z["R"],device=dev),torch.tensor(rho,device=dev,dtype=torch.float32)).cpu().numpy(); Ts[y0:y0+h,c0:c1]=t[:,c0-x0:c1-x0]
        px=view[0].proj(Pt.reshape(-1,3))[0].reshape(len(P),-1,2).cpu().numpy()
    Y=RD.dec(torch.tensor(B)).numpy() if torch.is_tensor(RD.dec(torch.tensor(B))) else RD.dec(B); I=RD.enc(torch.tensor(Y*Ts+l*(1-Ts))).numpy()+np.roll(ns,(0,137),(0,1))
    dep=((P-np.asarray(scene.cam.pos,float))@fw).mean(1); np.savez_compressed(OUT+f"synth_S{k}.npz",I=I.astype(np.float32),mask=mask,px=px,rho=rho,depth=dep,B=B,T=Ts,R=z["R"]); print(k,"done",dep.min(),dep.max(),"noise sd",ns[mask].std())
