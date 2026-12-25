"""Synthetic lashes with known centrelines PLANTED IN THE REAL stack T (coordinator / RESEARCH.md): 40 strands of the fitted set, jittered as S1/S2 and
moved 15-60 px along the lid, rendered by the full mc2 renderer, multiplied onto the real pixels. Truth = their projections. -> synth_P0, P1"""
import re; s=open("gc_synth.py").read()
s=s[:s.index("for k in range(3):")]; exec(s)
S=np.load(OUT+"stack_T.npz"); real=S["mean"][:575]; sp=DA.sparkle(real,np.zeros(real.shape,bool)); mk=DA.band_mask()[:575]&~sp; rt=np.asarray(scene.cam.rt,float)
for k in range(2):
    rng=np.random.default_rng(300+k); P=z["P3"].astype(np.float64); vis=(z["rho_pv"].mean(1)>.25); sel=rng.choice(np.where(vis)[0],40,replace=False); P=P[sel]; rho=np.clip(z["rho_pv"][sel],.0,.95); rho=rho*np.clip(rng.uniform(.35,.75,(40,1))/rho.max(1,keepdims=True),0,3)
    P=P+rng.choice([-1,1],(40,1,1))*rng.uniform(.25,1.,(40,1,1))*rt[None,None]; Pt=torch.tensor(P,dtype=torch.float32,device=dev); Ts=np.ones((575,DA.W),np.float32)
    with torch.no_grad():
        for v,(nm,x0,y0,w,h,(c0,c1)) in zip(view,DA.tiles()): t=lash_pv(Rf,v,Pt,torch.tensor(z["R"][sel],device=dev),torch.tensor(rho,device=dev,dtype=torch.float32)).cpu().numpy(); Ts[y0:y0+h,c0:c1]=t[:,c0-x0:c1-x0]
        px=view[0].proj(Pt.reshape(-1,3))[0].reshape(40,-1,2).cpu().numpy()
    Y=RD.dec(torch.tensor(real)).numpy(); I=RD.enc(torch.tensor(Y*Ts+l*(1-Ts))).numpy(); np.savez_compressed(OUT+f"synth_P{k}.npz",I=I.astype(np.float32),mask=mk,px=px,rho=rho,T=Ts,depth=((P-np.asarray(scene.cam.pos,float))@fw).mean(1)); print(k,"planted")
