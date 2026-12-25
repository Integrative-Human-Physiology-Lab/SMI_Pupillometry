"""own visible opacity (1 - T of the strand ALONE, lid / head occlusion included) at every truth vertex of the synthetic sets -> synth_vis.npz"""
s=open("gc_synth.py").read(); s=s[:s.index("for k in range(3):")]; exec(s); O={}
for t in ("S0","S1","S2","P0","P1"):
    rng=np.random.default_rng((100 if t[0]=="S" else 300)+int(t[1])); k=int(t[1]); P=z["P3"].astype(np.float64).copy(); rho=z["rho_pv"].copy(); Rr=z["R"]
    if t[0]=="S":
        if k: P+=rng.normal(0,.5,(len(P),1,3)); P+=(rng.uniform(-2,2,(len(P),1))*fw[None])[:,None]; rho=np.clip(rho*np.exp(rng.normal(0,.3,(len(P),1))),0,.95)
    else:
        rt=np.asarray(scene.cam.rt,float); sel=rng.choice(np.where(z["rho_pv"].mean(1)>.25)[0],40,replace=False); P=P[sel]; rho=np.clip(z["rho_pv"][sel],.0,.95); rho=rho*np.clip(rng.uniform(.35,.75,(40,1))/rho.max(1,keepdims=True),0,3); P=P+rng.choice([-1,1],(40,1,1))*rng.uniform(.25,1.,(40,1,1))*rt[None,None]; Rr=Rr[sel]
    Pt=torch.tensor(P,dtype=torch.float32,device=dev); px=view[0].proj(Pt.reshape(-1,3))[0].reshape(len(P),-1,2).cpu().numpy(); ref=np.load(OUT+f"synth_{t}.npz")["px"]; assert np.abs(px-ref).max()<1e-2,(t,np.abs(px-ref).max()); vis=np.zeros(px.shape[:2],np.float32)
    with torch.no_grad():
        for i in range(len(P)):
            q=px[i]; x0,y0=np.floor(q.min(0)).astype(int)-12; x1,y1=np.ceil(q.max(0)).astype(int)+13; x0,y0=max(0,x0),max(0,y0); x1,y1=min(DA.W,x1),min(575,y1)
            if x1-x0<8 or y1-y0<8: continue
            T=lash_pv(Rf,RD.View(scene.cam,x0,y0,x1-x0,y1-y0,ss=3),Pt[i:i+1],torch.tensor(Rr[i:i+1],device=dev),torch.tensor(rho[i:i+1],device=dev,dtype=torch.float32)).cpu().numpy(); vis[i]=1-cv2.remap(T,(q[None,:,0]-x0).astype(np.float32),(q[None,:,1]-y0).astype(np.float32),cv2.INTER_LINEAR,borderValue=1.)[0]
    O[t]=vis; print(t,"visible (>=0.08) share of vertices",(vis>=.08).mean().round(3),"strands with >=5 visible vertices",((vis>=.08).sum(1)>=5).sum(),flush=True)
np.savez(OUT+"synth_vis.npz",**O)
