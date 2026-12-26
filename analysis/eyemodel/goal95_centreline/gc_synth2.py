"""More layouts by the gc_synth.py recipe + own visible opacity (gc_vis.py) in one go; noise rolled differently per layout. usage: gc_synth2.py k0 k1 ...
k 10-21 = TRAINING layouts for the join model, k 3-5 = GATE 1 test layouts (never used before the gate)."""
s=open("gc_synth.py").read(); s=s[:s.index("for k in range(3):")]; exec(s)
for k in [int(a) for a in sys.argv[1:]]:
    rng=np.random.default_rng(100+k); P=z["P3"].astype(np.float64).copy(); rho=z["rho_pv"].copy(); P+=rng.normal(0,.5,(len(P),1,3)); P+=(rng.uniform(-2,2,(len(P),1))*fw[None])[:,None]; rho=np.clip(rho*np.exp(rng.normal(0,.3,(len(P),1))),0,.95); Pt=torch.tensor(P,dtype=torch.float32,device=dev); Rt=torch.tensor(z["R"],device=dev); rt_=torch.tensor(rho,device=dev,dtype=torch.float32); Ts=np.ones((575,DA.W),np.float32)
    with torch.no_grad():
        for v,(nm,x0,y0,w,h,(c0,c1)) in zip(view,DA.tiles()): t=lash_pv(Rf,v,Pt,Rt,rt_).cpu().numpy(); Ts[y0:y0+h,c0:c1]=t[:,c0-x0:c1-x0]
        px=view[0].proj(Pt.reshape(-1,3))[0].reshape(len(P),-1,2).cpu().numpy(); vis=np.zeros(px.shape[:2],np.float32)
        for i in range(len(P)):
            q=px[i]; x0,y0=np.floor(q.min(0)).astype(int)-12; x1,y1=np.ceil(q.max(0)).astype(int)+13; x0,y0=max(0,x0),max(0,y0); x1,y1=min(DA.W,x1),min(575,y1)
            if x1-x0<8 or y1-y0<8: continue
            T=lash_pv(Rf,RD.View(scene.cam,x0,y0,x1-x0,y1-y0,ss=3),Pt[i:i+1],Rt[i:i+1],rt_[i:i+1]).cpu().numpy(); vis[i]=1-cv2.remap(T,(q[None,:,0]-x0).astype(np.float32),(q[None,:,1]-y0).astype(np.float32),cv2.INTER_LINEAR,borderValue=1.)[0]
    n=ns[::(-1 if k%2 else 1)]; n=np.roll(n,(int(rng.integers(0,575)),int(rng.integers(0,DA.W))),(0,1)); Y=RD.dec(torch.tensor(B)).numpy(); I=RD.enc(torch.tensor(Y*Ts+l*(1-Ts))).numpy()+n
    np.savez_compressed(OUT+f"synth_S{k}.npz",I=I.astype(np.float32),mask=mask,px=px,rho=rho,B=B,T=Ts,R=z["R"],vis=vis); print("layout",k,"done",flush=True); mc2_gpu.between()
