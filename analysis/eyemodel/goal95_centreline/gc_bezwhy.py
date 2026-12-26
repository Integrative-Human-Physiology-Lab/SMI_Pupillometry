"""WHY do lashes started at the truth drift? One ingredient of the synthetic image swapped at a time (development layouts, oracle start). usage: gc_bezwhy.py S1 ..."""
from gc_bezceil import *
import mc2_render as RD
l=8.
V0=np.load(OUT+"synth_vis.npz")
for tag in sys.argv[1:]:
    z=np.load(OUT+f"synth_{tag}.npz"); H=pickle.load(open(OUT+f"trace_{tag}.pkl","rb"))["I"].shape[0]; I=z["I"][:H]; mask=z["mask"][:H]; Bg=z["B"][:H]; T=z["T"][:H]; V=z["vis"] if "vis" in z else V0[tag]; vis=[r for q,v in zip(z["px"],V) for r in visruns(q,v,z["mask"])]; C=[BZ.bez_of(v) for v in vis]; de=lambda g:RD.dec(torch.tensor(np.asarray(g,np.float32))).numpy(); en=lambda y:RD.enc(torch.tensor(np.asarray(y,np.float32))).numpy(); yl=[float(x) for x in (de(np.array([8.]))[0],)][0]
    cl=en(de(Bg)*T+yl*(1-T)); n=I-cl; print(tag,"check: image minus noiseless synthesis, sd in the band",n[mask].std().round(2),flush=True); Bs=cv2.GaussianBlur(Bg,(0,0),14); print("   true background: rms of structure finer than ~28 px",(Bg-Bs)[mask].std().round(2),"grey")
    for nm,X in (("full image",I),("no noise",cl),("smooth background + noise",en(de(Bs)*T+yl*(1-T))+n),("smooth background, no noise",en(de(Bs)*T+yl*(1-T)))):
        It=torch.as_tensor(X,device="cuda",dtype=torch.float32); M=torch.as_tensor(mask,device="cuda",dtype=torch.float32); h=BZ.fitb(It,M,C,its=300,move=False); f=BZ.fitb(It,M,C,its=500); rt=h["T"]-T; print(f"  {nm}: energy held {h['E'].sum():.0f} free {f['E'].sum():.0f} | rms residual held {(h['model']-X)[mask].std():.2f} free {(f['model']-X)[mask].std():.2f} grey; transmission error held {rt[mask].std():.3f}, background error held {(h['B']-Bg)[mask].std():.1f} (mean {(h['B']-Bg)[mask].mean():.1f}) grey"); save(f,"Sx",X,mask); report(nm+", free",'Sx',vis)
