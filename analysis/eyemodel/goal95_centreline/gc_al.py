from gc_metric import *; sys.path.insert(0,os.path.join(HERE,"..","montecarlo")); os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import torch, mc_geom as MG, mc2_scene as SC
sc=SC.Scene(); RL=MG.RootLine(); s=torch.linspace(0,RL.length,600); P=RL.torch_xyz(s)[0].cpu().numpy().astype(float); q,zr=sc.cam.proj(P); print("root line depth",zr.min(),zr.max(),"length mm",RL.length,"cam",sc.cam.pos,sc.cam.fwd)
np.savez(OUT+"rootline.npz",s=s.numpy(),P=P,px=q,z=zr); b=DA.border531(); print("root line above border px",np.percentile(np.interp(q[:,0],np.arange(len(b)),b)-q[:,1],[0,25,50,75,100]))
LS=DA.OUT+"lashnet/v3da_20261224_2108/"; a=np.mean([np.load(LS+f"g{g}_lash.npz")["alpha"][:600] for g in range(48683,48690)],0); np.save(OUT+"alpha_mean.npy",a.astype(np.float32))
for t in ("T","H1"):
    ok,al=traces(t); A=np.array([np.median(cv2.remap(a,c["P"][None,:,0].astype(np.float32),c["P"][None,:,1].astype(np.float32),1)) for c in ok]); L=np.array([c["len"] for c in ok]); print(t,"alpha median of traceable: share of px with >=.3",L[A>=.3].sum()/L.sum(),">=.15",L[A>=.15].sum()/L.sum(),np.percentile(A,[10,25,50,75]).round(2))
    if t=="T":
        z=np.load(OUT+"stack_T.npz")["mean"]; im=cv2.cvtColor(cv2.resize(u8(z*1.3),None,fx=2,fy=2),cv2.COLOR_GRAY2BGR); im2=cv2.cvtColor(cv2.resize(u8(a*255),None,fx=2,fy=2),cv2.COLOR_GRAY2BGR)
        for i in (im,): cv2.polylines(i,[np.round(q*2).astype(np.int32)],False,(0,165,255),1)
        for c,v in zip(ok,A): cv2.polylines(im,[np.round(c["P"]*2).astype(np.int32)],False,(0,255,0) if v>=.3 else ((0,255,255) if v>=.15 else (0,0,255)),1,cv2.LINE_AA)
        cv2.imwrite(REV+"alpha_class.png",np.vstack([im[60:860],im2[60:860]]))
