"""Synthetic lid motions with KNOWN 3D: the f531 strands (prior depth) moved by (a) a rotation about the globe centre, (b) a pure translation with the same root motion, rendered by the
full renderer on the lash-free background moved with the roots, + real stack noise. -> msyn.npz (images, true displacement of every strand vertex)"""
from gc_common import *
import mc2_gpu; mc2_gpu.acquire("goal95 motion synth")
import torch, math, torch.nn.functional as Fn, mc2_scene as SC, mc2_render as RD
RD.FOCUS,RD.APER,RD.SIG0=81.7,.5,1.06; dev=RD.dev; src=open(os.path.join(HERE,"..","montecarlo_v2","mc2_perlash.py")).read(); a=src.index("def lash_pv("); exec(src[a:src.index("# ----",a)])
z=np.load(OUT+"strands3d_T_ph.npz"); r=np.load(OUT+"strands3d_T_render.npz"); scene=SC.Scene(); Rf=RD.Renderer(scene,occluder_roles=()); view=[RD.View(scene.cam,x0,y0,w,h,ss=2) for _,x0,y0,w,h,_ in DA.tiles()]; B=r["f531_B"]; T,H=[np.load(OUT+f"stack_{k}.npz")["mean"][:575] for k in("T","H1")]; ns=T-H; ns=np.clip(ns-cv2.GaussianBlur(ns,(0,0),20),-3,3)/np.sqrt(2); l=float(RD.dec(8.)); P0=z["P3"].astype(np.float64); cam=scene.cam; root=P0[:,0]
def rx(P,d): a=np.radians(d); c,s=np.cos(a),np.sin(a); return P@np.array([[1,0,0],[0,c,-s],[0,s,c]]).T
def shift(Q): a,_=cam.proj(root); b,_=cam.proj(Q); return np.median(b-a,0)
def render(P): 
    out=np.ones((575,DA.W),np.float32); Pt=torch.tensor(P,dtype=torch.float32,device=dev)
    with torch.no_grad():
        for v,(n,x0,y0,w,h,(c0,c1)) in zip(view,DA.tiles()): t=lash_pv(Rf,v,Pt,torch.tensor(z["R"],device=dev),torch.tensor(z["rho_pv"],device=dev)).cpu().numpy(); out[:,c0:c1]=t[:,c0-x0:c1-x0]
    return out
I=[];D=[];nm=[]; q0,_=cam.proj(P0)
for k,(n_,dy) in enumerate([("still",0)]+[(m,d) for m in ("rot","trans") for d in (-60,-37,-20,20,37)]):
    if n_=="still": P=P0; s=np.zeros(2)
    else:
        a=np.linspace(-8,8,321); sy=np.array([shift(rx(root,x))[1] for x in a]); th=np.interp(dy,sy[np.argsort(sy)],a[np.argsort(sy)]); P=rx(P0,th); s=shift(P[:,0])
        if n_=="trans": P=P0+np.median(P[:,0]-root,0); s=shift(P[:,0])
    Ts=render(P); Bm=cv2.warpAffine(B,np.float32([[1,0,s[0]],[0,1,s[1]]]),(DA.W,575),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); Y=RD.dec(torch.tensor(Bm)).numpy(); im=RD.enc(torch.tensor(Y*Ts+l*(1-Ts))).numpy()+np.roll(ns,(0,90+61*k),(0,1)); q,_=cam.proj(P); I.append(im.astype(np.float32)); D.append((q-q0).astype(np.float32)); nm.append(f"{n_}{dy}"); d=D[-1]; print(nm[-1],"root shift",s.round(1),"tip minus root dy px p10/50/90",np.percentile(d[:,-1,1]-d[:,0,1],[10,50,90]).round(1),flush=True)
np.savez_compressed(OUT+"msyn.npz",I=np.array(I),D=np.array(D),names=nm)
