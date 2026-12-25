"""Step 4b/5: the 3D strands through the FULL renderer (nvdiffrast tubes, lid occlusion, defocus 81.7 / 0.5, PSF 1.06). Centrelines stay on the fitted curves
(3D shape fixed); per strand width and darkness profiles are refitted on the T stack. Background = cubic field with 28 px knots, refitted per image: cannot hold a
lash. Held out: the H1 / H2 stacks and single registered frames (only the background is refitted, half of the 40 px tiles fitted / the other half scored).
Control = the SAME background without lashes. usage: gc_photo.py <strands name> [its]"""
from gc_common import *
import mc2_gpu; mc2_gpu.acquire("goal95 photo")
import torch, math, torch.nn.functional as Fn, mc2_scene as SC, mc2_render as RD, gc_ribbon as RB
from gc_trace import load
RD.FOCUS,RD.APER,RD.SIG0=81.7,.5,1.06; dev=RD.dev; src=open(os.path.join(HERE,"..","montecarlo_v2","mc2_perlash.py")).read(); a=src.index("def lash_pv("); exec(src[a:src.index("# ----",a)])
nm=sys.argv[1]; ITS=int(sys.argv[2]) if len(sys.argv)>2 else 150; z=np.load(OUT+nm+".npz",allow_pickle=True); P=torch.tensor(z["P3"],device=dev); K=P.shape[1]; scene=SC.Scene(); Rf=RD.Renderer(scene); H=575; tiles=DA.tiles(); view=[RD.View(scene.cam,x0,y0,w,h,ss=2) for _,x0,y0,w,h,_ in tiles]
R0=torch.tensor(z["R"],device=dev).clamp(.006,.12); r0=torch.tensor(z["rho_pv"],device=dev).clamp(.02,.95); t=torch.linspace(0,1,K,device=dev); B=RB.hat(K,6.,dev); lR=torch.zeros(len(P),B.shape[1],device=dev,requires_grad=True); lr=torch.zeros(len(P),B.shape[1],device=dev,requires_grad=True)
par=lambda: ((R0*torch.exp(.7*torch.tanh(lR)@B.T)).clamp(.004,.12),torch.sigmoid(torch.logit(r0)+3*torch.tanh(lr)@B.T))
def T_all():
    R,r=par(); out=torch.zeros(H,DA.W,device=dev)
    for v,(n_,x0,y0,w,h,(c0,c1)) in zip(view,tiles): Tk=lash_pv(Rf,v,P,R,r); out=out+Fn.pad(Tk[:,c0-x0:c1-x0],(c0,DA.W-c1,0,0))
    return out
yl=float(RB.dec(torch.tensor(8.)))
def img(k):
    if k[0]=="g": n=json.loads(str(np.load(OUT+"stack_H1.npz")["info"])); j=[i["g"] for i in n].index(int(k[1:])); I=np.load(OUT+"frames/reg_H1.npy",mmap_mode="r")[j].astype(np.float32); m=load("H1")[1]
    else: I,m=load(k)
    return torch.tensor(I[:H].astype(np.float32),device=dev),torch.tensor(m[:H].astype(np.float32),device=dev)
chk=((torch.arange(H,device=dev)[:,None]//40+torch.arange(DA.W,device=dev)[None]//40)%2).float()
def fitbg(I,M,T,its=250,bg=None):
    bg=bg or RB.Field(I,M,28); op=torch.optim.Adam(bg.parameters(),lr=.03)
    for _ in range(its): b=bg(); r=(RB.enc(b*T+yl*(1-T))-I)/1.5; L=((torch.sqrt(1+r*r)-1)*M).sum()/6+2*bg.pen(); op.zero_grad(); L.backward(); op.step()
    return bg
th=[torch.tensor((DA.third_of_col(np.arange(DA.W))==k).astype(np.float32),device=dev)[None] for k in range(3)]
def rms(I,M,T,bg):
    with torch.no_grad(): r2=(RB.enc(bg()*T+yl*(1-T))-I)**2; return [round(float(torch.sqrt((r2*M*h).sum()/(M*h).sum())),2) for h in th]+[round(float(torch.sqrt((r2*M).sum()/M.sum())),2)]
I,M=img("T"); bg=fitbg(I,M,T_all().detach()); print("train T before",rms(I,M,T_all().detach(),bg),flush=True); op=torch.optim.Adam([lR,lr],lr=.05)
for i in range(ITS):
    Tr=T_all(); b=bg().detach(); r=(RB.enc(b*Tr+yl*(1-Tr))-I)/1.5; L=((torch.sqrt(1+r*r)-1)*M).sum()/6+.5*(lR**2).sum()+.1*(lr**2).sum(); op.zero_grad(); L.backward(); op.step()
    if i%40==39: bg=fitbg(I,M,T_all().detach(),60,bg); mc2_gpu.between()
T=T_all().detach(); one=torch.ones_like(T); O={}; keep={}
for k in ("T","H1","H2","g48683","g48700","g48715"):
    I,M=img(k); res={}
    for n_,TT in (("model",T),("control",one)):
        tot=[]
        for s in (0,1): h=(chk==s).float(); b=fitbg(I,M*h,TT); tot.append(np.array(rms(I,M*(1-h),TT,b))**2)
        full=fitbg(I,M,TT); res[n_]=dict(heldtile=np.sqrt(np.mean(tot,0)).round(2).tolist(),full=rms(I,M,TT,full)); keep[f"{k}_{n_}"]=RB.enc(full()*TT+yl*(1-TT)).detach().cpu().numpy(); keep[f"{k}_{n_}_B"]=RB.enc(full()).detach().cpu().numpy()
    O[k]=res; print(k,"T/C/N/all  model",res["model"],"| same-background no-lash control",res["control"],flush=True)
R,r=[x.detach().cpu().numpy() for x in par()]; f=dict(z); f.update(R=R,rho_pv=r); np.savez(OUT+nm+"_ph.npz",**f); np.savez_compressed(OUT+nm+"_render.npz",f531_pred=keep["T_model"],f531_T=T.cpu().numpy(),f531_obs=img("T")[0].cpu().numpy(),f531_B=keep["T_model_B"],P3=z["P3"],px_f531=z["px"],l_m=yl,H1_pred=keep["H1_model"],H1_ctrl=keep["H1_control"]); json.dump(O,open(OUT+nm+"_photo.json","w"),indent=1)
