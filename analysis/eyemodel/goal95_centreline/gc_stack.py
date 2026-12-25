"""Step 1b: motion-compensated stacks of the f531 pose. Every frame is registered to one common reference (g48686, then the T mean) by a
SMOOTH warp only (cubic B-spline control grid, 150 px knots: lid-pose micro-motion; it cannot move one lash relative to its neighbours),
fitted on the band-passed lash band (sparkle masked, Huber). Interpolation = cubic spline. Mean = per-pixel mean over valid samples.
Outputs stack_<name>.npz: mean, n, sem, per-frame ncc / shift."""
import gc_common as C; from gc_common import *
import mc2_gpu; mc2_gpu.acquire("goal95 centreline stack")
import torch, torch.nn.functional as Fn
dev="cuda"; H,W=H1,DA.W
band=DA.band_mask(up=345,down=40)[:H1]
def spk(im,bad): return DA.sparkle(im,bad)[:H1]
ref,bad=frame(F0); full_ref=ref
KN=150; gh,gw=H//KN+4,W//KN+4
yy,xx=torch.meshgrid(torch.arange(H,device=dev,dtype=torch.float32),torch.arange(W,device=dev,dtype=torch.float32),indexing="ij")
def basis(n,m):
    x=torch.arange(n,device=dev,dtype=torch.float32)/KN; i=x.floor().long(); f=x-i
    B=torch.zeros(n,m,device=dev); w=[(1-f)**3/6,(3*f**3-6*f**2+4)/6,(-3*f**3+3*f**2+3*f+1)/6,f**3/6]
    for k in range(4): B[torch.arange(n),i+k]=w[k]
    return B
By,Bx=basis(H,gh),basis(W,gw)
def gk(s): r=int(4*s+1); x=torch.arange(-r,r+1,device=dev,dtype=torch.float32); k=torch.exp(-x*x/2/s/s); return k/k.sum()
def blur(a,s):
    k=gk(s); r=len(k)//2; a=a[None,None]; a=Fn.conv2d(Fn.pad(a,(r,r,0,0),"replicate"),k[None,None,None]); return Fn.conv2d(Fn.pad(a,(0,0,r,r),"replicate"),k[None,None,:,None])[0,0]
def samp(a,mx,my,mode="bicubic"):
    g=torch.stack([2*mx/(a.shape[1]-1)-1,2*my/(a.shape[0]-1)-1],-1)[None]; return Fn.grid_sample(a[None,None],g,mode=mode,padding_mode="border",align_corners=True)[0,0]
def bp(a,s): return blur(a,s)-blur(a,8*s if s<2 else 12.)
def register(im,bd,R,Rm,P0=None):
    A=torch.as_tensor(im,device=dev); sp=torch.as_tensor(cv2.dilate(spk(im,bd).astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32),device=dev); A=A[:H+40] if A.shape[0]>H+40 else A
    P=(torch.zeros(2,gh,gw,device=dev) if P0 is None else P0.clone()).requires_grad_(True)
    for s,its,lr in ((3.,120,.08),(1.5,120,.03),(0.7,120,.01)):
        Rb=bp(R,s); Ab=bp(A,s); sc=(Rb[Rm>0]).std()*0.5; opt=torch.optim.Adam([P],lr=lr)
        for i in range(its):
            opt.zero_grad(); d=torch.einsum("ya,cab,xb->cyx",By,P,Bx); w=samp(Ab,xx+d[0],yy+d[1]); ms=Rm*(1-samp(sp,xx+d[0],yy+d[1],"bilinear").clamp(0,1))
            L=((torch.sqrt(1+((w-Rb)/sc)**2)-1)*ms).sum()/ms.sum()+1e-3*((P[:,2:]-2*P[:,1:-1]+P[:,:-2])**2).sum()+1e-3*((P[:,:,2:]-2*P[:,:,1:-1]+P[:,:,:-2])**2).sum()
            L.backward(); opt.step()
    P=P.detach(); d=torch.einsum("ya,cab,xb->cyx",By,P,Bx); mx,my=(xx+d[0]).cpu().numpy(),(yy+d[1]).cpu().numpy()
    from scipy.ndimage import map_coordinates
    o=map_coordinates(im.astype(np.float32),[my,mx],order=3,mode="nearest"); v=cv2.remap(sp.cpu().numpy(),mx,my,cv2.INTER_LINEAR)<0.05
    m=(Rm.cpu().numpy()>0)&v; a,b=bp(torch.as_tensor(o,device=dev),1.).cpu().numpy()[m],bp(R,1.).cpu().numpy()[m]
    return o,v,P,float(np.corrcoef(a,b)[0,1]),d.cpu().numpy()
def build(gs,R,Rm,passes,PP=None):
    PP=PP or {}
    for p in range(passes):
        S,V,info=[],[],[]
        for g in gs:
            im,bd=frame(g); o,v,P,n,d=register(im,bd,R,Rm,PP.get(g)); PP[g]=P; gain=np.median(R.cpu().numpy()[band&v])/np.median(o[band&v]); S.append(o*gain); V.append(v)
            info.append(dict(g=g,ncc=round(n,4),shift=[round(float(np.median(d[k][band])),2) for k in (0,1)],gain=round(float(gain),4)))
        S,V=np.array(S,np.float32),np.array(V); n=V.sum(0); w=V/np.maximum(n,1); mean=np.where(n>0,(S*w).sum(0),S.mean(0)); sd=np.sqrt(np.where(n>1,(w*(S-mean)**2).sum(0)*n/np.maximum(n-1,1),0))
        yield mean.astype(np.float32),n,sd.astype(np.float32),info,PP,S
Rm0=torch.as_tensor((band&~spk(ref,bad)).astype(np.float32),device=dev)
R=torch.as_tensor(ref[:H1],device=dev); t=time.time(); res={}
for p,(m,n,sd,info,PP,S) in enumerate(build(C.SPLIT["T"],R,Rm0,1)): pass
# re-reference on the T mean (whose geometry is pinned to g48686 by the first pass)
RT=torch.as_tensor(m,device=dev); RmT=torch.as_tensor((band&(n>=len(C.SPLIT["T"])*0.6)).astype(np.float32),device=dev)
for m,n,sd,info,PP,S in build(C.SPLIT["T"],RT,RmT,1,PP): pass
sets=dict(T=(m,n,sd,info,S)); RT=torch.as_tensor(m,device=dev)
for nm in ("H1","H2"):
    for m,n,sd,info,_,S in build(C.SPLIT[nm],RT,RmT,1): pass
    sets[nm]=(m,n,sd,info,S)
for nm,(m,n,sd,info,S) in sets.items():
    np.savez_compressed(OUT+f"stack_{nm}.npz",mean=m,n=n,sd=sd,info=json.dumps(info),frames=[i["g"] for i in info]); np.save(OUT+f"frames/reg_{nm}.npy",S.astype(np.float16))
    print(nm,[(i["g"],i["ncc"],i["shift"]) for i in info],"sd med in band",np.median(sd[band]),flush=True)
def hp(a): return a-cv2.GaussianBlur(a,(0,0),8)
ms=RmT.cpu().numpy()>0
for a,b in (("T","H1"),("T","H2"),("H1","H2")): d=(sets[a][0]-sets[b][0]); d=d-cv2.GaussianBlur(d,(0,0),20); print(a,b,"rms diff",d[ms].std(),"ncc",np.corrcoef(hp(sets[a][0])[ms],hp(sets[b][0])[ms])[0,1])
# noise independence: residual (frame - own stack mean) correlation between consecutive frames and frames 5 apart
S=sets["H1"][4][1:]-sets["H1"][0]; print("temporal residual corr lag1,5,15",[float(np.mean([np.corrcoef(S[i][ms],S[i+k][ms])[0,1] for i in range(0,12)])) for k in (1,5,15)])
print(time.time()-t,"s")
