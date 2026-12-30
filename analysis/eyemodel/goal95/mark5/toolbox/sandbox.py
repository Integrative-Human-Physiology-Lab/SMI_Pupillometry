"""SANDBOX (Valentin's test case, 2026-12-27): clump K + trident + crossing, clip 2, rendered with the FULL model's own renderer and camera (montecarlo_v2/mc2_render on the
Unity export: 3D tubes, one z-buffer so the nearer lash hides the farther, thin-lens blur from each point's depth, camera tone curve).
Fitted on some frames: distance from the camera at both ends, thickness and darkness of each line (shared by all frames). Per frame: smooth background, small sideways shift of the traced lines.
Tested on other frames: the shared values are frozen. Every near/far side of the focus plane is tried."""
import sys,json,itertools,os
sys.path[:0]=["C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
import mc2_gpu;mc2_gpu.acquire("mark5 sandbox")
import numpy as np,cv2,torch
import mc2_scene as SC,mc2_render as R
from lineup import rs,load
dev=R.dev;sc=SC.Scene();X0,Y0,W,H=640,600,144,236;OFF=665          # crop px -> picture px = crop + 665
view=R.View(sc.cam,X0+OFF,Y0,W,H,3);ren=R.Renderer(sc,("cornea",)) if False else R.Renderer(sc)
ren.oV=ren.oV[:3]*0-500.;ren.oT=ren.oT[:1]*0;ren.oN=ren.oN[:3];ren.oR=ren.oR[:1]      # lid and eye meshes are posed for f531, not for this frame: left out
A=json.load(open("detect/trident.json"));K=json.load(open("detect/ktip.json"));NM=["K","18","?","19","end"];NP=28
def lines(n):
    k=np.array(K[str(n)])-[900,0];k=k[k[:,0]>600];d={"K":k};d.update({q:np.array(v)-[900,0] for q,v in A[str(42608+n)].items()});return np.stack([rs(d[q],NP) for q in NM])
yy,xx=np.mgrid[Y0:Y0+H,X0:X0+W].astype(np.float32)
def frame(n):
    L=lines(n);g=load("raw",str(42608+n))[Y0:Y0+H,X0:X0+W];D=np.min([np.hypot(xx-p[0],yy-p[1]) for q in L for p in rs(q,120)],0)
    inside=np.array([(yy-np.interp(xx,L[0][:,0],L[0][:,1]))]) [0];m=(D<13)&~((xx<668)&(inside>-60)&(inside<0)&(D>7))          # leave out K's other hairs, upper left
    t=np.gradient(L,axis=1);t/=np.linalg.norm(t,axis=-1,keepdims=True);N=np.stack([-t[...,1],t[...,0]],-1);return dict(n=n,L=R.T(L),N=R.T(N),g=R.T(g),m=R.T(m))
cam=sc.cam;C,fw,up,rt=map(R.T,(cam.pos,cam.fwd,cam.up,cam.rt))
def lift(p,z):sx=SC.W-1-(p[...,0]+OFF);sy=SC.H-p[...,1];return C+z[...,None]*(fw+((sx-SC.W/2)/cam.F)[...,None]*rt+((sy-SC.H/2)/cam.F)[...,None]*up)
u=torch.linspace(0,1,NP,device=dev);kn=torch.stack([(1-2*u).clamp(min=0),1-(2*u-1).abs(),(2*u-1).clamp(min=0)])
def bgfield(b):return torch.nn.functional.interpolate(b[None,None],size=(H,W),mode="bicubic",align_corners=True)[0,0]
def render(S,F,o,b):
    z=S["z"][:,:1]*(1-u)+S["z"][:,1:]*u;p=F["L"]+(o@kn)[...,None]*F["N"];P=lift(p,z);r=(S["w"].exp()/2)[:,None].expand(-1,NP);Tt,_,_=ren.lash_layers(view,P,r,torch.sigmoid(S["rho"]))
    return R.enc(torch.exp(bgfield(b))*Tt+.004*(1-Tt))
def loss(S,F,o,b):e=(render(S,F,o,b)-F["g"])*F["m"];return (torch.sqrt(e*e+1)-1).sum()/F["m"].sum(),float(((e**2).sum()/F["m"].sum())**.5)
def newframe():return torch.zeros(5,3,device=dev,requires_grad=True),torch.full((8,5),-2.9,device=dev).requires_grad_()
def reg(o,b):return .02*(o**2).mean()+1.5*((b[1:]-b[:-1])**2).mean()+1.5*((b[:,1:]-b[:,:-1])**2).mean()
def fit(frs,z0,side,it=260):
    S=dict(z=R.T(z0).clone().requires_grad_(),w=torch.full((5,),float(np.log(.09)),device=dev).requires_grad_(),rho=torch.full((5,),1.5,device=dev).requires_grad_());pf=[newframe() for _ in frs]
    op=torch.optim.Adam([dict(params=[S["z"]],lr=.06),dict(params=[S["w"],S["rho"]],lr=.02),dict(params=[o for o,_ in pf],lr=.08),dict(params=[b for _,b in pf],lr=.04)])
    for i in range(it):
        op.zero_grad();t=0
        for F,(o,b) in zip(frs,pf):t=t+loss(S,F,o,b)[0]+reg(o,b)
        t=t+.3*((S["w"]-np.log(.08))**2).mean();t.backward();op.step()
        with torch.no_grad():
            for j in range(5):S["z"][j].clamp_(*((60.,72.9) if side[j]<0 else (73.1,86.)))
            S["w"].clamp_(np.log(.03),np.log(.35))
    return {k:v.detach() for k,v in S.items()},float(np.mean([loss(S,F,o,b)[1] for F,(o,b) in zip(frs,pf)]))
def test(S,F,it=160):
    o,b=newframe();op=torch.optim.Adam([dict(params=[o],lr=.08),dict(params=[b],lr=.04)])
    for i in range(it):op.zero_grad();t=loss(S,F,o,b)[0]+reg(o,b);t.backward();op.step()
    return loss(S,F,o,b)[1],render(S,F,o,b).detach().cpu().numpy()
