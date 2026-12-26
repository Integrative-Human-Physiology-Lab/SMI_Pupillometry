"""STIFF LASHES: every lash is ONE cubic Bezier (8 numbers) + darkness at 4 knots + width root / tip + depth; ALL lashes of the image fitted jointly with the gc_ribbon image model
(blurred bar, product of transmissions, smooth background). Returns the per-pixel energy map, so discrete moves can be judged locally."""
from gc_ribbon import *
def bern(t): return torch.stack([(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3],1)
def bez_of(P):                                                  # least squares cubic through a polyline (end points free)
    P=np.asarray(P,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; t=s/max(s[-1],1e-9)
    for _ in range(4):
        B=np.stack([(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3],1); C=np.linalg.lstsq(np.r_[B,1e-2*np.array([[1,-2,1,0],[0,1,-2,1]])],np.r_[P,np.zeros((2,2))],rcond=None)[0]
        u=np.linspace(0,1,400); D=np.stack([(1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3],1)@C; t=np.maximum.accumulate(u[np.linalg.norm(P[:,None]-D[None],axis=2).argmin(1)])
    return C
def blen(C): u=np.linspace(0,1,40)[:,None]; D=(1-u)**3*C[0]+3*u*(1-u)**2*C[1]+3*u*u*(1-u)*C[2]+u**3*C[3]; return float(np.linalg.norm(np.diff(D,axis=0),axis=1).sum())
KD=4; import os; BEND=float(os.environ.get('BEND','0'))      # strength of the bending limit (0 = the gate 1 tracer)
def new_par(N): return dict(la=np.full((N,KD),-1.5,np.float32),z=np.zeros(N,np.float32),lw=np.tile(np.float32([0,-.4]),(N,1)))
def fitb(I,M,C,par=None,bg=None,its=200,sig=1.5,R=14,KB=28,l_grey=8.,bgw=2.,lr=1.,stiff=1.,move=True,couple=None,freeze=False):
    dev=I.device; H,W=I.shape; C0=torch.as_tensor(np.asarray(C),device=dev,dtype=torch.float32); N=len(C0); n=[max(6,int(math.ceil(blen(c)))+1) for c in np.asarray(C)]; off=np.r_[0,np.cumsum(n)]; cid=torch.repeat_interleave(torch.arange(N,device=dev),torch.as_tensor(n,device=dev)); tt=torch.cat([torch.linspace(0,1,k,device=dev) for k in n]); NP=len(tt); Bt=bern(tt)
    first=torch.zeros(NP,dtype=torch.bool,device=dev); first[off[:-1]]=True; last=torch.zeros_like(first); last[off[1:]-1]=True
    x=tt*(KD-1); i0=x.floor().long().clamp(max=KD-2); fr=x-i0; par=par or new_par(N); P=[torch.tensor(np.asarray(par[k]),device=dev,dtype=torch.float32,requires_grad=True) for k in ("la","z","lw")]; la,z,lw=P; dC=torch.zeros_like(C0,requires_grad=True)
    B_=Field(I,M,KB)
    if bg is not None: B_.c.data=bg.clone()
    opt=torch.optim.Adam([dict(params=[dC],lr=.06*lr if move else 0.),dict(params=[la],lr=0. if freeze else .05*lr),dict(params=[z,lw],lr=0. if freeze else .03*lr),dict(params=B_.parameters(),lr=.01*lr)]); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:1. if i<its*.6 else .25)
    g=torch.stack(torch.meshgrid(torch.arange(-R,R+1,device=dev),torch.arange(-R,R+1,device=dev),indexing="ij"),-1).reshape(-1,2); y_l=float(dec(torch.tensor(l_grey))); j3=torch.tensor([-1.,3.,-3.,1.],device=dev); L0=torch.tensor([blen(c) for c in np.asarray(C)],device=dev,dtype=torch.float32).clamp(min=10)
    def pairs(q):
        b=q.round().long(); px=b[:,None,0]+g[None,:,1]; py=b[:,None,1]+g[None,:,0]; d2=(px-q[:,None,0])**2+(py-q[:,None,1])**2; ok=(px>=0)&(px<W)&(py>=0)&(py<H)&(d2<R*R); j=torch.arange(NP,device=dev)[:,None].expand_as(px)[ok]; px,py,d2=px[ok],py[ok],d2[ok]; key=cid[j]*(H*W)+py*W+px
        u,inv=torch.unique(key,return_inverse=True); best=torch.full((len(u),),1e9,device=dev).scatter_reduce(0,inv,d2,"amin"); hit=torch.where(d2<=best[inv])[0]; jj=torch.zeros(len(u),dtype=torch.long,device=dev); jj[inv[hit]]=j[hit]; pix=u%(H*W); return jj,pix,torch.stack([(pix%W).float(),(pix//W).float()],1)
    dB=torch.stack([-3*(1-tt)**2,3*(1-tt)**2-6*tt*(1-tt),6*tt*(1-tt)-3*tt*tt,3*tt*tt],1)
    def state():
        CC=C0+dC; Q=(Bt[:,:,None]*CC[cid]).sum(1); T=(dB[:,:,None]*CC[cid]).sum(1); T=T/T.norm(dim=1,keepdim=True).clamp(min=1e-6); a=torch.sigmoid(la[cid,i0]*(1-fr)+la[cid,i0+1]*fr); zz=(66+4*z).clamp(55,81); ws=torch.exp((.35*lw[cid]*torch.stack([1-tt,tt],1)).sum(1)).clamp(.2,2.); return CC,Q,T,a,zz,ws
    def render(pr,Q,T,a,zz,ws):
        jj,pix,xy=pr; c=cid[jj]; r=xy-Q[jj]; tj=T[jj]; d=-r[:,0]*tj[:,1]+r[:,1]*tj[:,0]; u=(r*tj).sum(1); w=ws[jj]*.09*F_/zz[c]; s=torch.sqrt(PSF**2+defoc(zz[c])**2); pf=Phi((d+w/2)/s)-Phi((d-w/2)/s); cap=torch.where(last[jj],Phi(-u/s),torch.where(first[jj],Phi(u/s),torch.ones_like(u)))
        return torch.exp(torch.zeros(H*W,device=dev).index_add(0,pix,torch.log1p(-(a[jj]*pf*cap).clamp(max=.98)))).reshape(H,W)
    def tie(CC):                                                  # copies of one lash in K stretches (tiles at offsets o): control points stay near their common mean, sd px
        if couple is None: return 0.
        K,o,sd=couple; o=torch.as_tensor(np.asarray(o),device=dev,dtype=torch.float32); Q=CC.reshape(-1,K,4,2)-(o if o.ndim==4 else o[None,:,None])
        if np.ndim(sd)==2:                                         # sd = K x K precision of the copies (own offset linear in lid angle): PREREG_joint_passage.json
            W=torch.as_tensor(np.asarray(sd),device=dev,dtype=torch.float32); d2=torch.einsum("nkcx,kl,nlcx->nc",Q,W,Q); return (1.5*torch.log1p(d2/2)).sum(1)[:,None].expand(-1,K).reshape(-1)/1.
        d2=((Q-Q.mean(1,keepdim=True))**2).sum(3)/sd**2; return (1.5*torch.log1p(d2/2)).sum(2).reshape(-1)
    def prior(CC):                                                # per lash: cubic (S-shape) part small against length, darkness smooth along the lash, width / depth priors
        cub=((j3[None,:,None]*CC).sum(1)**2).sum(1)/L0**2; dd=((la[:,2:]-2*la[:,1:-1]+la[:,:-2])**2).sum(1); b2=(((CC[:,0]-2*CC[:,1]+CC[:,2])**2).sum(1)+((CC[:,1]-2*CC[:,2]+CC[:,3])**2).sum(1))/L0**2; return BEND*.5*b2/.321**2+stiff*.5*cub/.08**2+.1*dd+.5*z**2+.5*(lw**2).sum(1)+.002*(la**2).sum(1)+tie(CC)
    for it in range(its):
        CC,Q,T,a,zz,ws=state()
        if it%25==0: pr=pairs(Q.detach())
        Tr=render(pr,Q,T,a,zz,ws); B=B_(); m=enc(B*Tr+y_l*(1-Tr)); r=(m-I)/sig; L=((torch.sqrt(1+r*r)-1)*M).sum()/6.+prior(CC).sum()+bgw*B_.pen(); opt.zero_grad(); L.backward(); opt.step(); sch.step()
    with torch.no_grad():
        CC,Q,T,a,zz,ws=state(); pr=pairs(Q); Tr=render(pr,Q,T,a,zz,ws); B=B_(); m=enc(B*Tr+y_l*(1-Tr)); r=(m-I)/sig; E=(torch.sqrt(1+r*r)-1)*M/6.; w=ws*.09*F_/zz[cid]; s=torch.sqrt(PSF**2+defoc(zz[cid])**2); pk=a*(2*Phi(w/2/s)-1); q=Q.round().long(); b=B[q[:,1].clamp(0,H-1),q[:,0].clamp(0,W-1)]; con=enc(b)-enc(b*(1-pk)+y_l*pk); p_=prior(CC)
        # value of each lash: energy rise when it alone is taken out, everything else fixed
        jj,pix,_=pr; val=torch.zeros(N,device=dev); c=cid[jj]; o=torch.log1p(-(a[jj]*(Phi(((-(_[:,0]-Q[jj,0])*T[jj,1]+(_[:,1]-Q[jj,1])*T[jj,0])+w[jj]/2)/s[jj])-Phi(((-(_[:,0]-Q[jj,0])*T[jj,1]+(_[:,1]-Q[jj,1])*T[jj,0])-w[jj]/2)/s[jj]))).clamp(max=.98)); T2=(Tr.reshape(-1)[pix]*torch.exp(-o)).clamp(max=1.); r2=(enc(B.reshape(-1)[pix]*T2+y_l*(1-T2))-I.reshape(-1)[pix])/sig; val.index_add_(0,c,(torch.sqrt(1+r2*r2)-1)*M.reshape(-1)[pix]/6.-E.reshape(-1)[pix])
    sp=lambda x:[x[off[i]:off[i+1]].cpu().numpy() for i in range(N)]
    return dict(C=CC.cpu().numpy(),par=dict(la=la.detach().cpu().numpy(),z=z.detach().cpu().numpy(),lw=lw.detach().cpu().numpy()),bg=B_.c.detach(),P=sp(Q),con=sp(con),w=sp(w),sig=sp(s),E=E.cpu().numpy(),prior=p_.cpu().numpy(),val=val.cpu().numpy(),model=m.cpu().numpy(),B=enc(B).cpu().numpy(),T=Tr.cpu().numpy())
